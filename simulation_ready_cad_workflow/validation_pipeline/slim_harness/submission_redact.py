"""Redaction of a submission's records, on by default in `bench submit`.

A submission is published by its submitter, so its records should not carry where and by whom the run was made,
nor a credential an agent happened to print. Only the records are rewritten: each task's `trajectory/`,
`result.json` and `time.json`. The design and the binding are left exactly as evaluated.

What is replaced is mechanical and keeps the records checkable: absolute paths of the run, of the Harness code, of the
installation and of home directories become placeholders, the host name becomes `<HOST>`, and text shaped like a credential or an
e-mail address becomes `<REDACTED:kind>`. Prompts, the agent's thoughts and outputs, token usage and session ids
stay as recorded. `redaction.json` at the submission's root names the rules and how often each one replaced text,
never the replaced text.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import socket

RECORD = "redaction.json"
REWRITTEN = ("trajectory", "result.json", "time.json")   # inside tasks/task-NN/

EMAIL_ENDINGS = ("com", "org", "net", "edu", "gov", "io", "ai", "dev", "app", "co", "me", "info",
                 "cn", "uk", "de", "fr", "jp", "kr", "hk", "sg", "tw", "ca", "au", "nl", "ch", "se", "in")
# Kind of text -> pattern. A prefix must start a token, so that `task-...` is no `sk-` key.
SECRETS = {
    "private_key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    "api_key": r"(?<![A-Za-z0-9_-])(?:sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{30,}"
               r"|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|xox[abposr]-[A-Za-z0-9-]{10,})",
    "aws_key": r"(?<![A-Z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Z0-9])",
    "jwt": r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
    "bearer": r"(?<=[Bb]earer )[A-Za-z0-9._~+/=-]{20,}",
    "email": r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+(?:" + "|".join(EMAIL_ENDINGS)
             + r")(?![A-Za-z0-9(.])",
}


# Where a path of this machine starts and ends in text: not inside a longer word or path, but right after an
# escaped line break or tab of a JSON string (`\n/data/...`).
PATH_BEFORE = r"(?:(?<![A-Za-z0-9_.~-])|(?<=\\[ntr]))"
PATH_AFTER = r"(?![A-Za-z0-9_~-]|\.[A-Za-z0-9_])"
HOST_AFTER = r"(?![A-Za-z0-9_~-])"   # a host name also before its domain: `ip-10-0-0-5.ec2.internal`
WORD = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.~-")


def starts_path(text, index):
    """PATH_BEFORE, checked by hand: a pattern that begins with the literal is searched several times faster."""
    if index == 0 or text[index - 1] not in WORD:
        return True
    return index >= 2 and text[index - 2] == "\\" and text[index - 1] in "ntr"


def literals(run_directories, installation, code):
    """(rule, pattern, placeholder) for the places of this machine, the longest first so that a run inside the home
    directory becomes `<RUN>`, not `~/...`. Each path also in its JSON-escaped form (`\\/`)."""
    places = [("run_directory", str(path), "<RUN>") for path in run_directories]
    if code:
        places.append(("harness_code", str(code), "<HARNESS>"))
    if installation:
        places.append(("installation", str(installation), "<FUNCAD_HOME>"))
    home = os.path.expanduser("~")
    if home not in ("", "/"):
        places.append(("home", home, "~"))
    found = []
    for rule, text, placeholder in places:
        text = text.rstrip("/")
        if len(text) > 1:
            found += [(rule, text, placeholder), (rule, text.replace("/", "\\/"), placeholder)]
    host = socket.gethostname()
    # A name like `ip-10-0-0-5` or `alice-laptop.local`; a plain word (`ubuntu`) would also hit ordinary text.
    if len(host) >= 6 and any(char.isdigit() or char in "-." for char in host):
        found.append(("host", host, "<HOST>"))
    unique = {(rule, text): placeholder for rule, text, placeholder in found}
    # A place only as a whole path: `/root` is not replaced in `tip/root/profile`, nor `runs/a` in `runs/a-part2`.
    return [(rule, re.compile(re.escape(text) + (HOST_AFTER if rule == "host" else PATH_AFTER)), placeholder)
            for (rule, text), placeholder in sorted(unique.items(), key=lambda item: -len(item[0][1]))]


def redact_text(text, places, counts):
    for rule, pattern, placeholder in places:
        hits = 0

        def put(match, source=text, placeholder=placeholder):
            nonlocal hits
            if not starts_path(source, match.start()):
                return match.group(0)
            hits += 1
            return placeholder
        text = pattern.sub(put, text)
        if hits:
            counts[rule] = counts.get(rule, 0) + hits
    # Home directories of anyone else (another machine, a container's user), after the known places.
    text, hits = re.subn(PATH_BEFORE + r"(/home|/Users)/[^/\s\"'<>\\]+", r"\1/<USER>", text)
    if hits:
        counts["user_home"] = counts.get("user_home", 0) + hits
    for kind, pattern in SECRETS.items():
        text, hits = re.subn(pattern, "<REDACTED:%s>" % kind, text, flags=re.S)
        if hits:
            counts[kind] = counts.get(kind, 0) + hits
    return text


def records(submission):
    for task in sorted((submission / "tasks").glob("task-*")):
        for name in REWRITTEN:
            path = task / name
            if path.is_file():
                yield path
            elif path.is_dir():
                yield from sorted(item for item in path.rglob("*") if item.is_file())


def redact(submission, *, run_directories, installation=None, code=None):
    """Rewrite the records of a written submission in place and write `redaction.json`; returns that record."""
    submission = Path(submission)
    places = literals(run_directories, installation, code)
    counts, changed = {}, 0
    for path in records(submission):
        if path.is_symlink():
            continue
        text = path.read_bytes().decode("utf-8", errors="surrogateescape")
        clean = redact_text(text, places, counts)
        if clean != text:
            path.write_bytes(clean.encode("utf-8", errors="surrogateescape"))
            changed += 1
    record = {"redaction": "default",
              "rewritten": "tasks/task-NN/{trajectory/,result.json,time.json}; design and binding unchanged",
              "rules": ["run_directory", "harness_code", "installation", "home", "user_home", "host", *SECRETS],
              "replaced": dict(sorted(counts.items())), "files_changed": changed}
    (submission / RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def unredacted(submission):
    record = {"redaction": "off"}
    (Path(submission) / RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record
