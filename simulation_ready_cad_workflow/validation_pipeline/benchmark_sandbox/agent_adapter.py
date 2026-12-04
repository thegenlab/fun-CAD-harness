"""Agent adapters: how an agent CLI that the Harness does not already know runs a turn inside the sandbox.

The Harness asks an agent for one *turn* at a time: a prompt, a working directory, read-only reference
material, and a final message that is one JSON object. Kimi, Codex and Claude Code have their own
adapters. For any other agent CLI, subclass `CliAdapter` here and register it in the sandbox
configuration (`bench setup -a NAME --adapter package.module:Class` does both):

    runtime.json   clients.NAME = {"runtime_profile": ".../NAME.json", "adapter": "package.module:Class"}
    NAME.json      the common runtime fields, "backend": "agent_adapter", "adapter", and "settings",
                   a mapping that belongs to the adapter (where its CLI and its login are, its endpoint)

An adapter is trusted code: it runs outside the sandbox, as the Harness does, and decides what the
sandboxed CLI is given. What it must provide:

    command(turn)              the argv and environment that start one turn of the CLI
    events(line, turn)         the CLI's output, one line at a time, as turn events (below)
    prepare_home(turn)         the login and configuration in turn.home, a fresh private directory. It is NOT
                               the CLI's $HOME: the sandbox gives every turn its own empty $HOME, $TMPDIR and
                               XDG directories, and the adapter cannot set those variables. Point the CLI at
                               turn.home with the CLI's own setting (an environment variable such as
                               KIMI_CODE_HOME or CODEX_HOME, or an option); for a CLI that reads only ~, start
                               it through a shell that first copies turn.home into "$HOME"
    capture_session(turn)      the files of the turn's session, to continue it in a later turn
    restore_session(turn)      those files put back before a continued turn starts
    model_api(settings)        the model endpoint and the interface it speaks; the sandbox then passes only
                               inference in that interface (no other path of the host, no provider-executed
                               tool, no remote media). The CLI must accept the sandbox's certificate authority,
                               which it finds in SSL_CERT_FILE, NODE_EXTRA_CA_CERTS, REQUESTS_CA_BUNDLE and
                               CURL_CA_BUNDLE
    allowed_domains(settings)  hosts the agent may reach beside that endpoint; requests to them are not inspected

Turn events are JSON objects. The Harness reads four kinds and keeps every other one for the trajectory:

    {"type": "session", "session_id": "<uuid>"}     exactly one session per turn
    {"type": "message", "text": "..."}              an assistant message; the last one is the turn's answer
    {"type": "completed", "model": "...", "reasoning_effort": ..., "usage": {...}}   the turn ended normally
    {"type": "error", "message": "..."}             the turn failed

`usage` is the turn's token count: {"input_tokens", "cached_input_tokens", "cache_write_input_tokens",
"output_tokens"}, input including cached input and output including reasoning. `bench report` sums it per
task for the leaderboard, which prices it; a turn without it counts as one with no usage reported.

The sandbox limits the CLI to its own turn's files and to the hosts the adapter names. It does not inspect
what is sent to those hosts, as it does for the built-in agents' endpoints: with an adapter, anything the
endpoint offers beside inference is reachable by the agent's commands. Name only the model endpoint.
"""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import re
import shutil
import threading
import uuid

BUILT_IN = ("codex", "cursor", "dsh", "kimi", "claude")
# Names the Harness already gives a meaning as a provider or an agent; an adapter cannot take one.
RESERVED = frozenset(BUILT_IN) | {"kimi_cli", "cursor_cli", "cursor_agent", "claude_code", "claude-code",
                                  "codex_app", "anthropic"}
BACKEND = "agent_adapter"
NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")
SPEC = re.compile(r"[A-Za-z_][\w.]*:[A-Za-z_]\w*")
COMMON_FIELDS = {"schema_version", "backend", "allocation_id", "node", "uid", "srt_node", "srt_entrypoint", "tini",
                 "controller_path", "runtime_read_paths", "cad_python", "chrono_python", "adapter", "settings"}
STATE_PREFIX = "adapter/"          # where an adapter's session files live inside a saved session state
QUOTA_TERMS = ("quota", "rate limit", "rate_limit", "429", "insufficient", "usage limit")
AUTH_TERMS = ("401", "403", "unauthorized", "authentication", "invalid api key", "invalid token", "not logged in")
_registered = {}


class AdapterError(ValueError):
    """An adapter, or its profile, is wrong in a way its author can fix. Unlike other failures of a turn,
    its message is shown to the user: it is written by this module and never holds a login."""


def valid_name(name):
    return isinstance(name, str) and NAME.fullmatch(name) is not None and name not in RESERVED


def load(spec):
    """An instance of the adapter class named 'package.module:Class'."""
    if not isinstance(spec, str) or SPEC.fullmatch(spec) is None:
        raise ValueError("An agent adapter is named as package.module:Class")
    module, _, name = spec.partition(":")
    adapter = getattr(importlib.import_module(module), name)()
    if not isinstance(adapter, AgentAdapter):
        raise ValueError(f"{spec} is not an AgentAdapter")
    return adapter


def register(name, spec):
    """Make the adapter of client `name` known to this process; returns it."""
    if not valid_name(name):
        raise ValueError("An adapter's client name is lower-case letters, digits, - and _, and not a built-in agent")
    known = _registered.get(name)
    if known is None or known[0] != spec:
        _registered[name] = (spec, load(spec))
    return _registered[name][1]


def get(name):
    """The registered adapter of a client, or None for a built-in or unknown client."""
    found = _registered.get(name)
    return found[1] if found else None


def configured(config_path):
    """{client name: adapter spec} of the adapters a sandbox configuration (runtime.json) names."""
    try:
        clients = json.loads(Path(config_path).read_text(encoding="utf-8")).get("clients")
    except (OSError, ValueError):
        return {}
    if not isinstance(clients, dict):
        return {}
    return {name: row["adapter"] for name, row in clients.items()
            if valid_name(name) and isinstance(row, dict) and isinstance(row.get("adapter"), str)}


def installed_config(workspace=None):
    """The sandbox configuration in force: CADHARNESS_SANDBOX_CONFIG, or the workspace's own."""
    selected = os.environ.get("CADHARNESS_SANDBOX_CONFIG")
    if selected:
        return Path(selected).expanduser()
    return Path(workspace) / ".runtime_runs/benchmark_sandbox/runtime.json" if workspace is not None else None


def register_configured(workspace=None):
    """Register every adapter of the configuration in force; returns their client names."""
    config = installed_config(workspace)
    found = configured(config) if config is not None else {}
    usable = []
    for name, spec in found.items():
        try:
            register(name, spec)
        except ImportError:
            continue     # its module is not importable here; `require` says so when this adapter is asked for
        usable.append(name)
    return sorted(usable)


def require(name, workspace=None):
    """The configured adapter of a client, or a ValueError that says what is wrong with it."""
    config = installed_config(workspace)
    spec = (configured(config) if config is not None else {}).get(name)
    if spec is None:
        raise ValueError(f"No agent adapter named {name} is set up; run `bench setup -a {name} --adapter package.module:Class`")
    try:
        return register(name, spec)
    except ImportError as error:
        raise ValueError(f"The adapter of {name} ({spec}) cannot be imported: {error}. "
                         "Run `bench setup` for it again from where its module is importable") from None


def session_uuid(value):
    if not isinstance(value, str) or str(uuid.UUID(value)) != value.lower():
        raise ValueError("A turn's session id is a UUID")
    return value


class Turn:
    """What an adapter is told about one turn. Paths are the same inside and outside the sandbox."""

    def __init__(self, request, profile, root, layout):
        self.request, self.profile, self.settings = request, profile, profile["settings"]
        self.root = Path(root)
        self.work, self.reference, self.cwd = Path(layout["work"]), Path(layout["reference"]), Path(layout["cwd"])
        self.home = self.root / "agent-home"          # fresh, private, writable by the CLI
        self.launcher = self.root / "launcher"        # read-only for the CLI: prompt.txt and what the adapter adds
        self.prompt_file = self.launcher / "prompt.txt"
        self.schema_file = self.reference / "formal-response-schema.json"
        self.model = request.get("model")
        self.reasoning_effort = request.get("reasoning_effort")
        self.readonly = bool(request.get("readonly"))
        self.role = request.get("role") or ("reviewer" if self.readonly else "author")
        self.session_id = request.get("session_id")   # set when this turn continues an earlier one
        self.session_seed = Path(request["session_state_source"]) / STATE_PREFIX if self.session_id else None
        self.session_state = self.root / "session-state" / STATE_PREFIX   # where capture_session writes
        self.images = []                              # evidence images, as paths inside the reference copy
        self.state = {}                               # the adapter's own notes while it reads the output

    @property
    def prompt(self):
        return self.prompt_file.read_text(encoding="utf-8")


def private_copy(source, target, root):
    """Copy one ordinary file that the sandboxed CLI could have written, without following any link:
    `source` must be a regular file whose path, link-free, lies inside `root` (the turn's home)."""
    source, root = Path(source), Path(root).resolve()
    if os.path.realpath(source) != os.path.abspath(source) or not Path(os.path.abspath(source)).is_relative_to(root):
        raise ValueError("A session file must be an ordinary file inside the agent's own home: " + source.name)
    import stat as _stat
    if not _stat.S_ISREG(os.lstat(source).st_mode):     # before opening: opening a FIFO would block
        raise ValueError("A session file must be an ordinary file: " + source.name)
    descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        import stat
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("A session file must be an ordinary file: " + source.name)
        data = stream.read()
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(data)
    target.chmod(0o600)


def private_tree(source, target, root):
    """`private_copy` for every file under a directory; a link anywhere under it is refused."""
    source = Path(source)
    if os.path.realpath(source) != os.path.abspath(source) or not source.is_dir():
        raise ValueError("A session directory must be an ordinary directory inside the agent's own home")
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError("A session directory cannot contain links: " + path.name)
        if path.is_file():
            private_copy(path, Path(target) / path.relative_to(source), root)


class AgentAdapter:
    """The interface. Subclass `CliAdapter` unless the agent is not a command-line program."""

    default_model = None
    reasoning_effort_supported = False    # whether `turn.reasoning_effort` is applied by the CLI and reported back
    shell_note = ""                       # facts about the agent's shell that its prompts should state

    def check_settings(self, settings):
        """Raise ValueError when the profile's settings are not usable; no model call, no login read."""

    def secret_paths(self, settings):
        """Files and directories of the settings that hold a login; they may not lie inside a read grant."""
        return []

    def setup(self, options):
        """The settings for a new profile, from `bench setup` options (account, api_base, api_key_file,
        home: the installation directory, copy_cli: a function that makes a private copy of a CLI on PATH
        and returns (path, version)). Returns (settings, record) where record goes to setup.json."""
        raise NotImplementedError

    def run(self, request, profile, output, cancel, report):
        """Run one turn; returns {'receipt', 'events', 'work', 'session', 'response'} as the built-in adapters do."""
        raise NotImplementedError


def check_profile(profile, adapter=None):
    """Validate an adapter profile on this host; returns (profile, adapter)."""
    from .host_identity import selected_host
    if (not isinstance(profile, dict) or set(profile) != COMMON_FIELDS or profile["schema_version"] != 1
            or profile["backend"] != BACKEND or not isinstance(profile["settings"], dict)):
        raise ValueError("Use the documented agent adapter profile fields")
    if not selected_host(profile):
        raise ValueError("The agent adapter profile is for another host, user or allocation")
    adapter = adapter or load(profile["adapter"])
    adapter.check_settings(profile["settings"])
    for secret in adapter.secret_paths(profile["settings"]):
        resolved = Path(secret).resolve()
        for grant in profile["runtime_read_paths"]:
            if not Path(grant).is_absolute() or resolved.is_relative_to(Path(grant).resolve()):
                raise ValueError("Read grants of the runtime cannot expose the agent's login")
    return profile, adapter


class CliAdapter(AgentAdapter):
    """An agent that is a command-line program: one process per turn, output on stdout."""

    def model_api(self, settings):
        """The model endpoint: {"kind": ..., "base_url": "https://host/path"}, kind one of
        model_endpoints.KINDS (anthropic_messages, openai_responses, openai_chat). None when the agent calls
        no model, or speaks another interface and names its host in allowed_domains instead."""
        return None

    def allowed_domains(self, settings):
        """Other hosts the agent may reach (exact names). Requests to them are not inspected: prefer model_api."""
        return []

    def network(self, settings):
        """(allowed hosts, declared endpoints) of a turn."""
        from .model_endpoints import declare
        api = self.model_api(settings)
        if api is not None and (not isinstance(api, dict) or set(api) != {"kind", "base_url"}):
            raise AdapterError("model_api returns None or {\"kind\": ..., \"base_url\": ...}")
        try:
            endpoints = [] if api is None else [declare(api["kind"], api["base_url"])]
        except ValueError as error:
            raise AdapterError("model_api: " + str(error)) from None
        hosts = [row["host"] for row in endpoints] + [str(host) for host in self.allowed_domains(settings)]
        return list(dict.fromkeys(hosts)), endpoints

    def read_paths(self, settings):
        """Directories the CLI needs read-only inside the sandbox, beside the runtime's own: where it is installed."""
        return []

    def prepare_home(self, turn):
        """Write the login and configuration the CLI needs into turn.home. Copy, never link."""

    def restore_session(self, turn):
        """Put the session files of turn.session_seed where the CLI in turn.home will find session turn.session_id."""

    def command(self, turn):
        """(argv, environment) that start this turn. The prompt is in turn.prompt_file (and turn.prompt); the
        answer's JSON schema is turn.schema_file. Continue session turn.session_id when it is set. The
        environment may not name HOME, TMPDIR, TMP, TEMP or the XDG base directories: those are the sandbox's."""
        raise NotImplementedError

    def events(self, line, turn):
        """Turn events for one line of the CLI's stdout (a list, possibly empty). See the module docstring."""
        raise NotImplementedError

    def finish(self, turn, returncode):
        """Turn events to add once the CLI has exited (for a CLI that does not announce its own end)."""
        return []

    def capture_session(self, turn, session_id):
        """Copy the files that let a later turn continue session `session_id` from turn.home into
        turn.session_state. Copy only that session, and copy with `private_copy` / `private_tree`: the CLI,
        and any command its model ran, could write anything into its home, including a link to a file of
        the host, and an ordinary copy would follow it."""

    def provider_error(self, events, stderr_text, returncode):
        """None, or why the turn failed: {'kind': 'quota'|'auth'|'provider'|'sandbox', 'message', ...}."""
        if returncode == 0 and any(event.get("type") == "completed" for event in events):
            return None
        message = "\n".join([str(event.get("message")) for event in events if event.get("type") == "error"]
                            + [stderr_text.strip()]).strip() or "The agent CLI exited %s" % returncode
        if returncode is None and not events:
            return {"kind": "sandbox", "message": message[-4000:], "needs_external_action": True}
        lowered = message.lower()
        if any(term in lowered for term in QUOTA_TERMS):
            return {"kind": "quota", "message": message[-4000:], "needs_external_action": True}
        if any(term in lowered for term in AUTH_TERMS):
            return {"kind": "auth", "message": message[-4000:], "needs_external_action": True}
        return {"kind": "provider", "message": message[-4000:]}

    def run(self, request, profile, output, cancel, report):
        from .execution import HarnessControl
        from .formal_state import original_events
        from .formal_transport import describe_layout
        from .policy import parse_policy
        from .srt import run_srt
        try:
            profile, _ = check_profile(profile, self)
        except ValueError as error:
            raise AdapterError("The adapter's profile is not usable: " + str(error)) from None
        settings = profile["settings"]
        layout = describe_layout(profile, output, request["client"], request.get("readonly", False))
        root = Path(layout["root"])
        root.mkdir(parents=True)
        turn = Turn(request, profile, root, layout)
        shutil.copytree(request["work_source"], turn.work)
        shutil.copytree(request["reference_source"], turn.reference)
        shutil.copyfile(request["response_schema_file"], turn.schema_file)
        if turn.cwd != turn.work:
            turn.cwd.mkdir()
        for path in (turn.launcher, turn.home):
            path.mkdir(mode=0o700)
        turn.images = [str(turn.reference / Path(path).relative_to(request["reference_source"]))
                       for path in request.get("images", [])]
        prompt = Path(request["prompt_file"]).read_text(encoding="utf-8")
        if turn.images:
            prompt += "\n\nRead these local evidence images:\n" + "\n".join(turn.images)
        turn.prompt_file.write_text(prompt, encoding="utf-8")
        self.prepare_home(turn)
        if turn.session_id:
            from .formal_state import load_seed
            load_seed(request["session_state_source"], request["client"], turn.session_id)
            self.restore_session(turn)
        argv, environment = self.command(turn)
        from .srt import _PRIVATE_ENV
        taken = sorted(name for name in (environment or {}) if name in _PRIVATE_ENV)
        if taken:
            raise AdapterError("An adapter cannot set " + ", ".join(taken) + ": the sandbox gives each turn its own. "
                               "Point the CLI at turn.home with the CLI's own setting")
        mounts = [{"source": str(turn.work), "target": str(turn.work), "access": "read" if turn.readonly else "write"},
                  {"source": str(turn.reference), "target": str(turn.reference), "access": "read"},
                  {"source": str(turn.launcher), "target": str(turn.launcher), "access": "read"},
                  {"source": str(turn.home), "target": str(turn.home), "access": "write"}]
        if turn.cwd != turn.work:
            mounts.append({"source": str(turn.cwd), "target": str(turn.cwd), "access": "write"})
        # A directory that lies inside another read grant is already readable; the sandbox refuses overlaps.
        reads = list(dict.fromkeys(str(Path(path)) for path in [*profile["runtime_read_paths"], *self.read_paths(settings)]))
        for path in reads:
            if not any(other != path and Path(path).is_relative_to(other) for other in reads):
                mounts.append({"source": path, "target": path, "access": "read"})
        try:
            policy = parse_policy({"schema_version": 1, "mounts": mounts, "cwd": str(turn.cwd), "timeout_seconds": None,
                                   "env": {"PATH": ":".join(profile["controller_path"]), "PYTHONDONTWRITEBYTECODE": "1",
                                           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                                           **{str(key): str(value) for key, value in (environment or {}).items()}}},
                                  root, reserved_targets=("/proc", "/dev", "/sys"))
        except ValueError as error:
            raise AdapterError("The sandbox refused what the adapter asked for (read_paths, environment): "
                               + str(error)) from None
        domains, endpoints = self.network(settings)
        runtime, errors = {}, []
        stop, finished = threading.Event(), threading.Event()

        def bridge():
            while not finished.is_set():
                if cancel.wait(.2):
                    stop.set()
                    return
        threading.Thread(target=bridge, daemon=True).start()

        def execute():
            try:
                runtime.update(run_srt(
                    policy, [str(part) for part in argv], root / "srt", node_executable=profile["srt_node"],
                    srt_entrypoint=profile["srt_entrypoint"], tini_executable=profile["tini"],
                    controller_path=tuple(profile["controller_path"]),
                    allowed_domains=domains, model_endpoints=endpoints,
                    parent_proxy_environment={name: os.environ[name] for name in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY")
                                              if name in os.environ},
                    cancel_event=stop, harness_control=HarnessControl(stop), capture_limit_bytes=256 * 1024 * 1024))
            except BaseException as error:
                errors.append(error)
        thread = threading.Thread(target=execute)
        thread.start()
        events_path = root / "events.jsonl"
        pending, offset = b"", 0

        from .login_values import values_of, withhold
        secrets = values_of(self.secret_paths(settings))
        leaks = []

        def emit(stream, rows):
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("A turn event is a JSON object")
                # The CLI has its login with it; what the model made it print must not be kept.
                text, leaked = withhold(json.dumps(row, ensure_ascii=False), secrets)
                if leaked:
                    row = json.loads(text)
                    leaks.append(row.get("type"))
                    stop.set()
                stream.write(text + "\n")
                stream.flush()
                report({"type": "original_event", "event": row})
        try:
            with events_path.open("x", encoding="utf-8") as stream:
                log = root / "srt/stdout.log"
                while thread.is_alive() or log.is_file() and log.stat().st_size > offset:
                    if log.is_file():
                        with log.open("rb") as source:
                            source.seek(offset)
                            pending += source.read()
                            offset = source.tell()
                        lines = pending.split(b"\n")
                        pending = lines.pop()
                        for line in lines:
                            if line.strip():
                                emit(stream, self.events(line.decode("utf-8", "replace"), turn))
                    thread.join(timeout=.05)
                if pending.strip():
                    emit(stream, self.events(pending.decode("utf-8", "replace"), turn))
                if not errors and runtime.get("cleanup_confirmed"):
                    emit(stream, self.finish(turn, runtime.get("returncode")))
        finally:
            if thread.is_alive():
                stop.set()
            thread.join(timeout=60)
            finished.set()
            if thread.is_alive():
                raise RuntimeError("The agent's sandbox did not stop")
        if errors:
            raise errors[0]
        if leaks:
            raise AdapterError("A value of the agent's login appeared in the turn output; the turn was stopped "
                               "and the value withheld from its record")
        captured = original_events(events_path, allow_incomplete=stop.is_set())
        stderr_log = root / "srt/stderr.log"
        stderr_text = stderr_log.read_bytes()[-16000:].decode("utf-8", "replace") if stderr_log.is_file() else ""
        stderr_text = withhold(stderr_text, secrets)[0]
        sessions = [event.get("session_id") for event in captured if event.get("type") == "session"]
        session = root / "session-state"
        capture_error = None
        if runtime.get("cleanup_confirmed") and len(set(sessions)) == 1:
            try:
                sid = session_uuid(sessions[0])
                turn.session_state.mkdir(parents=True)
                self.capture_session(turn, sid)
                if any(path.is_symlink() for path in session.rglob("*")):
                    raise ValueError("A captured session cannot contain links")
                (session / "session.json").write_text(json.dumps({
                    "schema_version": 1, "client": request["client"], "session_id": sid,
                    "native_workspace": str(turn.work), "scope": "one_original_client_session",
                    "resumption": "native", "credential_files_included": False}), encoding="utf-8")
            except (OSError, ValueError) as error:
                capture_error = str(error)
                shutil.rmtree(session, ignore_errors=True)
        error = self.provider_error(captured, stderr_text, runtime.get("returncode"))
        if capture_error and error is None:
            error = {"kind": "sandbox", "message": "The agent's session could not be saved: " + capture_error,
                     "needs_external_action": True}
        receipt = {**runtime, "session_capture_error": capture_error,
                   "passed": runtime.get("cleanup_confirmed") is True and error is None and session.is_dir(),
                   "work_export_complete": runtime.get("cleanup_confirmed") is True, "provider_error": error}
        return {"receipt": receipt, "events": events_path, "work": turn.work, "session": session,
                "response": root / "response.json"}


# -- what the shared transport code asks about an adapter client's events -------------------------------------
def observed_session(events):
    ids = []
    for event in events:
        if event.get("type") == "session" and event.get("session_id") not in ids:
            ids.append(session_uuid(event.get("session_id")))
    if len(ids) != 1:
        raise ValueError("Turn events must identify exactly one session")
    return ids[0]


def terminal_response(events):
    """The last assistant message of a turn that ended normally, else None."""
    if not any(event.get("type") == "completed" for event in events):
        return None
    messages = [event.get("text") for event in events if event.get("type") == "message"]
    return messages[-1] if messages and isinstance(messages[-1], str) and messages[-1] else None


def model_binding(adapter, events, request):
    """The model (and effort, where the agent has one) the turn's own completion event names."""
    done = [event for event in events if event.get("type") == "completed"]
    if not done or not isinstance(done[-1].get("model"), str) or not done[-1]["model"]:
        return {"verified": False, "reason": "completed_event_names_no_model"}
    return {"verified": True, "source": "adapter_completed_event", "model": done[-1]["model"],
            "reasoning_effort": done[-1].get("reasoning_effort") if adapter.reasoning_effort_supported
            else request.get("reasoning_effort")}


def turn_outcome(path):
    """(session id, usage, completed) of a turn's event file, for the Harness's accounting."""
    session, usage, completed = None, {}, False
    for line in (Path(path).read_text(encoding="utf-8", errors="replace").splitlines() if Path(path).is_file() else []):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "session":
            session = event.get("session_id")
        elif event.get("type") == "completed":
            completed, usage = True, event.get("usage") or {}
        elif event.get("type") == "error":
            completed = False
    return session, usage, completed
