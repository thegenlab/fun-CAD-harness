#!/usr/bin/env python3
"""Collect bounded, ordinary mechanical artifacts from one disposable guest.

This controller runs after the author process has ended. It never imports author
code, follows workspace links, or includes account files or controller logs.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import io
import json
import os
from pathlib import Path
import signal
import stat
import sys
import tarfile
import time


RAW_LIMIT = 16 * 1024 * 1024
GZIP_LIMIT = 1024 * 1024
MAX_FILES = 256
MAX_ENTRIES = 4096
MAX_DEPTH = 12
SUFFIXES = {".py", ".step", ".json", ".md", ".txt"}
MAIN_FILES = (
    "model.py", "assembly.step", "scene.json", "parts.json",
    "OPERATING.md", "PEER_ACCESS.md",
)


def emit(prefix: str, value: object) -> None:
    print(prefix + json.dumps(value, sort_keys=True, separators=(",", ":")), flush=True)


def agent_pids() -> list[int]:
    """Read guest process metadata only; never read process memory or fd data."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal() or int(entry.name) <= 1:
            continue
        try:
            text = (entry / "status").read_text(encoding="ascii")
        except (FileNotFoundError, ProcessLookupError):
            continue
        fields = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
        # Zombies cannot write and are reaped by the guest's PID 1 at shutdown.
        if int(fields["Uid"].split()[0]) == 1000 and not fields["State"].lstrip().startswith("Z"):
            found.append(int(entry.name))
    return sorted(found)


def cleanup_agent() -> int:
    """Stop only UID 1000 descendants inside the explicitly marked guest."""
    result = {"schema_version": 1, "uid": 1000, "confirmed": False,
              "scope": "disposable_guest_only", "term_count": 0, "kill_count": 0}
    try:
        if sys.platform != "linux" or os.geteuid() != 0 or os.environ.get("GUEST_MECHANICAL_VM") != "1":
            raise RuntimeError("guest_cleanup_context_required")
        init_args = Path("/proc/1/cmdline").read_bytes().split(b"\0")
        if b"/init" not in init_args:
            raise RuntimeError("guest_pid1_init_required")
        for sig, seconds, key in ((signal.SIGTERM, 3.0, "term_count"),
                                  (signal.SIGKILL, 2.0, "kill_count")):
            signaled: set[int] = set()
            deadline = time.monotonic() + seconds
            while True:
                pids = agent_pids()
                if not pids:
                    result["confirmed"] = True
                    break
                # Recheck UID before every signal; no host namespace is mounted.
                for pid in pids:
                    if pid in signaled:
                        continue
                    if pid not in agent_pids():
                        continue
                    try:
                        os.kill(pid, sig)
                    except ProcessLookupError:
                        continue
                    signaled.add(pid)
                    result[key] += 1
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.1)
            if result["confirmed"]:
                break
        result["remaining_live_processes"] = agent_pids()
        result["confirmed"] = not result["remaining_live_processes"]
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        result["error"] = type(exc).__name__ + ":" + str(exc)
    emit("GUEST_AGENT_CLEANUP_RESULT=", result)
    return 0 if result["confirmed"] else 2


def order_key(name: str) -> tuple[int, str]:
    return (MAIN_FILES.index(name) if name in MAIN_FILES else len(MAIN_FILES), name)


def make_archive(files: list[tuple[str, bytes]]) -> tuple[bytes, int]:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for name, data in files:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = 0o644
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            archive.addfile(info, io.BytesIO(data))
    raw = stream.getvalue()
    return gzip.compress(raw, compresslevel=6, mtime=0), len(raw)


def collect(workspace: Path = Path("/home/agent/work")) -> int:
    files: list[tuple[str, bytes]] = []
    failures: list[dict[str, str]] = []
    counters = {"entries": 0, "bytes": 0}
    skipped_hidden = 0
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    def failure(path: str, reason: str) -> None:
        # Limit diagnostic growth independently of archive growth.
        if len(failures) < MAX_FILES:
            failures.append({"path": path, "reason": reason})

    def visit(fd: int, prefix: str, depth: int) -> None:
        nonlocal skipped_hidden
        with os.scandir(fd) as iterator:
            names = []
            for entry in iterator:
                counters["entries"] += 1
                if counters["entries"] > MAX_ENTRIES:
                    failure(prefix or ".", "entry_limit")
                    return
                if entry.name.startswith("."):
                    skipped_hidden += 1
                    continue
                if entry.name.lower() in {"auth.json", "credentials.json"}:
                    failure(prefix + entry.name, "credential_filename_rejected")
                    continue
                names.append(entry.name)
        for name in sorted(names, key=order_key):
            relative = prefix + name
            try:
                metadata = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if stat.S_ISLNK(metadata.st_mode):
                    failure(relative, "symlink_rejected")
                    continue
                if stat.S_ISDIR(metadata.st_mode):
                    if depth >= MAX_DEPTH:
                        failure(relative, "directory_depth_limit")
                        continue
                    child = os.open(name, flags, dir_fd=fd)
                    try:
                        visit(child, relative + "/", depth + 1)
                    finally:
                        os.close(child)
                    continue
                if not stat.S_ISREG(metadata.st_mode):
                    failure(relative, "nonregular_file_rejected")
                    continue
                if Path(name).suffix.lower() not in SUFFIXES:
                    continue
                if len(files) >= MAX_FILES:
                    failure(relative, "file_count_limit")
                    continue
                descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
                try:
                    opened = os.fstat(descriptor)
                    if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
                        failure(relative, "nonregular_or_hardlinked_file_rejected")
                        continue
                    remaining = RAW_LIMIT - counters["bytes"]
                    if opened.st_size > remaining:
                        failure(relative, "raw_file_bytes_limit")
                        continue
                    with os.fdopen(os.dup(descriptor), "rb") as source:
                        data = source.read(remaining + 1)
                    after = os.fstat(descriptor)
                    if len(data) > remaining:
                        failure(relative, "raw_file_bytes_limit")
                        continue
                    if (opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns) != (
                        after.st_size, after.st_mtime_ns, after.st_ctime_ns
                    ) or len(data) != opened.st_size:
                        failure(relative, "file_changed_during_collection")
                        continue
                    files.append((relative, data))
                    counters["bytes"] += len(data)
                finally:
                    os.close(descriptor)
            except OSError as exc:
                failure(relative, "file_access_error:" + str(exc.errno))

    try:
        root_fd = os.open(workspace, flags)
        try:
            visit(root_fd, "", 0)
        finally:
            os.close(root_fd)
    except OSError as exc:
        failure(".", "workspace_access_error:" + str(exc.errno))

    files.sort(key=lambda item: order_key(item[0]))
    compressed, tar_bytes = make_archive(files)
    # Preserve a valid partial archive when a deliverable exceeds the serial
    # transfer budget. Drop the largest lowest-priority file, never truncate it.
    while files and (tar_bytes > RAW_LIMIT or len(compressed) > GZIP_LIMIT):
        candidates = [i for i, (name, _) in enumerate(files) if name not in MAIN_FILES]
        if not candidates:
            candidates = list(range(len(files)))
        index = max(candidates, key=lambda i: len(files[i][1]))
        name, _ = files.pop(index)
        failure(name, "archive_size_limit")
        compressed, tar_bytes = make_archive(files)
    manifest = {
        "schema_version": 1,
        "status": "collected" if not failures else "partial_collection_failure",
        "collection_complete": not failures,
        "workspace": str(workspace),
        "files": [{"path": name, "bytes": len(data)} for name, data in files],
        "missing_main_deliverables": [name for name in MAIN_FILES if name not in dict(files)],
        "file_bytes": sum(len(data) for _, data in files),
        "tar_bytes": tar_bytes,
        "gzip_bytes": len(compressed),
        "raw_limit": RAW_LIMIT,
        "gzip_limit": GZIP_LIMIT,
        "skipped_hidden_entries": skipped_hidden,
        "failures": failures,
        "physics_certified": False,
    }
    emit("GUEST_OUTPUT_MANIFEST=", manifest)
    print("GUEST_OUTPUTS_BASE64_BEGIN", flush=True)
    print(base64.b64encode(compressed).decode("ascii"), flush=True)
    print("GUEST_OUTPUTS_BASE64_END", flush=True)
    return 0 if not failures else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleanup-agent", action="store_true")
    args = parser.parse_args()
    if args.cleanup_agent:
        return cleanup_agent()
    if sys.platform != "linux":
        emit("GUEST_OUTPUT_MANIFEST=", {"schema_version": 1, "status": "collection_failed",
             "collection_complete": False, "error": "linux_descriptor_api_required", "physics_certified": False})
        return 2
    return collect()


if __name__ == "__main__":
    raise SystemExit(main())
