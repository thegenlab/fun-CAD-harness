"""Explicit filesystem policy for one isolated benchmark command."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path, PurePosixPath
import stat
from types import MappingProxyType
from typing import Any, Mapping


SCHEMA_VERSION = 1
MAX_TIMEOUT_SECONDS = 7 * 24 * 60 * 60
RESERVED_TARGETS = ("/proc", "/dev", "/tmp", "/home", "/run")


@dataclass(frozen=True)
class Mount:
    source: Path
    target: str
    access: str


@dataclass(frozen=True)
class Policy:
    mounts: tuple[Mount, ...]
    cwd: str
    env: Mapping[str, str]
    timeout_seconds: float | None


def _posix_path(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.startswith("/"):
        raise ValueError(f"{label} must be an absolute POSIX path")
    if "\0" in value or "\\" in value:
        raise ValueError(f"{label} contains an invalid path character")
    path = PurePosixPath(value)
    if value == "/" or str(path) != value or any(part in {"", ".", ".."} for part in value[1:].split("/")):
        raise ValueError(f"{label} must be normalized and cannot be the filesystem root")
    return value


def _within(path: Path | PurePosixPath, parent: Path | PurePosixPath) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _overlap(left: Path | PurePosixPath, right: Path | PurePosixPath) -> bool:
    return _within(left, right) or _within(right, left)


def _keys(value: dict, allowed: set[str], required: set[str], label: str) -> None:
    unknown = set(value) - allowed
    missing = required - set(value)
    if unknown:
        raise ValueError(f"Unknown {label} fields: {', '.join(sorted(map(str, unknown)))}")
    if missing:
        raise ValueError(f"Missing {label} fields: {', '.join(sorted(missing))}")


def parse_policy(data: dict, base_dir: str | Path, *, reserved_targets=RESERVED_TARGETS) -> Policy:
    """Validate version 1 JSON data and resolve source folders against base_dir."""
    if not isinstance(data, dict):
        raise ValueError("Policy must be a JSON object")
    _keys(data, {"schema_version", "mounts", "cwd", "env", "timeout_seconds"},
          {"schema_version", "mounts", "cwd"}, "policy")
    if type(data["schema_version"]) is not int or data["schema_version"] != SCHEMA_VERSION:
        raise ValueError("schema_version must be integer 1")
    raw_mounts = data["mounts"]
    if not isinstance(raw_mounts, list) or not raw_mounts:
        raise ValueError("mounts must be a nonempty array")
    base_dir = Path(base_dir).resolve()
    mounts = []
    for index, item in enumerate(raw_mounts):
        label = f"mounts[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{label} must be an object")
        _keys(item, {"source", "target", "access"}, {"source", "target", "access"}, label)
        source_value = item["source"]
        if not isinstance(source_value, str) or not source_value or "\0" in source_value:
            raise ValueError(f"{label}.source must be a nonempty folder path")
        source = Path(source_value)
        if not source.is_absolute():
            source = base_dir / source
        try:
            source = source.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"{label}.source cannot be resolved: {exc}") from exc
        if not source.is_dir():
            raise ValueError(f"{label}.source must be an existing folder")
        if source == Path(source.anchor):
            raise ValueError(f"{label}.source cannot be the filesystem root")
        target = _posix_path(item["target"], f"{label}.target")
        target_path = PurePosixPath(target)
        if any(_overlap(target_path, PurePosixPath(reserved)) for reserved in reserved_targets):
            raise ValueError(f"{label}.target overlaps a reserved sandbox directory")
        access = item["access"]
        if access not in ("read", "write"):
            raise ValueError(f"{label}.access must be read or write")
        mount = Mount(source, target, access)
        for previous in mounts:
            if _overlap(target_path, PurePosixPath(previous.target)):
                raise ValueError(f"Mount targets overlap: {previous.target}, {target}")
            if _overlap(source, previous.source) and "write" in (access, previous.access):
                raise ValueError(f"Writable mount sources overlap: {previous.source}, {source}")
        mounts.append(mount)

    cwd = _posix_path(data["cwd"], "cwd")
    if not any(_within(PurePosixPath(cwd), PurePosixPath(m.target)) for m in mounts):
        raise ValueError("cwd must be inside a mounted folder")
    raw_env = data.get("env", {})
    if not isinstance(raw_env, dict):
        raise ValueError("env must be an explicit string-to-string object")
    env = {}
    for key, value in raw_env.items():
        if not isinstance(key, str) or not key or "=" in key or "\0" in key:
            raise ValueError("env names must be nonempty strings without '=' or NUL")
        if not isinstance(value, str) or "\0" in value:
            raise ValueError("env values must be strings without NUL")
        env[key] = value
    timeout = data.get("timeout_seconds", 300)
    if timeout is None:
        return Policy(tuple(mounts), cwd, MappingProxyType(env), None)
    timeout_error = (f"timeout_seconds must be a finite positive number at most {MAX_TIMEOUT_SECONDS}"
                     " or null for offline commands")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError(timeout_error)
    try:
        timeout = float(timeout)
    except OverflowError as exc:
        raise ValueError(timeout_error) from exc
    if not math.isfinite(timeout) or not 0 < timeout <= MAX_TIMEOUT_SECONDS:
        raise ValueError(timeout_error)
    return Policy(tuple(mounts), cwd, MappingProxyType(env), timeout)


def load_policy(path: str | Path, *, reserved_targets=RESERVED_TARGETS) -> Policy:
    """Load a policy without granting its writable mounts access to that policy."""
    path = Path(path).resolve(strict=True)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid policy JSON: {exc}") from exc
    policy = parse_policy(data, path.parent, reserved_targets=reserved_targets)
    if any(m.access == "write" and _within(path, m.source) for m in policy.mounts):
        raise ValueError("A writable mount cannot contain the policy file")
    return policy


def validate_mount_contents(policy: Policy, *, allow_unreadable_readonly=False) -> None:
    """Reject host IPC entries and writable regular files with hardlink aliases.

    Directory symlinks are not traversed: the isolated mount namespace resolves
    them. Source roots were already resolved by parse_policy. Trusted owners must
    not change mount contents between this check and launching the command.
    """
    inspected = set()
    for mount in policy.mounts:
        identity = (mount.source, mount.access)
        if identity in inspected:
            continue
        inspected.add(identity)
        pending = [mount.source]
        while pending:
            folder = pending.pop()
            try:
                with os.scandir(folder) as entries:
                    for entry in entries:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            # d_type is sufficient for read-only files. Only
                            # writable files require a separate inode query.
                            if mount.access == "write" and entry.stat(follow_symlinks=False).st_nlink > 1:
                                raise ValueError(f"Writable mounted file has hardlink aliases: {entry.path}")
                        else:
                            raise ValueError(f"Mounted entry is not a regular file or directory: {entry.path}")
            except OSError as exc:
                if (allow_unreadable_readonly and mount.access == "read"
                        and isinstance(exc, PermissionError)):
                    # A non-root SRT workload retains the caller's DAC limits.
                    # Read-only mounts also prevent it from opening this tree
                    # by changing permissions from inside the sandbox.
                    continue
                raise ValueError(f"Cannot inspect mount contents: {folder}: {exc}") from exc


def reject_credential_sources(policy: Policy, paths, *, allow_unreadable_readonly=False) -> None:
    """Exclude credential regions and their pre-existing hardlink aliases.

    This checks inode identity, not arbitrary copies of secret text in input
    content. The controller remains responsible for selecting public inputs.
    """
    identities = set()
    for raw in paths:
        path = Path(raw).resolve(strict=False)
        if any(_overlap(path, mount.source) for mount in policy.mounts):
            raise ValueError("Credential regions must remain outside all workload sources")
        if not path.exists():
            continue
        candidates = [path]
        while candidates:
            current = candidates.pop()
            info = current.stat()
            if stat.S_ISREG(info.st_mode):
                identities.add((info.st_dev, info.st_ino))
            elif stat.S_ISDIR(info.st_mode):
                candidates.extend(p for p in current.iterdir() if not p.is_symlink())
    inode_numbers = {inode for _, inode in identities}
    if not inode_numbers:
        return
    visited = set()
    for mount in policy.mounts:
        if mount.source in visited:
            continue
        visited.add(mount.source)
        pending = [mount.source]
        while pending:
            directory = pending.pop()
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(entry.path)
                        elif entry.is_file(follow_symlinks=False) and entry.inode() in inode_numbers:
                            info = entry.stat(follow_symlinks=False)
                            if (info.st_dev, info.st_ino) in identities:
                                raise ValueError("A workload source contains a hardlink to a declared credential")
            except PermissionError:
                if allow_unreadable_readonly and mount.access == "read":
                    continue
                raise
