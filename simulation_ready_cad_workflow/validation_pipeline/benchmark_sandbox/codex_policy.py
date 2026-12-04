"""Compile declared guest folders into an original Codex native tool policy.

The trusted launcher must first establish the declared filesystem view and a
fresh private client home. This module neither mounts folders nor supplies
credentials, and never substitutes for a live kernel-boundary preflight.
"""
from __future__ import annotations

import json
from pathlib import PurePosixPath

from .policy import Policy, _overlap, _posix_path


PROFILE_NAME = "benchmark"


def native_overrides(policy: Policy, *, client_home: str, runtime_read_paths=()) -> list[str]:
    """Return explicit CLI configuration with no tool network or escalation.

Mount targets are names inside the already established guest view. The account
home must stay outside all model-visible grants except Codex's required tmp
helper directory. Runtime grants cannot overlap a writable model folder.
"""
    home = PurePosixPath(_posix_path(client_home, "client_home"))
    helper_tmp = home / ".codex" / "tmp"
    grants = {":root": "deny", ":minimal": "read"}
    writable = []
    for mount in policy.mounts:
        target = PurePosixPath(mount.target)
        if _overlap(target, home):
            raise ValueError("A model folder grant must not expose the private client home")
        grants[str(target)] = mount.access
        if mount.access == "write":
            writable.append(target)
    for raw in runtime_read_paths:
        target = PurePosixPath(_posix_path(raw, "runtime_read_path"))
        if _overlap(target, home):
            raise ValueError("A runtime grant must not expose the private client home")
        if any(_overlap(target, other) for other in writable):
            raise ValueError("A runtime grant must not overlap a writable model folder")
        grants[str(target)] = "read"
    grants[str(helper_tmp)] = "read"
    # JSON's quoted strings are valid TOML basic strings for these normalized
    # POSIX keys; values remain data in an argv element, never shell text.
    filesystem = "{" + ",".join(json.dumps(key) + "=" + json.dumps(value)
                                for key, value in grants.items()) + "}"
    return [
        'default_permissions="' + PROFILE_NAME + '"',
        "permissions." + PROFILE_NAME + ".filesystem=" + filesystem,
        "permissions." + PROFILE_NAME + ".network.enabled=false",
        'approval_policy="never"',
        "allow_login_shell=false",
        "features.shell_snapshot=false",
    ]


def sandbox_command(policy: Policy, command, *, codex_executable: str,
                    client_home: str, runtime_read_paths=()) -> list[str]:
    """Build a real original-client preflight invocation, not a host fallback."""
    if not command or any(not isinstance(value, str) or "\0" in value for value in command):
        raise ValueError("The tool preflight requires an explicit argv command")
    executable = _posix_path(codex_executable, "codex_executable")
    arguments = [executable, "sandbox", "--permission-profile", PROFILE_NAME,
                 "--include-managed-config", "-C", policy.cwd]
    for value in native_overrides(policy, client_home=client_home,
                                  runtime_read_paths=runtime_read_paths):
        arguments += ["-c", value]
    return arguments + ["--", *command]


def exec_command(policy: Policy, *, codex_executable: str, client_home: str,
                 model: str, runtime_read_paths=(), reasoning_effort="low", model_api=None) -> list[str]:
    """Build a fresh JSON-streaming account-client turn with a stdin prompt."""
    executable = _posix_path(codex_executable, "codex_executable")
    if not isinstance(model, str) or not model or "\0" in model:
        raise ValueError("model must be an explicit nonempty identifier")
    if reasoning_effort not in {"minimal", "low", "medium", "high", "xhigh"}:
        raise ValueError("Select an explicit supported reasoning effort")
    arguments = [executable, "exec", "--ignore-user-config", "--ephemeral",
                 "--skip-git-repo-check", "--json", "--color", "never",
                 "-C", policy.cwd, "--model", model]
    for value in native_overrides(policy, client_home=client_home,
                                  runtime_read_paths=runtime_read_paths):
        arguments += ["-c", value]
    from .codex_api_provider import api_provider_overrides
    for value in api_provider_overrides(model_api):
        arguments += ["-c", value]
    arguments += ["-c", "model_reasoning_effort=" + json.dumps(reasoning_effort),
                  "-c", 'web_search="disabled"',
                  "--disable", "apps", "--disable", "plugins",
                  "--disable", "multi_agent", "--disable", "multi_agent_v2", "-"]
    return arguments
