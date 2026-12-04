"""Public task configuration for original-client sandbox runners.

Host adapters stage these source folders and enforce the resulting Policy.
Loading a task never imports a client, opens an account or starts a process.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath

from .policy import Policy, _keys, _within, parse_policy


_POLICY_FIELDS = {"schema_version", "mounts", "cwd", "env", "timeout_seconds"}
_TASK_FIELDS = _POLICY_FIELDS | {"client", "prompt_file", "model", "reasoning_effort"}
_REASONING = {"minimal", "low", "medium", "high", "xhigh"}
MAX_PROMPT_BYTES = 1024 * 1024


@dataclass(frozen=True)
class AgentSpec:
    source: Path
    client: str
    prompt_file: Path
    policy: Policy
    model: str | None
    reasoning_effort: str | None


def load_agent_spec(path: str | Path) -> AgentSpec:
    """Validate task folders and public options before any host/account action."""
    source = Path(path).expanduser().resolve(strict=True)
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Agent task must be a JSON object")
    _keys(value, _TASK_FIELDS, {"schema_version", "client", "prompt_file", "mounts", "cwd"}, "agent task")
    client = value["client"]
    if client not in ("codex", "cursor"):
        raise ValueError("client must select the original codex or cursor client")
    # Host adapters add their own private state reservations after staging.
    # A CPU SRT task may legitimately use its existing /home/... work path.
    policy = parse_policy({key: item for key, item in value.items() if key in _POLICY_FIELDS},
                          source.parent, reserved_targets=("/proc", "/dev", "/sys"))
    if not any(mount.access == "write" and _within(PurePosixPath(policy.cwd), PurePosixPath(mount.target))
               for mount in policy.mounts):
        raise ValueError("Agent cwd must be inside a declared writable workspace")
    raw_prompt = value["prompt_file"]
    if not isinstance(raw_prompt, str) or not raw_prompt or "\0" in raw_prompt:
        raise ValueError("prompt_file must name an explicit public prompt")
    prompt = Path(raw_prompt).expanduser()
    prompt = (prompt if prompt.is_absolute() else source.parent / prompt).resolve(strict=True)
    if not prompt.is_file() or not 0 < prompt.stat().st_size <= MAX_PROMPT_BYTES:
        raise ValueError("prompt_file must be a nonempty regular file of at most one MiB")
    for mount in policy.mounts:
        if mount.access == "write" and any(_within(item, mount.source) for item in (source, prompt)):
            raise ValueError("Task configuration and prompt must stay outside writable source folders")
    model = value.get("model")
    if model is not None and (not isinstance(model, str) or not model.strip() or "\0" in model):
        raise ValueError("model must be a nonempty client-supported model identifier")
    effort = value.get("reasoning_effort")
    if effort is not None and (client != "codex" or not isinstance(effort, str) or effort not in _REASONING):
        raise ValueError("reasoning_effort is supported only for codex with an explicit supported value")
    return AgentSpec(source, client, prompt, policy, model, effort)


def validate_agent_output(spec: AgentSpec, output: str | Path) -> Path:
    """Check an exclusive trusted destination without creating or deleting it."""
    target = Path(output).expanduser().resolve()
    if target.exists():
        raise FileExistsError("Agent output must be a new run directory")
    if not target.parent.is_dir():
        raise ValueError("Agent output parent must already exist")
    if any(_within(target, mount.source) or _within(mount.source, target) for mount in spec.policy.mounts):
        raise ValueError("Agent output must not overlap any declared source folder")
    if any(_within(item, target) for item in (spec.source, spec.prompt_file)):
        raise ValueError("Agent output must not contain the task configuration or prompt")
    return target


def resolved_task_document(spec: AgentSpec) -> dict:
    """Describe exact public grants, preserving all declared folders and options."""
    result = {"schema_version": 1, "client": spec.client, "prompt_file": str(spec.prompt_file),
              "mounts": [{"source": str(mount.source), "target": mount.target, "access": mount.access}
                         for mount in spec.policy.mounts],
              "cwd": spec.policy.cwd, "env": dict(spec.policy.env),
              "timeout_seconds": spec.policy.timeout_seconds}
    if spec.model is not None:
        result["model"] = spec.model
    if spec.reasoning_effort is not None:
        result["reasoning_effort"] = spec.reasoning_effort
    return result
