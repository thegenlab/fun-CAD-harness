"""Bound a CLI model turn by effective project time, including nested tools."""
from __future__ import annotations

import json
import re
import subprocess
from contextlib import ExitStack
from pathlib import Path

from .construction_budget import ProjectBudget


_SHELL_TOOL_KEYS = ("shellToolCall", "bashToolCall", "execToolCall")
_SHELL_FUNCTION_NAMES = frozenset({
    "shell", "bash", "zsh", "cmd", "powershell",
    "command_execution", "run_terminal_cmd", "runcommand",
})


def _function_command(arguments):
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return arguments
    if isinstance(arguments, dict):
        return str(arguments.get("command") or arguments.get("fullCommand") or arguments.get("cmd") or "")
    return ""


def shell_execution_event(event):
    """Return (phase, identifier, command) for Codex or Cursor CLI shell events."""
    if not isinstance(event, dict):
        return None
    item = event.get("item")
    if isinstance(item, dict) and item.get("type") == "command_execution":
        phase = {"item.started": "started", "item.completed": "completed", "item.failed": "failed"}.get(event.get("type"))
        if phase:
            return phase, item.get("id"), item.get("command", "")
    if event.get("type") != "tool_call":
        return None
    phase = {"started": "started", "completed": "completed", "failed": "failed", "error": "failed"}.get(event.get("subtype"))
    tool = event.get("tool_call")
    if phase is None or not isinstance(tool, dict):
        return None
    command = None
    for key in _SHELL_TOOL_KEYS:
        payload = tool.get(key)
        if isinstance(payload, dict):
            command = _function_command(payload.get("args"))
            break
    function = tool.get("function")
    if command is None and isinstance(function, dict) and str(function.get("name") or "").lower() in _SHELL_FUNCTION_NAMES:
        command = _function_command(function.get("arguments"))
    if command is None:
        return None
    return phase, event.get("call_id"), command


def communicate_budgeted(process,prompt,timeout_seconds,project,events_path):
    budget=ProjectBudget(project);offset=0;pending=b'';install_items=set()
    # Only executable package-manager commands are auto-excluded. All unknown
    # shell work remains charged; explicit pauses cover human intervention.
    setup=re.compile(r'(?:^|[;&|]\s*|\s)(?:uv\s+(?:pip\s+install|sync|venv)|pip3?\s+install|conda\s+(?:create|install|env\s+create)|npm\s+(?:ci|install)|npx\s+playwright\s+install)\b')
    start_active=budget.snapshot()['active_seconds']
    with budget.activity('agent') as activity,ExitStack() as installations:
        first=True
        while True:
            if Path(events_path).exists():
                with Path(events_path).open('rb') as stream:
                    stream.seek(offset);pending+=stream.read();offset=stream.tell()
                lines=pending.split(b'\n');pending=lines.pop()
                for line in lines:
                    try:event=json.loads(line)
                    except (ValueError,UnicodeDecodeError):continue
                    observed=shell_execution_event(event)
                    if observed is None:
                        continue
                    phase,identifier,command=observed
                    if phase=='started' and setup.search(command or ''):
                        # Automatic exclusions belong to this monitored
                        # invocation. A hard-killed owner loses its lease;
                        # unlike a manual pause it cannot suspend the next
                        # worker forever. Never write/resume a user's pause.
                        if not install_items:
                            installations.enter_context(budget.activity('environment_setup'))
                        install_items.add(identifier)
                    elif phase in {'completed','failed'} and identifier in install_items:
                        install_items.discard(identifier)
                        if not install_items:installations.close()
            if Path(events_path).parent.name.endswith('_author'):
                from .construction import author_turn_timeout
                from .test_coverage import FirstPassReserveReached
                try:author_turn_timeout(project)
                except FirstPassReserveReached:
                    # Let the worker close its process tree and parse the session ID.
                    # The workflow then persists the handoff with the updated test set.
                    raise subprocess.TimeoutExpired(process.args,timeout_seconds)
            activity.check_available()
            snap=budget.snapshot()
            if snap['work_remaining_seconds']<=0 or snap['active_seconds']-start_active>=timeout_seconds:
                raise subprocess.TimeoutExpired(process.args,timeout_seconds)
            try:
                process.communicate(input=prompt if first else None,timeout=.5)
                return
            except subprocess.TimeoutExpired:
                first=False
