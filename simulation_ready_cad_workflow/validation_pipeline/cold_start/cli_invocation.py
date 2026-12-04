"""Launch installed agent CLIs with their arguments intact on Windows."""

from __future__ import annotations

from contextlib import nullcontext
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from ..slim_harness import host_mode


def prompt_stdin(path):
    # Windows communicate() writes to a pipe synchronously, before checking its
    # timeout. A CLI that is busy or reads its prompt elsewhere can block there.
    return path.open("rb") if host_mode.native_windows() else nullcontext(subprocess.PIPE)


def _batch_entry(shim):
    # npm's cmd-shim forwards %* to a quoted target relative to the shim.
    # Launch that target directly so cmd.exe never reparses a prompt or schema.
    if not shim.is_file():
        return None
    match = re.search(r'"%(?:dp0%[\\/]|~dp0[\\/]?)([^"\r\n]+)"\s+%\*',
                      shim.read_text(encoding="utf-8", errors="replace"), re.IGNORECASE)
    if not match:
        return None
    entry = shim.parent / match[1].replace("\\", "/")
    if not entry.is_file():
        return None
    if entry.suffix.lower() == ".exe":
        return [str(entry)]
    if entry.suffix.lower() in {".js", ".cjs", ".mjs"}:
        local = shim.with_name("node.exe")
        node = str(local) if local.is_file() else shutil.which("node.exe")
        if node:
            return [node, str(entry)]
    return None


def cli_command(command: list[str]) -> list[str]:
    executable = command[0]
    if not host_mode.native_windows() or executable == sys.executable:
        return command
    resolved = shutil.which(executable)
    if resolved is None and Path(executable).suffix.lower() in {".cmd", ".bat"}:
        if not Path(executable).is_file():
            raise FileNotFoundError(f"Agent launcher is unavailable: {executable}")
        resolved = executable
    if resolved is None:
        # PowerShell finds .ps1 scripts on PATH even when PATHEXT omits .PS1.
        script = executable if executable.lower().endswith(".ps1") else executable + ".ps1"
        if Path(executable).parent != Path(".") or Path(executable).is_absolute():
            candidates = [Path(script)]
        else:
            candidates = [Path(directory.strip('"')) / script for directory in os.get_exec_path()]
        resolved = next((str(path.resolve()) for path in candidates if path.is_file()), None)
    if resolved is None:
        return command
    path = Path(resolved)
    if path.suffix.lower() not in {".cmd", ".bat", ".ps1"}:
        return [resolved, *command[1:]] if path.parent != Path(".") else command
    path = path.resolve()
    native = path.with_suffix(".exe")
    if native.is_file():
        return [str(native), *command[1:]]
    # PowerShell 5.1 can lose embedded JSON quotes when a .ps1 forwards to
    # Node. Its companion npm batch shim names the same entry point.
    entry = _batch_entry(path.with_suffix(".cmd") if path.suffix.lower() == ".ps1" else path)
    if entry:
        return [*entry, *command[1:]]
    script = path if path.suffix.lower() == ".ps1" else path.with_suffix(".ps1")
    if not script.is_file():
        raise FileNotFoundError(f"Cannot pass agent arguments through {path}. "
                                "Select the CLI executable or install its npm or PowerShell launcher.")
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        raise FileNotFoundError("PowerShell is required to launch the installed CLI script: " + str(script))
    return [shell, "-NoProfile", "-File", str(script), *command[1:]]
