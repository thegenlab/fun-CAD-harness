"""Where the Harness runs, and whether agents and their programs run in the sandbox.

Linux, and WSL2 on Windows (which is Linux), run every agent and every program an agent writes in the sandbox
that `bench setup` installs. Native Windows has no such sandbox. There `bench setup` installs the environments
and the agents without one (setup.json: "sandbox": "none", "platform": "windows"), and the Harness runs free
creation and the GUI as ordinary programs of the user: whatever an agent writes runs with the user's rights.
FunCADBench commands (`bench run`, `bench batch`, `bench submit`, `bench setup --benchmark`) need the sandbox
and refuse to run there; a benchmark is run on Linux or in WSL2.

A Windows machine that names a sandbox configuration (CADHARNESS_SANDBOX_CONFIG, or the workspace's own
.runtime_runs/benchmark_sandbox/runtime.json) keeps using it for free creation: that development set-up runs compute in WSL
(benchmark_sandbox/formal_compute_wsl.py). Run benchmark commands from inside Linux or WSL2.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

PLATFORM_WINDOWS = "windows"
SANDBOX_NONE = "none"
WORKSPACE_SANDBOX_CONFIG = Path(".runtime_runs/benchmark_sandbox/runtime.json")

UNSANDBOXED_NOTE = ("No sandbox (native Windows): the agent and every program it writes run as you, with your "
                    "files and network. Use it only on a machine and with an agent you trust; WSL2 runs the "
                    "Harness in the sandbox (docs/windows.md).")
BENCHMARK_REFUSAL = ("FunCADBench needs the sandbox, and native Windows has none: run `bench` commands on Linux "
                     "or in WSL2 (docs/windows.md). Native Windows runs free creation and the GUI only.")


def native_windows() -> bool:
    return sys.platform == "win32"


def wsl() -> bool:
    """Linux running under WSL (1 or 2)."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        release = Path("/proc/sys/kernel/osrelease").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    release = release.lower()
    return "microsoft" in release or "wsl2" in release   # a custom WSL2 kernel may say only "WSL2"


def sandbox_configured(workspace=None) -> bool:
    if os.environ.get("CADHARNESS_SANDBOX_CONFIG"):
        return True
    return workspace is not None and (Path(workspace) / WORKSPACE_SANDBOX_CONFIG).is_file()


def unsandboxed(workspace=None) -> bool:
    """True when this process runs agents and their programs without a sandbox: native Windows with no sandbox
    configuration. Never true on Linux, where the sandbox is required."""
    return native_windows() and not sandbox_configured(workspace)


def run_marking(workspace=None):
    """What a run records about its isolation, or None when it runs in the sandbox."""
    if not unsandboxed(workspace):
        return None
    return {"sandbox": SANDBOX_NONE, "platform": PLATFORM_WINDOWS, "note": UNSANDBOXED_NOTE}


class BenchmarkNeedsSandbox(RuntimeError):
    pass


def refuse_benchmark(workspace=None, *, sandbox=True):
    """A Windows sandbox configuration is for free creation. Benchmarks start inside Linux or WSL2."""
    if native_windows():
        raise BenchmarkNeedsSandbox(BENCHMARK_REFUSAL)
