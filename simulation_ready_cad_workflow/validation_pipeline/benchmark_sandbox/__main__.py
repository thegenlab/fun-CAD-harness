"""Explicit-policy command line interface for benchmark isolation."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import sys
import threading


@contextmanager
def _cli_cancellation():
    """Only the CLI owns signal handlers; library callers pass their own Event."""
    cancel_event = threading.Event()
    previous = {}

    def request_cancel(_signum, _frame):
        cancel_event.set()

    try:
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.signal(signum, request_cancel)
        yield cancel_event
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)

def main(argv=None):
    parser = argparse.ArgumentParser(description=(
        "Explicit benchmark sandbox profiles (complete agent acceptance is unfinished). "
        "Prototype commands retain earlier diagnostic implementations only."))
    commands = parser.add_subparsers(dest="action", required=True)
    agent = commands.add_parser("agent", help="Run an original Codex/Cursor client with explicit local WSL task and runtime profiles")
    agent.add_argument("--spec", required=True, type=Path)
    agent.add_argument("--runtime-profile", required=True, type=Path)
    agent.add_argument("--output", required=True, type=Path)
    agent.add_argument("--preflight-only", action="store_true", help="Check public runtime and folders without opening an account or starting a model")
    wsl = commands.add_parser("prototype-wsl-verify", help="Diagnostic only: verify the earlier custom WSL prototype")
    wsl.add_argument("--output", required=True, type=Path)
    wsl.add_argument("--distribution", default="CADHarness-Isolation")
    launch = commands.add_parser("launch", help="Run an explicit SRT or NsJail profile; adapters are under acceptance")
    launch.add_argument("--profile", required=True, type=Path)
    launch.add_argument("--output", required=True, type=Path)
    launch.add_argument("--input-file", type=Path, help="Optional explicit stdin input; never reads terminal input implicitly")
    launch.add_argument("command", nargs=argparse.REMAINDER)
    verify = commands.add_parser("prototype-verify", help="Diagnostic only: check the earlier custom backends")
    verify.add_argument("--output", required=True, type=Path,
                        help="New report directory; its parent must already exist")
    verify.add_argument("--backend", choices=("namespace", "snapshot"), default="namespace",
                        help="Explicit backend; snapshot is experimental and requires Linux root")
    run = commands.add_parser("prototype-run", help="Diagnostic only: run the earlier custom backends")
    run.add_argument("--policy", required=True, type=Path)
    run.add_argument("--backend", choices=("namespace", "snapshot"), default="namespace",
                     help="Explicit backend; unavailable capabilities never select another backend")
    run.add_argument("--output", required=True, type=Path,
                     help="New evidence directory outside every mounted source")
    run.add_argument("command", nargs=argparse.REMAINDER, help="Command and arguments after --")
    args = parser.parse_args(argv)
    try:
        if args.action == "agent":
            from .agent import launch_agent
            with _cli_cancellation() as cancel_event:
                result = launch_agent(args.spec, args.runtime_profile, args.output,
                                      preflight_only=args.preflight_only, cancel_event=cancel_event)
            print(json.dumps({key: result.get(key) for key in
                              ("client", "backend", "passed", "preflight_only", "cleanup_confirmed", "total_wall_seconds")}, indent=2))
            return 0 if result.get("passed") is True and result.get("cleanup_confirmed") is True else 1
        if args.action == "launch":
            from .launch import launch_profile
            command = args.command[1:] if args.command[:1] == ["--"] else args.command
            if not command:
                parser.error("launch requires a command after --")
            with _cli_cancellation() as cancel_event:
                result = launch_profile(args.profile, command, args.output, cancel_event=cancel_event,
                                        input_data=args.input_file.read_bytes() if args.input_file else None)
            print(json.dumps({key: result.get(key) for key in
                              ("backend", "status", "returncode", "cleanup_confirmed", "wall_seconds")}, indent=2))
            return 0 if result.get("status") == "completed" and result.get("returncode") == 0 and result.get("cleanup_confirmed") is True else 1
        if args.action == "prototype-wsl-verify":
            from .wsl import verify_wsl
            result = verify_wsl(args.output, distribution=args.distribution)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result.get("passed") is True else 1
        if args.action == "prototype-verify":
            from .verify import verify_sandbox
            result = verify_sandbox(args.output, backend=args.backend)
            checks = result.get("checks", [])
            print(json.dumps({
                "status": result.get("status"), "passed": result.get("passed"),
                "backend": result.get("backend"),
                "output_dir": result.get("output_dir"),
                "checks_passed": sum(check.get("passed") is True for check in checks),
                "checks_total": len(checks),
                "failed_checks": [check.get("name") for check in checks if check.get("passed") is not True],
                "wall_seconds": result.get("wall_seconds"),
            }, indent=2, sort_keys=True))
            return 0 if result.get("passed") is True else 1
        command = args.command
        if command and command[0] == "--":
            command = command[1:]
        if not command:
            parser.error("prototype-run requires a command after --")
        from .policy import load_policy
        from .runner import run_sandbox
        policy_path = args.policy.expanduser().resolve(strict=True)
        policy = load_policy(policy_path)
        run_backend = run_sandbox
        if args.backend == "snapshot":
            from .snapshot import run_snapshot
            run_backend = run_snapshot
        result = run_backend(policy, command, args.output)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if (result.get("status") == "completed" and result.get("returncode") == 0
                     and result.get("cleanup_confirmed") is True
                     and (args.backend == "namespace" or result.get("kernel_attestation_valid") is True)) else 1
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({"status": "failed", "error": "{}: {}".format(type(exc).__name__, exc)}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
