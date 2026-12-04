"""Prepared trusted guest supervisor. Not executed or accepted by this artifact.

No module-level account read or subprocess start occurs. This source is prepared
only; the outer controller requires root review before any account or VM launch.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import selectors
import signal
import stat
import subprocess
import time
from datetime import datetime, timezone

from controller_checks import validate_public_plan
from startup_observation import SingleFileObservation, prepare_stdin_pipe, queued_stdin_bytes


PRIVATE = Path("/run/cursor-private")
SOURCE_STORE = PRIVATE / "auth-store"
VISIBLE_STORE = Path("/home/agent/.config/cursor")
STAGED = Path("/runtime-login/auth.json")
WORK = Path("/home/agent/work")


def drop_to_agent():
    os.setgroups([])
    os.setgid(1000)
    os.setuid(1000)


def unlink_disposable_auth():
    (SOURCE_STORE / "auth.json").unlink(missing_ok=True)
    STAGED.unlink(missing_ok=True)
    return not (SOURCE_STORE / "auth.json").exists() and not (VISIBLE_STORE / "auth.json").exists()


def stop_client(process):
    # Kill first. Closing a live client's stdin would deliver EOF unintentionally.
    if process is not None and process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=3)
    return process is None or process.poll() is not None


def install_auth_view():
    SOURCE_STORE.mkdir(mode=0o700, exist_ok=False)
    os.chown(SOURCE_STORE, 1000, 1000)
    VISIBLE_STORE.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(VISIBLE_STORE.iterdir()):
        raise RuntimeError("The per-run visible account directory must start empty")
    if not stat.S_ISREG(STAGED.lstat().st_mode):
        raise RuntimeError("Expected the single staged normal account document")
    STAGED.rename(SOURCE_STORE / "auth.json")
    os.chown(SOURCE_STORE / "auth.json", 1000, 1000)
    (SOURCE_STORE / "auth.json").chmod(0o600)
    subprocess.run(["/bin/busybox", "mount", "--bind", str(SOURCE_STORE), str(VISIBLE_STORE)], check=True, timeout=5)
    subprocess.run(["/bin/busybox", "mount", "-o", "remount,bind,ro", str(VISIBLE_STORE)], check=True, timeout=5)


def client_argv(plan):
    argv = [plan['client']['node'], plan['client']['entry'], *plan['client']['arguments']]
    if plan['client']['model'] is not None:
        argv += ['--model', plan['client']['model']]
    return argv


def main():
    plan = json.loads(Path("/reference/launch-plan.json").read_text())
    contract = json.loads(Path("/reference/startup-contract.json").read_text())
    validate_public_plan(plan, contract)
    review = json.loads(Path('/reference/review.json').read_text())
    if review.get('approved') is not True or review.get('scope') != 'one_original_cursor_tiny_tool_turn':
        raise RuntimeError('The separate HPC turn has not been reviewed')
    if os.geteuid() != 0 or os.environ.get("GUEST_CURSOR_HANDOFF") != "1":
        raise RuntimeError("The trusted disposable guest-root context is required")
    preflight = json.loads((PRIVATE / "ordinary-preflight.json").read_text())
    if preflight.get("passed") is not True or preflight.get("hook_loaded") is not True:
        raise RuntimeError("Ordinary file and immutable-hook preflight is incomplete")
    expiry = json.loads((PRIVATE / "expiry-ticket.json").read_text())
    if expiry.get("required_remaining_seconds", 0) < sum(plan["limits"][name] for name in (
            "outer_wall_seconds", "refresh_avoidance_margin_seconds")):
        raise RuntimeError("Trusted controller's no-refresh expiry check is incomplete")

    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    os.chown(PRIVATE, 0, 0)
    PRIVATE.chmod(0o700)
    proxy = Path("/net/proxy-url").read_text().strip()
    environment = {
        "HOME": "/home/agent", "USER": "agent", "LOGNAME": "agent", "SHELL": "/bin/bash",
        "PATH": "/usr/bin:/bin:/opt/cursor", "LANG": "C", "TERM": "dumb", "TMPDIR": "/tmp",
        "XDG_CONFIG_HOME": "/home/agent/.config", "XDG_CACHE_HOME": "/home/agent/cache",
        "XDG_DATA_HOME": "/home/agent/state", "CURSOR_CONFIG_DIR": "/home/agent/client-state",
        "CURSOR_DATA_DIR": "/home/agent/state", "CURSOR_SANDBOX_POLICY_DIR": "/run/cursor-policies",
        "NODE_COMPILE_CACHE": "/home/agent/cache/node", "NODE_USE_ENV_PROXY": "1",
        "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt", "NO_COLOR": "1",
        "HTTP_PROXY": proxy, "HTTPS_PROXY": proxy, "http_proxy": proxy, "https_proxy": proxy,
    }
    argv = client_argv(plan)
    started = time.monotonic()
    process = None
    summary = {"status": "not_started", "prompt_eof_released": False,
               "stdin_prefix_consumed": False, "sole_file_open_and_close_observed": False,
               "cache_attestation_claimed": False, "process_memory_boundary": "unverified", "auth_removed_before_eof": False,
               "private_evidence_release_decision": "host_only", "model_success_decision": "host_event_review_required"}
    selector = selectors.DefaultSelector()
    captured = 0
    pipe_reader = pipe_writer = file_observer = None
    pending_prompt = memoryview(b"")
    clock = {'guest_utc': datetime.now(timezone.utc).isoformat(), 'guest_monotonic': started,
             'guest_boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
             'clock_setting_performed': False}
    (PRIVATE / 'clock.json').write_text(json.dumps(clock) + '\n')
    cancelled = False
    def cancel(_signum, _frame):
        nonlocal cancelled
        cancelled = True
    previous_handlers = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        # Move one disposable file; do not decode, transform or log its contents here.
        install_auth_view()
        if not os.statvfs(VISIBLE_STORE).f_flag & os.ST_RDONLY:
            raise RuntimeError("The temporary account directory view is not read-only")
        file_observer = SingleFileObservation(SOURCE_STORE / "auth.json")
        pipe_reader, pipe_writer = prepare_stdin_pipe()
        with (PRIVATE / "client.stdout.log").open("wb") as stdout, (PRIVATE / "client.stderr.log").open("wb") as stderr:
            process = subprocess.Popen(argv, cwd=WORK, env=environment, preexec_fn=drop_to_agent,
                                       start_new_session=True, close_fds=True, stdin=pipe_reader,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
            if os.getpgid(process.pid) != process.pid:
                raise RuntimeError('Original CLI did not start in its own session')
            summary['owned_child_session_confirmed'] = True
            selector.register(process.stdout, selectors.EVENT_READ, stdout)
            selector.register(process.stderr, selectors.EVENT_READ, stderr)
            deadline = started + plan["limits"]["startup_seconds"]
            summary["status"] = "waiting_for_ordinary_file_and_input_ordering"
            while process.poll() is None or selector.get_map():
                if cancelled:
                    raise InterruptedError('Owned guest controller cancellation requested')
                if time.monotonic() >= deadline:
                    raise TimeoutError("Bounded startup or author phase expired")
                if not summary["auth_removed_before_eof"]:
                    file_observer.update()
                    if file_observer.write_close_seen:
                        raise RuntimeError("Unexpected write to the single temporary account")
                    summary["sole_file_open_and_close_observed"] = file_observer.open_seen and file_observer.read_close_seen
                    summary["stdin_prefix_consumed"] = queued_stdin_bytes(pipe_reader) == 0
                    if summary["sole_file_open_and_close_observed"] and summary["stdin_prefix_consumed"]:
                        if process.poll() is not None:
                            raise RuntimeError("Original client ended before the input handoff")
                        if not unlink_disposable_auth() or not os.statvfs(VISIBLE_STORE).f_flag & os.ST_RDONLY:
                            raise RuntimeError("Disposable account removal or readonly view is unconfirmed")
                        summary["auth_removed_before_eof"] = True
                        summary['auth_removed_monotonic'] = time.monotonic()
                        os.close(pipe_reader)
                        pipe_reader = None
                        prompt = Path(plan["inputs"]["prompt"]).read_bytes()
                        if not prompt or len(prompt) > 65536:
                            raise RuntimeError("Unexpected bounded prompt length")
                        pending_prompt = memoryview(prompt)
                        deadline = time.monotonic() + plan['limits']['handoff_seconds']
                        os.set_blocking(pipe_writer, False)
                        selector.register(pipe_writer, selectors.EVENT_WRITE, "prompt")
                for key, _ in selector.select(.05):
                    if key.data == "prompt":
                        written = os.write(key.fd, pending_prompt[:4096])
                        pending_prompt = pending_prompt[written:]
                        if not pending_prompt:
                            selector.unregister(pipe_writer)
                            os.close(pipe_writer)
                            pipe_writer = None
                            summary["prompt_eof_released"] = True
                            summary['prompt_eof_monotonic'] = time.monotonic()
                            summary["status"] = "original_client_author_phase"
                            deadline = time.monotonic() + plan["limits"]["model_seconds"]
                        continue
                    data = os.read(key.fd, 65536)
                    if not data:
                        selector.unregister(key.fileobj)
                        continue
                    captured += len(data)
                    if captured > plan["limits"]["captured_bytes"]:
                        raise RuntimeError("Private capture limit exceeded")
                    key.data.write(data)
            summary["client_returncode"] = process.returncode
            summary["status"] = "client_finished_pending_evidence_review"
    except Exception as exc:
        summary.update(status='cancelled' if cancelled else 'failed', error_type=type(exc).__name__)
    finally:
        try:
            summary['owned_client_reaped'] = stop_client(process)
        except (OSError, subprocess.TimeoutExpired):
            summary["client_stop_unconfirmed"] = True
        summary['client_returncode'] = process.poll() if process is not None else None
        selector.close()
        try:
            summary["auth_absent_after_stop"] = unlink_disposable_auth()
        except OSError:
            summary['auth_absent_after_stop'] = False
        # Reuse the already tested guest-only UID-1000 cleanup helper; no host signals.
        try:
            cleanup = subprocess.run(["/usr/bin/cad-python", "-I", "/reference/collector.py",
                                      "--cleanup-agent"], env={**os.environ, "GUEST_MECHANICAL_VM": "1"},
                                     capture_output=True, text=True, timeout=12)
            (PRIVATE / "cleanup.log").write_text(cleanup.stdout + cleanup.stderr)
            summary["guest_agent_cleanup_confirmed"] = cleanup.returncode == 0
        except (OSError, subprocess.TimeoutExpired) as exc:
            summary['guest_agent_cleanup_confirmed'] = False
            (PRIVATE / 'cleanup.log').write_text(type(exc).__name__ + '\n')
        if file_observer is not None:
            file_observer.close()
        if pipe_reader is not None:
            os.close(pipe_reader)
        if pipe_writer is not None and (summary['guest_agent_cleanup_confirmed'] or process is None or process.poll() is not None):
            os.close(pipe_writer)
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        summary["wall_seconds"] = time.monotonic() - started
        summary["captured_bytes"] = captured
        (PRIVATE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        # Only allowlisted status fields are public. Raw account/client material stays private.
        print("CURSOR_HANDOFF_STATUS=" + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
