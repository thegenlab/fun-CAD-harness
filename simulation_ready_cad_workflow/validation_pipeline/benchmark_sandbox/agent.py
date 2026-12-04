"""One maintained full-agent entry, using fixed original-client implementations."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time

from .agent_spec import load_agent_spec, resolved_task_document, validate_agent_output
from .agents.runtime import compile_job, load_runtime_profile


def _entry(client):
    if client == 'codex':
        from .agents.codex_entry import run_agent
    elif client == 'cursor':
        from .agents.cursor_entry import run_agent
    else:
        raise ValueError('Unsupported original client')
    return run_agent


def launch_agent(spec_path, runtime_profile_path, output, *, preflight_only=False,
                 input_release_event=None, cancel_event=None, report=None, harness_control=None):
    """Stage all declared folders, preflight, then run the selected original client.

    Omitting input_release_event gives this single-agent launcher ownership of
    releasing its prompt after actual readiness. A benchmark caller can instead
    supply its own Event and report callback for coordination.
    """
    started = time.monotonic()
    public_runtime = load_runtime_profile(runtime_profile_path)
    if Path(spec_path).expanduser().resolve() == Path(public_runtime['normal_account_source']):
        raise ValueError('The configured account file cannot be used as a task specification')
    spec = load_agent_spec(spec_path)
    runtime = load_runtime_profile(runtime_profile_path, spec.client)
    output = validate_agent_output(spec, output)
    job = compile_job(spec, runtime, output, preflight_only=preflight_only,
                      harness_control=harness_control, cancel_event=cancel_event)
    # The source/account-capable entry is imported only after exclusive reservation.
    output.mkdir(mode=0o700)
    with (output / 'launch-started.json').open('x', encoding='utf-8') as stream:
        json.dump({'created_utc': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid(),
                   'state': 'reserved_before_backend_import'}, stream)
    (output / 'resolved-task.json').write_text(json.dumps(resolved_task_document(spec), indent=2) + '\n', encoding='utf-8')
    (output / 'output-folders.json').write_text(json.dumps(job['config']['export_roots'], indent=2) + '\n', encoding='utf-8')
    release = input_release_event if input_release_event is not None else threading.Event()
    cancel = cancel_event if cancel_event is not None else threading.Event()
    lock = threading.Lock()

    def observed(event):
        with lock:
            record = {**event, 'controller_observed_utc': datetime.now(timezone.utc).isoformat()}
            with (output / 'controller-events.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record) + '\n')
            if report is not None:
                report(event)
            if input_release_event is None and event.get('type') == 'ready' and event.get('pre_model_ready') is True:
                release.set()

    try:
        from .agents.staging import stage_task
        stage_task(job)
        result = _entry(spec.client)(job, input_release_event=release, cancel_event=cancel, report=observed)
    except Exception as error:
        cancel.set()
        # Do not publish account/parser/provider exception text through this generic entry.
        result = {'passed': False, 'status': 'launcher_failed', 'error_type': type(error).__name__,
                  'cleanup_confirmed': False, 'cleanup_confirmation_pending': True,
                  'controller_root': job['config']['controller_root']}
    result = {**result, 'client': spec.client, 'backend': runtime['backend'],
              'preflight_only': bool(preflight_only), 'task_timeout_seconds': spec.policy.timeout_seconds,
              'timer_owner': job['config']['timer_owner'],
              'total_wall_seconds': time.monotonic() - started,
              'process_memory_credential_boundary': 'unverified', 'universal_isolation_certified': False,
              'benchmark_or_geometry_acceptance': 'owned_by_caller'}
    (output / 'receipt.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result
