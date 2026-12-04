"""Concrete side-effect-free Windows entry for the original Cursor local backend."""
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

from .plain_stdin import PlainStdin

BASE = Path(__file__).resolve().parent
PACKAGE = BASE.parent
def _wsl(config):
    return ['wsl.exe', '-d', config['runtime']['distribution'], '-u']

STAGE = r'''
import json,pathlib,sys
value=json.load(sys.stdin);config=value['config'];root=pathlib.Path(config['trusted_public']);root.mkdir(parents=True,exist_ok=False)
for name,text in value['scripts'].items():
 if pathlib.Path(name).name!=name:raise ValueError('Invalid public script name')
 target=root/name;target.write_text(text);target.chmod(0o444)
package=root/'code/simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox';package.mkdir(parents=True)
for name,text in value['package'].items():
 if pathlib.Path(name).name!=name or not name.endswith('.py'):raise ValueError('Invalid public module name')
 target=package/name;target.write_text(text);target.chmod(0o444)
sys.path.insert(0,str(root));import cursor_worker
cursor_worker.stage(value)
'''


def _config(job, validation):
    return dict(job["config"])



def _signal(config, kind):
    return subprocess.run(_wsl(config) + ['root', '--exec', config['runtime']['python_executable'], '-B',
        config['trusted_public'] + '/cursor_worker.py', kind, config['trusted_public'] + '/config.json'],
        stdin=subprocess.DEVNULL, capture_output=True, timeout=15)


def _invoke(config, phase, *, data, release, cancel, report, timeout):
    if timeout is None and config.get('timer_owner') != 'harness':
        raise ValueError('Unbounded observation requires trusted Harness timing')
    command = _wsl(config) + ['root', '--exec', config['runtime']['python_executable'], '-B',
        config['trusted_public'] + '/cursor_worker.py', phase, config['trusted_public'] + '/config.json']
    process = subprocess.Popen(command, stdin=subprocess.PIPE if data is not None else subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, close_fds=True)
    messages = queue.Queue(); stderr = bytearray(); rows = []; released = cancelled = False
    def stdout_reader():
        for line in iter(process.stdout.readline, b''):
            try: messages.put(json.loads(line))
            except ValueError: messages.put({'type': 'controller_text', 'text': line.decode('utf-8', 'replace')})
    def stderr_reader():
        while True:
            chunk = process.stderr.read(65536)
            if not chunk: break
            if len(stderr) < 2 * 1024 * 1024: stderr.extend(chunk[:2 * 1024 * 1024 - len(stderr)])
    readers = [threading.Thread(target=stdout_reader), threading.Thread(target=stderr_reader)]
    for reader in readers: reader.start()
    deadline = None if timeout is None else time.monotonic() + timeout
    bootstrap_deadline = time.monotonic() + config.get('startup_timeout_seconds', 120) + 30 if timeout is None else None
    stop_deadline = None
    observation_error = None; writer = None
    try:
        if data is not None:
            writer = PlainStdin(process.stdin, data)
        while process.poll() is None or not messages.empty():
            if cancel.is_set() and not cancelled:
                signal_result = _signal(config, 'cancel'); cancelled = True
                stop_deadline = time.monotonic() + 25
                if signal_result.returncode: raise RuntimeError('Scoped cancellation signal failed')
            if phase == 'run' and release.is_set() and not released and not cancelled:
                signal_result = _signal(config, 'release'); released = True
                if signal_result.returncode: raise RuntimeError('Scoped input release signal failed')
            if not cancelled and writer is not None:
                writer.step()
            try: row = messages.get(timeout=.05)
            except queue.Empty: row = None
            if row is not None:
                rows.append(row)
                if row.get('type') == 'ready' and row.get('pre_model_ready') is True:
                    bootstrap_deadline = None
                if row.get('type') in {'ready', 'model_activity', 'heartbeat', 'original_event'}: report(row)
            if bootstrap_deadline is not None and time.monotonic() > bootstrap_deadline:
                raise TimeoutError('Cursor controller bootstrap bound expired')
            if stop_deadline is not None and time.monotonic() > stop_deadline:
                raise TimeoutError('Cursor scoped cancellation cleanup bound expired')
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError('Cursor WSL controller observation bound expired')
        process.wait(timeout=5)
    except BaseException as error:
        observation_error = error
        if process.poll() is None:
            try: _signal(config, 'cancel')
            except (OSError, subprocess.TimeoutExpired): pass
            try: process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.terminate(); process.wait(timeout=5)
    finally:
        if process.stdin is not None and not process.stdin.closed: process.stdin.close()
        for reader in readers: reader.join(timeout=5)
        while not messages.empty():
            row = messages.get(); rows.append(row)
            if observation_error is None and row.get('type') in {'ready', 'model_activity', 'heartbeat', 'original_event'}: report(row)
        process.stdout.close(); process.stderr.close()
    if observation_error is not None:
        raise RuntimeError('Cursor observation failed; inspect the same remote cleanup receipt: ' + type(observation_error).__name__) from observation_error
    return {'returncode': process.returncode, 'rows': rows, 'stderr': stderr.decode('utf-8', 'replace'),
            'stdin': None if writer is None else writer.receipt(),
            'io_threads_stopped': not any(reader.is_alive() for reader in readers)}



def _private_values(value, key=''):
    if isinstance(value, dict):
        return [item for name, child in value.items() for item in _private_values(child, name)]
    if isinstance(value, list):
        return [item for child in value for item in _private_values(child, key)]
    return [value.encode()] if isinstance(value, str) and len(value) > 16 and any(part in key.lower() for part in ('token', 'key', 'secret')) else []


def provider_failure(terminal, sanitized_stderr, *, session_available):
    """Classify original provider failures only after confirmed owned cleanup."""
    client=terminal.get('client_result') or {}
    if (terminal.get('cleanup_confirmed') is not True or terminal.get('turn_completed')
            or terminal.get('cancelled') or client.get('timed_out') or client.get('cancelled')
            or client.get('returncode') in (None,0)):
        return None
    text=sanitized_stderr.strip();lower=text.lower()
    if 'out of usage' in lower:
        kind='quota'
    elif any(value in lower for value in ('authentication failed','not authenticated','not logged in','please log in')):
        kind='authentication'
    else:
        return None
    message=text[:2000]
    if not session_available:
        message+=' This attempt has no resumable native session state.'
    return {'kind':kind,'message':message,'needs_external_action':True,'recoverable':True}


def _run(job, *, input_release_event, cancel_event, report, synthetic):
    started = time.monotonic(); config = _config(job, synthetic is not None)
    local = Path(job['run_root']) / 'evidence/cursor'; local.mkdir(parents=True)
    scripts={name:(BASE/name).read_text(encoding='utf-8') for name in ('cursor_worker.py','cursor_coordinator.py','cursor_inner.py','cursor_component.cjs','cursor_guard.cjs','cursor_probe.py','cursor_controls.py','plain_stdin.py','runtime_transport.py','agent_support.py','startup_observation.py')}
    package={p.name:p.read_text(encoding='utf-8') for p in PACKAGE.glob('*.py')}
    snapshots=local/'public-source';snapshots.mkdir(exist_ok=False)
    for name,text in scripts.items():(snapshots/name).write_text(text,encoding='utf-8')
    payload = json.dumps({'job': job, 'config': config, 'scripts': scripts, 'package': package}).encode()
    staged = subprocess.run(_wsl(config) + ['root', '--exec', config['runtime']['python_executable'], '-B', '-c', STAGE],
                            input=payload, capture_output=True, timeout=45)
    (local / 'stage.stdout.log').write_bytes(staged.stdout); (local / 'stage.stderr.log').write_bytes(staged.stderr)
    if staged.returncode: raise RuntimeError('Fresh Cursor public binding stage failed; preserve this revision')
    before = _invoke(config, 'preflight', data=None, release=input_release_event, cancel=cancel_event,
                     report=report, timeout=115)
    (local / 'preflight-control.json').write_text(json.dumps(before, indent=2))
    check = next((row['receipt'] for row in before['rows'] if row.get('type') == 'preflight'), {})
    if before['returncode'] or check.get('passed') is not True or cancel_event.is_set():
        return {'passed': False, 'cleanup_confirmed': check.get('runtime', {}).get('cleanup_confirmed') is True,
                'account_accessed': False, 'model_started': False, 'preflight': check}
    if job['preflight_only']:
        return {'passed': True, 'status': 'preflight_completed', 'cleanup_confirmed': True,
                'account_accessed': False, 'model_started': False, 'preflight': check}
    source = None
    if synthetic is None:
        source = Path(job['runtime_profile']['normal_account_source'])
        original = source.read_bytes()
        document=json.loads(original);token=document.get('accessToken','')
        part=token.split('.')[1];claims=json.loads(base64.urlsafe_b64decode(part+'='*((4-len(part)%4)%4)))
        required = 600 if config['controller_timeout_seconds'] is None else config['controller_timeout_seconds'] + 600
        if type(claims.get('exp')) not in (int,float) or claims['exp']-time.time()<required:raise RuntimeError('Normal account does not cover the bootstrap validity requirement')
        secrets = _private_values(document)
        if not secrets: raise RuntimeError('The selected normal one-file login representation is unsupported')
    else:
        original = synthetic; secrets = []
    outcome = None
    try:
        outcome = _invoke(config, 'run', data=original, release=input_release_event, cancel=cancel_event,
                          report=report, timeout=config['controller_timeout_seconds'])
        terminal = next((row['receipt'] for row in reversed(outcome['rows']) if row.get('type') == 'terminal'), {})
        if terminal.get('cleanup_confirmed') is not True or terminal.get('temporary_account_removed') is not True:
            pending = {'passed': False, 'cleanup_confirmed': False, 'cleanup_confirmation_pending': True,
                       'remote_controller_root': config['controller_root'], 'account_accessed': synthetic is None,
                       'public_evidence_exported': False, 'original_account_unchanged': source is None or source.read_bytes() == original}
            (local / 'cleanup-pending.json').write_text(json.dumps(pending, indent=2) + '\n')
            report({'type': 'terminal', 'cleanup_confirmed': False})
            return pending
        exported = subprocess.run(_wsl(config) + ['root', '--exec', config['runtime']['python_executable'], '-B',
            config['trusted_public'] + '/cursor_worker.py', 'export', config['trusted_public'] + '/config.json'],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
        if exported.returncode: raise RuntimeError('Ordinary artifact export failed')
        bundle = json.loads(exported.stdout)
        decoded = {name: base64.b64decode(value) for name, value in bundle['files'].items()}
        public = list(decoded.values()) + [json.dumps(outcome).encode()]
        if any(secret in value for secret in secrets for value in public):
            raise RuntimeError('Private-value scan withheld evidence publication')
        for name, value in decoded.items():
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts or relative.parts[0] not in {'outputs', 'evidence', 'session-state'}:
                raise ValueError('Unexpected ordinary export path')
            target = Path(job['run_root']) / relative if relative.parts[0] in {'outputs', 'session-state'} else local / Path(*relative.parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream: stream.write(value)
        session=bundle.get('session_export',{})
        session_required=bool(config.get('formal_turn'))
        session_available=session.get('available') is True
        provider_error=provider_failure(terminal,decoded.get('evidence/client.stderr.log',b'').decode('utf-8','replace'),
                                        session_available=session_available)
        result = {**terminal, 'preflight': check, 'ordinary_export_inventory': [name for name in decoded if name.startswith('outputs/')],
                  'work_export_complete': not bundle['skipped'] and (not session_required or session_available),
                  'export_skipped': bundle['skipped'], 'private_values_absent_from_public_evidence': True,
                  'session_state_preserved':session_available,'session_state_resumable':session_available,
                  'session_export':session,'provider_error':provider_error,
                  'original_account_unchanged': source is None or source.read_bytes() == original,
                  'account_accessed': synthetic is None, 'model_started': synthetic is None and terminal.get('shared_input_released') is True,
                  'windows_backend_wall_seconds': time.monotonic() - started,
                  'task_acceptance': 'Owned by the caller; no geometry or benchmark verdict is inferred'}
        result['passed'] = result.get('passed') is True and result['original_account_unchanged'] and not bundle['skipped'] and (not session_required or session_available)
        (local / 'windows-receipt.json').write_text(json.dumps(result, indent=2) + '\n')
        report({'type': 'terminal', 'cleanup_confirmed': result.get('cleanup_confirmed') is True})
        return result
    finally:
        if source is not None and source.read_bytes() != original:
            (local / 'source-change-observed.json').write_text('{"source_changed_externally_or_during_run":true}')
        del original


def run_agent(job, *, input_release_event, cancel_event, report):
    if not (Path(job['run_root']) / 'launch-started.json').is_file():
        raise RuntimeError('An exclusive run reservation is required before client entry')
    return _run(job, input_release_event=input_release_event, cancel_event=cancel_event, report=report, synthetic=None)


def validate_synthetic(job, *, input_release_event, cancel_event, report):
    """Exercise normal file handoff and an original sandbox command, never a model."""
    placeholder = b'{"accessToken":"SYNTHETIC_ONLY_CURSOR_ACCESS","refreshToken":"SYNTHETIC_ONLY_CURSOR_REFRESH"}\n'
    return _run(job, input_release_event=input_release_event, cancel_event=cancel_event, report=report, synthetic=placeholder)
