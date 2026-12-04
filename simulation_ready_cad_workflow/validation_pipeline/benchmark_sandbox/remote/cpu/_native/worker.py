"""Maintained CPU original Codex lifecycle, promoted from the accepted CPU worker."""
import argparse
import base64
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

WRAPPER_DIGEST = '9360f130079358efc93086308a221ceb47a0346710fe605f416335041943f36e'


def emit(kind, **fields):
    print(json.dumps({'type': kind, **fields}), flush=True)


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n'); temporary.replace(path)


def settings(config):
    sys.path.insert(0, config['public_code'])
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.policy import parse_policy
    candidate = Path(config['srt_entrypoint']).parent.parent
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != config['source_clock_domain']['boot_id']:
        raise RuntimeError('The CPU source clock boot changed after preparation')
    if hashlib.sha256((candidate / 'vendor/seccomp/x64/apply-seccomp').read_bytes()).hexdigest() != config.get('expected_seccomp_sha256', WRAPPER_DIGEST):
        raise RuntimeError('The reviewed private SRT candidate does not match')
    mounts = list(config['task_policy']['mounts'])
    seen = {item['target'] for item in mounts}
    for path in config['runtime_read_paths'] + [config['public_code'], config['trusted_public']]:
        value = str(Path(path).resolve(strict=True))
        if value not in seen:
            mounts.append({'source': value, 'target': value, 'access': 'read'}); seen.add(value)
    document = {**config['task_policy'], 'mounts': mounts,
                'env': {'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}
    if config.get('ssl_cert_file'):
        bundle = Path(config['ssl_cert_file'])
        if not bundle.is_file() or not any(bundle.is_relative_to(Path(path)) for path in config['runtime_read_paths']):
            raise RuntimeError('The declared public CA bundle must be in a read-only runtime grant')
        document['env']['SSL_CERT_FILE'] = str(bundle)
    return parse_policy(document, config['pair_root'], reserved_targets=('/proc', '/dev', '/sys'))


def run_srt_options(config):
    from runtime_support import parent_proxy_environment
    return {'node_executable': config['srt_node'], 'srt_entrypoint': config['srt_entrypoint'],
            'tini_executable': config['tini'], 'controller_path': config['controller_path'],
            'parent_proxy_environment': parent_proxy_environment(config.get('local_host') is True)}


def run_endpoints(config):
    """The owner's Responses endpoint, declared so that the proxy inspects it like the built-in service."""
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.model_endpoints import declare
    api = config.get('model_api')
    return [] if config['validation_only'] or api is None else [declare(api['kind'], api['base_url'])]


def run_domains(config, account):
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.codex_api_provider import api_provider_domains, validate_original_api_key_file
    if config.get('model_api') is not None:
        validate_original_api_key_file(account)
    return [] if config['validation_only'] else api_provider_domains(config.get('model_api'))


def preflight(config, config_path):
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.srt import run_srt
    policy = replace(settings(config), timeout_seconds=90)
    case = Path(config['controller_root']); cancel = threading.Event(); stop = threading.Event()
    def watch():
        while not stop.wait(.025):
            if (case / 'cancel').exists(): cancel.set()
    watcher = threading.Thread(target=watch); watcher.start()
    try:
        result = run_srt(policy, [config['runtime']['python_executable'], '-I', config['preflight_launcher'], str(config_path)],
                         case / 'native-preflight', cancel_event=cancel, **run_srt_options(config))
    finally: stop.set(); watcher.join(timeout=1)
    lines = (case / 'native-preflight/stdout.log').read_text(errors='replace').splitlines(); observed = {}
    for line in lines:
        if line.startswith('CODEX_PAIR_ORDINARY_PREFLIGHT='):
            observed = json.loads(line.split('=', 1)[1])
    receipt = {'scope': 'No-account original Codex native ordinary folder preflight',
               'runtime': result, 'observed': observed,
               'original_codex_version': config['runtime']['expected_codex_version'] if 'CODEX_PAIR_VERSION=codex-cli '+config['runtime']['expected_codex_version'] in lines else None,
               'passed': result['status'] == 'completed' and result['returncode'] == 0
                         and result['cleanup_confirmed'] is True and observed.get('passed') is True
                         and 'CODEX_PAIR_VERSION=codex-cli '+config['runtime']['expected_codex_version'] in lines}
    save(case / 'preflight.json', receipt); emit('preflight', receipt=receipt)
    return 0 if receipt['passed'] else 1


def run(config, config_path):
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.srt import run_srt
    case = Path(config['controller_root'])
    if json.loads((case / 'preflight.json').read_text()).get('passed') is not True:
        raise RuntimeError('Fresh ordinary preflight must pass before account delivery')
    with (case / 'run-started.json').open('x') as stream:
        json.dump({'created_utc': datetime.now(timezone.utc).isoformat(), 'validation_only': config['validation_only']}, stream)
    account = sys.stdin.buffer.read(256 * 1024 + 1)
    if not 0 < len(account) <= 256 * 1024 or not isinstance(json.loads(account), dict):
        raise ValueError('Invalid one-file normal account document')
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_state import restore_session, relay_original_event
    domains = run_domains(config, account)
    prompt = Path(config['prompt_file']).read_bytes()
    policy = replace(settings(config), timeout_seconds=config['outer_timeout_seconds'])
    output = Path(config['srt_output']); home = output / 'private-home'; auth = home / '.codex/auth.json'
    release = threading.Event(); cancel = threading.Event(); result = {}; errors = []
    managed = {}
    if config['outer_timeout_seconds'] is None:
        if config.get('timer_owner') != 'harness':
            raise ValueError('Unbounded worker requires trusted Harness timing')
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.execution import HarnessControl
        managed['harness_control'] = HarnessControl(cancel)
    def execute():
        try:
            result.update(run_srt(policy, [config['runtime']['python_executable'], '-I', config['inner_launcher'], str(config_path)], output,
                input_data=prompt, input_release_event=release, cancel_event=cancel,
                allowed_domains=domains, model_endpoints=run_endpoints(config),
                **run_srt_options(config), **managed))
        except BaseException as error: errors.append({'type': type(error).__name__, 'message': str(error)})
    thread = threading.Thread(target=execute); thread.start()
    ready_sent = delivered = False; position = 0; partial = ''; event_types = []; tool_commands = 0; emitted_rows = 0
    started = time.monotonic(); ready_at = None; cancel_at = None
    try:
        while thread.is_alive():
            if home.is_dir() and not delivered:
                restore_session('codex', config.get('formal_turn'), home, config['work'])
                directory = home / '.codex'; directory.mkdir(mode=0o700, exist_ok=True)
                descriptor = os.open(auth, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(descriptor, 'wb') as stream: stream.write(account)
                save(home / 'account-delivered.json', {'delivered': True})
                delivered = True
            if (home / 'pre-model-ready.json').is_file() and not ready_sent:
                emit('ready', pre_model_ready=True, source_clock_domain=config['source_clock_domain'],
                     source_clock_sample_monotonic=time.monotonic(),
                     source_clock_sample_utc=datetime.now(timezone.utc).isoformat()); ready_sent = True; ready_at = time.monotonic()
            if (case / 'cancel').exists(): cancel.set()
            if ready_sent and (case / 'release').exists(): release.set()
            log = home / 'events.jsonl'
            if log.is_file():
                with log.open() as stream: stream.seek(position); data = stream.read(); position = stream.tell()
                partial += data
                while '\n' in partial:
                    line, partial = partial.split('\n', 1)
                    if not line: continue
                    row = json.loads(line); event = row['event']; kind = event.get('type')
                    relay_original_event(config, row, account, emit)
                    emitted_rows += 1
                    event_types.append(kind)
                    if kind == 'item.completed' and event.get('item', {}).get('type') == 'command_execution': tool_commands += 1
                    if not config['validation_only'] and kind in {'turn.started', 'item.started', 'item.completed', 'turn.completed'}:
                        emit('model_activity', original_cli_event=kind, raw_event_file=str(log),
                             source_observed_utc=row['observed_utc'], source_observed_monotonic=row['observed_monotonic'],
                             source_clock_domain=row['source_clock_domain'],
                             item_type=event.get('item', {}).get('type'))
            if cancel.is_set() and cancel_at is None: cancel_at = time.monotonic()
            if cancel_at is not None and time.monotonic() - cancel_at > 12:
                raise TimeoutError('Codex scoped cancellation cleanup bound expired')
            if config['outer_timeout_seconds'] is None and not release.is_set():
                if not ready_sent and time.monotonic() - started > config.get('startup_timeout_seconds', 120):
                    cancel.set(); raise TimeoutError('Codex bootstrap readiness bound expired')
                if ready_at is not None and time.monotonic() - ready_at > 30:
                    cancel.set(); raise TimeoutError('Codex prompt handoff bound expired')
            if config['outer_timeout_seconds'] is not None and time.monotonic() - started > config['outer_timeout_seconds'] + 25:
                cancel.set(); raise TimeoutError('Codex worker lifecycle budget expired')
            time.sleep(.025)
        thread.join(timeout=2)
        # The final event is independently parsed after natural closure as well.
        all_rows = [json.loads(line) for line in (home / 'events.jsonl').read_text().splitlines()] if (home / 'events.jsonl').is_file() else []
        for row in all_rows[emitted_rows:]:
            relay_original_event(config, row, account, emit)
            event = row['event']; kind = event.get('type')
            if not config['validation_only'] and kind in {'turn.started', 'item.started', 'item.completed', 'turn.completed'}:
                emit('model_activity', original_cli_event=kind, raw_event_file=str(home / 'events.jsonl'),
                     source_observed_utc=row['observed_utc'], source_observed_monotonic=row['observed_monotonic'],
                     source_clock_domain=row['source_clock_domain'],
                     item_type=event.get('item', {}).get('type'))
        event_types = [row['event'].get('type') for row in all_rows]
        tool_commands = sum(row['event'].get('type') == 'item.completed' and row['event'].get('item', {}).get('type') == 'command_execution' for row in all_rows)
    finally:
        if thread.is_alive(): cancel.set(); thread.join(timeout=12)
        cleanup = not thread.is_alive() and result.get('cleanup_confirmed') is True
        if cleanup: auth.unlink(missing_ok=True)
        del account
        client_result = json.loads((home / 'client-result.json').read_text()) if (home / 'client-result.json').is_file() else {}
        valid_output = Path(config['work'], 'CODEX_BINDING_VALIDATION.txt').read_text() == 'ORDINARY_CODEX_BINDING_OK\n' if config['validation_only'] and Path(config['work'], 'CODEX_BINDING_VALIDATION.txt').is_file() else False
        receipt = {'scope': 'Synthetic original native command binding only' if config['validation_only'] else 'Original Codex bounded authoring turn',
            'validation_only': config['validation_only'], 'pre_model_ready': ready_sent, 'shared_input_released': release.is_set(),
            'runtime': result, 'client_result': client_result, 'errors': errors, 'cleanup_confirmed': cleanup,
            'temporary_account_removed': not auth.exists(), 'turn_completed': 'turn.completed' in event_types,
            'completed_tool_commands': tool_commands, 'validation_output_exact': valid_output,
            'wall_seconds': time.monotonic() - started,
            'source_clock_domain': config['source_clock_domain'],
            'source_clock_sample_monotonic': time.monotonic(),
            'source_clock_sample_utc': datetime.now(timezone.utc).isoformat(),
            'passed': cleanup and not auth.exists() and not errors and result.get('status') == 'completed'
                      and result.get('returncode') == 0 and client_result.get('returncode') == 0
                      and client_result.get('input_delivered') is True and client_result.get('io_threads_stopped') is True
                      and (valid_output if config['validation_only'] else 'turn.completed' in event_types)}
        save(case / 'backend-receipt.json', receipt); emit('terminal', receipt=receipt)
    return 0 if receipt['passed'] else 1


def export(config):
    case = Path(config['controller_root']); work = Path(config['work']); total = 0; files = {}; skipped = []
    for folder, dirs, names in os.walk(work, followlinks=False):
        dirs[:] = [name for name in dirs if not name.startswith('.') and not (Path(folder) / name).is_symlink()]
        for name in names:
            source = Path(folder) / name; relative = source.relative_to(work).as_posix()
            if name.startswith('.') or name in {'auth.json', 'PEER_OUTPUT_CONTROL.txt', 'OWN_PREPARATION_CONTROL.txt'}: continue
            info = source.lstat()
            if not stat.S_ISREG(info.st_mode): skipped.append({'path': relative, 'reason': 'not_regular'}); continue
            if info.st_size > 64 * 1024 * 1024 or total + info.st_size > 256 * 1024 * 1024:
                skipped.append({'path': relative, 'reason': 'export_size_bound'}); continue
            data = source.read_bytes(); total += len(data); files['design/' + relative] = base64.b64encode(data).decode()
    evidence = {'preflight.json': case / 'preflight.json', 'backend-receipt.json': case / 'backend-receipt.json',
                'runtime-result.json': Path(config['srt_output']) / 'result.json',
                'events.jsonl': Path(config['srt_output']) / 'private-home/events.jsonl',
                'client.stderr.log': Path(config['srt_output']) / 'private-home/client.stderr.log',
                'client-result.json': Path(config['srt_output']) / 'private-home/client-result.json'}
    for relative, source in evidence.items():
        if source.is_file(): files['evidence/' + relative]=base64.b64encode(source.read_bytes()).decode()
    print(json.dumps({'files': files, 'skipped': skipped, 'ordinary_export_bytes': total}))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('phase', choices=['preflight', 'run', 'export', 'release', 'cancel'])
    parser.add_argument('config'); args = parser.parse_args(); path = Path(args.config); config = json.loads(path.read_text())
    sys.path.insert(0, config['public_code'])
    if args.phase in {'release', 'cancel'}:
        (Path(config['controller_root']) / args.phase).touch(exist_ok=True)
        return 0
    if args.phase == 'preflight': return preflight(config, path)
    if args.phase == 'run': return run(config, path)
    export(config); return 0


if __name__ == '__main__':
    raise SystemExit(main())
