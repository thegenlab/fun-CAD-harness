"""One future authorized HPC tiny Cursor turn. Importing this file has no effects."""
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

from controller_checks import minimum_account_expiry, require_review
from host_evidence import decode_private, export_sanitized, inspect_turn, normal_values, sanitize
from stage_public import stage_public
from public_setup import PublicSetupError, failure_record, verify_adapter_release

PROGRESS = {'phase': 'not_started', 'account_read_attempted': False, 'outer_run_requested': False}


def main():
    source = Path(__file__).resolve().parent
    PROGRESS['phase'] = 'source_review'
    plan, contract, _review = require_review(source)  # Before any account or remote runtime use.
    if len(sys.argv) != 2:
        raise ValueError('Trusted desktop UTC epoch is required')
    trusted_desktop = float(sys.argv[1])
    started = time.monotonic()
    base = Path('/user/experiments/benchmark_sandbox_20260927')
    root = base / 'vm_probe_20260929'
    qemu = root / 'qemu-root'
    case = plan['case']
    if case != 'cursor-tiny-toolturn02':
        raise PublicSetupError('PREPARED_CASE_MISMATCH')
    out = root / case
    os.umask(0o077)
    PROGRESS['phase'] = 'adapter_release_verification'
    code, package = verify_adapter_release(plan, json.loads((source / 'adapter-release.json').read_text()))
    sys.path.insert(0, str(code))
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.policy import parse_policy
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.nsjail import run_nsjail, _proxy_descendants
    PROGRESS['phase'] = 'adapter_interface'
    if Path(inspect.getfile(run_nsjail)).resolve() != package / 'nsjail.py':
        raise PublicSetupError('ADAPTER_MODULE_PATH_MISMATCH')
    if 'cancel_event' not in inspect.signature(run_nsjail).parameters:
        raise PublicSetupError('ADAPTER_CANCEL_EVENT_UNAVAILABLE')
    cancel = threading.Event()
    previous = {sig: signal.signal(sig, lambda _s, _f: cancel.set()) for sig in (signal.SIGTERM, signal.SIGINT)}
    PROGRESS['phase'] = 'public_staging'
    staged = stage_public(source, root, base, qemu, case, plan)
    PROGRESS['phase'] = 'public_policy'
    policy = parse_policy({'schema_version': 1, 'mounts': staged['mounts'], 'cwd': '/work',
        'timeout_seconds': plan['limits']['outer_wall_seconds'], 'env': {'QEMU_MODULE_DIR': '/qemu/usr/lib/qemu'}}, root)
    stopped = threading.Event()
    observed = {}
    def observe():
        while not stopped.wait(.25):
            try:
                launch = json.loads((out / 'launch.json').read_text())
                for item in _proxy_descendants(launch['supervisor_pid']):
                    observed[(item['pid'], item['starttime'])] = True
            except (FileNotFoundError, ValueError, KeyError):
                pass
    thread = threading.Thread(target=observe, daemon=True)
    result = None
    original = None
    values = []
    failure = None
    failure_phase = None
    archive = out / 'rootfs/work/cursor-account.cpio.gz'
    auth_path = Path(plan['authentication']['normal_original_source'])
    host_before = {'utc': datetime.now(timezone.utc).isoformat(), 'monotonic': time.monotonic()}
    expiry = None
    original_same = None
    try:
        if cancel.is_set():
            raise InterruptedError('Cancelled before account use')
        PROGRESS['phase'] = 'normal_account_presence'
        if auth_path.is_symlink() or not auth_path.is_file():
            raise RuntimeError('Expected the exact existing normal account file')
        PROGRESS.update(phase='account_handoff_validation', account_read_attempted=True)
        original = auth_path.read_bytes()
        if not 0 < len(original) <= 524288:
            raise RuntimeError('Unexpected single account file size')
        trusted_now = max(time.time(), trusted_desktop + time.monotonic() - started)
        expiry = minimum_account_expiry(original, contract, plan['limits'], trusted_now=trusted_now)
        values = normal_values(json.loads(original))
        ticket = staged['fixture'] / 'expiry-ticket.json'
        ticket.write_text(json.dumps(expiry))
        mapping_file = staged['fixture'] / 'mapping.json'
        mapping = json.loads(mapping_file.read_text())
        mapping['/runtime-login/expiry-ticket.json'] = ticket.name
        mapping_file.write_text(json.dumps(mapping))
        thread.start()
        PROGRESS.update(phase='outer_runtime', outer_run_requested=True)
        result = run_nsjail(policy, ['/usr/bin/python3', '-I', '/fixture/outer_entry.py'], out,
            input_data=original, cancel_event=cancel,
            nsjail_executable=base / 'upstream_nsjail/source/nsjail', tini_executable='/usr/bin/tini',
            allowed_domains=plan['transport']['allowed_domains'], proxy_runtime={
                'node_executable': str(base / 'agent_runtime_readiness/public-sources/cursor/node'),
                'srt_entrypoint': str(base / 'upstream_proxy/node_modules/@anthropic-ai/sandbox-runtime/dist/cli.js'),
                'proxy_bridge_script': str(base / 'upstream_proxy/proxy_bridge.mjs'),
                'socat_executable': str(base / 'upstream_nsjail/deps/usr/bin/socat')})
    except Exception as exc:
        failure = type(exc).__name__  # Never print account/parser/provider exception content.
        failure_phase = PROGRESS['phase']
    finally:
        stopped.set()
        if thread.ident is not None:
            thread.join(timeout=2)
        if result is None and (out / 'result.json').is_file():
            result = json.loads((out / 'result.json').read_text())
        if result is not None and result.get('cleanup_confirmed') is True:
            archive.unlink(missing_ok=True)
        if original is not None:
            try:
                original_same = not auth_path.is_symlink() and auth_path.read_bytes() == original
            except OSError:
                original_same = False
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    PROGRESS['phase'] = 'evidence_processing'
    out.mkdir(mode=0o700, exist_ok=True)
    out.chmod(0o700)
    result = result or {}
    remaining = []
    for pid, start in observed:
        try:
            fields = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
            if fields[19] == start and fields[0] != 'Z':
                remaining.append({'pid': pid, 'starttime': start})
        except FileNotFoundError:
            pass
    stdout = (out / 'stdout.log').read_text(errors='replace') if (out / 'stdout.log').is_file() else ''
    stderr = (out / 'stderr.log').read_text(errors='replace') if (out / 'stderr.log').is_file() else ''
    records = {}
    for line in stdout.splitlines():
        for prefix in ('OUTER_RUNTIME_GUARD=', 'CURSOR_HANDOFF_STATUS=', 'CURSOR_TINY_GUEST_RESULT='):
            if line.startswith(prefix):
                try:
                    records[prefix[:-1]] = json.loads(line[len(prefix):])
                except ValueError:
                    pass
    files = {}
    export_error = None
    try:
        files = decode_private(stdout, out / 'private-guest-evidence')
    except Exception as exc:
        export_error = type(exc).__name__
    turn = inspect_turn(files, plan['exact_shell_command']) if files else {'guest_candidate_passed': False}
    known_absent = not any(v in text for v in values for text in [stdout, stderr, *[x.decode('utf-8', 'replace') for x in files.values()]])
    cleanup = result.get('cleanup_confirmed') is True and result.get('proxy_cleanup_confirmed') is True and not remaining
    guest_clean = turn.get('guest_summary', {}).get('guest_agent_cleanup_confirmed') is True and turn.get('guest_summary', {}).get('auth_absent_after_stop') is True
    release = bool(cleanup and guest_clean and original_same is True and not archive.exists() and export_error is None)
    public_files = []
    if release:
        public_files = export_sanitized(files, out / 'public', values)
    outer = records.get('OUTER_RUNTIME_GUARD', {})
    outer_ok = outer == {'no_new_privs': 1, 'seccomp': 2, 'capabilities_zero': True, 'outer_proc_absent': True}
    receipt = {'schema_version': 1, 'case': case, 'scope': 'One original Cursor ordinary tool turn; no benchmark or physics certification',
        'status': result.get('status'), 'returncode': result.get('returncode'), 'failure_type': failure, 'failure_phase': failure_phase,
        'adapter_code_root': str(code), 'adapter_release_verified': True,
        'wall_seconds': result.get('wall_seconds'), 'preparation_seconds': result.get('preparation_seconds'),
        'remote_controller_wall_seconds': time.monotonic() - started, 'cleanup_confirmed': cleanup,
        'observed_process_count': len(observed), 'remaining_observed_processes': remaining,
        'original_auth_unchanged': original_same, 'temporary_archive_removed': not archive.exists(),
        'expiry_check': expiry, 'known_account_values_absent_from_private_evidence': known_absent,
        'public_export_released': release, 'public_export_files': public_files, 'export_error_type': export_error,
        'peer_host_positive_control': staged['peer_positive_control'], 'peer_host_path': staged['peer'],
        'outer_runtime_guard': outer, 'turn': turn, 'force_used': False, 'inner_srt_used': False,
        'memory_boundary': 'unverified', 'overall_credential_isolation_accepted': False, 'physics_certified': False,
        'timing': {'host_before_run': host_before, 'host_post_run_log_capture': {'utc': datetime.now(timezone.utc).isoformat(), 'monotonic': time.monotonic()},
                   'guest': json.loads(files.get('private/clock.json', b'{}')), 'capture_kind': 'post_run_log_read',
                   'clock_setting_performed': False, 'cross_vm_monotonic_comparison_valid': False},
        'ordinary_tool_turn_candidate_passed': bool(not failure and result.get('status') == 'completed' and result.get('returncode') == 0
            and release and known_absent and outer_ok and turn.get('guest_candidate_passed') is True)}
    # Exported receipt is a sanitized derivative too; actual client/tool fields can contain arbitrary text.
    receipt = json.loads(sanitize(json.dumps(receipt), values))
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(json.dumps(failure_record(exc, PROGRESS)), flush=True)
        raise SystemExit(2)
