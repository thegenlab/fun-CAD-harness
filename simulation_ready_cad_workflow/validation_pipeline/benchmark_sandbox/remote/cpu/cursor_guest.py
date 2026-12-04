"""Reusable CPU Cursor guest launcher with explicit folders, allocation and trusted runtime."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time

from ..hpc import prepare_hpc
from ..hpc.prepare import load_file_module, package_manifest
from ..hpc.spec import contains, exclude_account, load_spec
from ..hpc.timing import guest_startup_guard, require_harness_control
from ...policy import parse_policy
from ...srt import run_srt
from ._native.runtime_support import parent_proxy_environment

PROFILE_FIELDS = {'schema_version', 'backend', 'allocation_id', 'node', 'uid', 'gid', 'runtime_base',
    'adapter_code_root', 'srt_node', 'srt_entrypoint', 'tini', 'controller_path', 'runtime_read_paths', 'normal_account_source'}
WRAPPER_SHA256 = '9360f130079358efc93086308a221ceb47a0346710fe605f416335041943f36e'
ALLOWED_DOMAINS = ['*.cursor.sh', 'cursor.com', '*.cursor.com']
HELPERS = Path(__file__).resolve().parent / '_guest'


def _save(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)


def _digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            result.update(chunk)
    return result.hexdigest()


def _linux_path(value):
    if (not isinstance(value, str) or not value.startswith('/') or value == '/'
            or str(PurePosixPath(value)) != value or '..' in PurePosixPath(value).parts
            or re.search(r'[\s\x00-\x1f\x7f,\\]', value)):
        raise ValueError('Runtime paths must be explicit normalized non-root Linux paths without whitespace or commas')
    return value


def load_runtime_profile(value):
    profile = dict(value) if isinstance(value, dict) else json.loads(Path(value).read_text(encoding='utf-8'))
    if (not isinstance(profile, dict) or set(profile) != PROFILE_FIELDS
            or type(profile['schema_version']) is not int or profile['schema_version'] != 1
            or profile['backend'] != 'cpu_srt_guest'):
        raise ValueError('Exactly the documented version1 cpu_srt_guest runtime profile fields are required')
    for name in ('uid', 'gid'):
        if type(profile[name]) is not int or profile[name] < 1:
            raise ValueError('The existing non-root CPU allocation UID/GID are required')
    if not isinstance(profile['allocation_id'], str) or not profile['allocation_id'].isdigit():
        raise ValueError('An explicit existing allocation ID is required')
    if not isinstance(profile['node'], str) or not re.fullmatch(r'[A-Za-z0-9_.-]+', profile['node']):
        raise ValueError('An explicit compute node is required')
    for name in ('runtime_base', 'adapter_code_root', 'srt_node', 'srt_entrypoint', 'tini', 'normal_account_source'):
        _linux_path(profile[name])
    for name in ('controller_path', 'runtime_read_paths'):
        if not isinstance(profile[name], list) or not profile[name]:
            raise ValueError(name + ' must be an explicit nonempty list')
        for value in profile[name]:
            _linux_path(value)
    account = PurePosixPath(profile['normal_account_source'])
    for value in [profile['runtime_base'], profile['adapter_code_root'], *profile['runtime_read_paths']]:
        if PurePosixPath(value) == account or PurePosixPath(value) in account.parents:
            raise ValueError('A public runtime grant would expose the normal account source')
    return profile


def prepare_cpu_cursor(spec_path, output_directory, *, runtime_profile=None, planned_runtime=None):
    if runtime_profile is not None and planned_runtime is not None:
        raise ValueError('Specify either runtime_profile or planned_runtime, not both')
    profile = load_runtime_profile(runtime_profile) if runtime_profile is not None else None
    if planned_runtime is not None:
        if not isinstance(planned_runtime, dict) or planned_runtime.get('outer_backend') != 'cpu_srt_guest':
            raise ValueError('CPU Cursor preparation requires cpu_srt_guest')
        descriptor = planned_runtime.get('runtime_descriptor')
        if descriptor != {'trusted_profile_required_at_run': True}:
            profile = load_runtime_profile(descriptor)
    task = load_spec(spec_path, account_source=profile['normal_account_source'] if profile else None)
    if task['client'] != 'cursor':
        raise ValueError('This entry prepares only the original Cursor client')
    runtime = planned_runtime or {'outer_backend': 'cpu_srt_guest', 'runtime_descriptor': profile or {'trusted_profile_required_at_run': True}}
    return prepare_hpc(spec_path, output_directory, planned_runtime=runtime)


def _require_host(profile):
    if (sys.platform != 'linux' or os.environ.get('SLURM_JOB_ID') != profile['allocation_id']
            or platform.node().split('.')[0] != profile['node'].split('.')[0]
            or (os.getuid(), os.getgid()) != (profile['uid'], profile['gid'])):
        raise RuntimeError('Run only inside the explicitly selected existing CPU allocation and identity')
    parent_proxy_environment()
    from ... import srt
    expected = Path(profile['adapter_code_root']) / 'simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox/srt.py'
    if Path(srt.__file__).resolve() != expected.resolve(strict=True):
        raise RuntimeError('The imported maintained adapter differs from the selected installed repository')
    candidate = Path(profile['srt_entrypoint']).parent.parent / 'vendor/seccomp/x64/apply-seccomp'
    exclude_account({'prompt_file': candidate}, profile['normal_account_source'])
    if _digest(candidate) != WRAPPER_SHA256:
        raise RuntimeError('The reviewed private SRT wrapper differs')


def _exclude_runtime_target(target, profile):
    target = Path(target).resolve()
    protected = [profile['runtime_base'], profile['adapter_code_root'],
        str(Path(profile['srt_entrypoint']).parent.parent), str(Path(profile['srt_node']).parent),
        str(Path(profile['tini']).parent), *profile['controller_path']]
    for value in profile['runtime_read_paths']:
        path = Path(value).resolve()
        protected.append(str(path.parent if path.is_file() else path))
    for value in protected:
        public = Path(value).resolve()
        if contains(public, target) or contains(target, public):
            raise ValueError('Fresh run output must be disjoint from every installed public runtime region')


def _verify_bundle(bundle, profile):
    bundle = Path(bundle).resolve(strict=True)
    if not bundle.is_dir():
        raise ValueError('A prepared public package directory is required')
    exclude_account({'input_directory': bundle}, profile['normal_account_source'])
    expected = json.loads((bundle / 'package-manifest.json').read_text())
    if package_manifest(bundle) != expected:
        raise ValueError('Prepared public package changed after preparation')
    record = json.loads((bundle / 'prepared.json').read_text())
    if record.get('client') != 'cursor' or record['planned_runtime']['outer_backend'] != 'cpu_srt_guest':
        raise ValueError('This CPU runner only accepts a prepared CPU Cursor package')
    descriptor = record['planned_runtime']['runtime_descriptor']
    if descriptor != {'trusted_profile_required_at_run': True} and descriptor != profile:
        raise ValueError('The selected runtime profile differs from the prepared trusted descriptor')
    task = record['task']
    exclude_account({key: task[key] for key in ('source_spec', 'prompt_file', 'input_directory', 'reference_directory')}, profile['normal_account_source'])
    target = Path(task['newremote_run_root']).resolve()
    _exclude_runtime_target(target, profile)
    if contains(target, bundle) or contains(bundle, target):
        raise ValueError('Prepared package and fresh execution output must be disjoint')
    exclude_account({'input_directory': target}, profile['normal_account_source'])
    payload = bundle / record['payload_directory']
    checks = load_file_module(payload / 'controller_checks.py', '_cpu_cursor_checks_' + expected['bundle_digest'][:16])
    plan = json.loads((payload / 'launch-plan.json').read_text())
    contract = json.loads((payload / 'startup-contract.json').read_text())
    checks.validate_public_plan(plan, contract)
    if plan['pair']['phase'] != 'task' or plan['transport']['allowed_domains'] != ALLOWED_DOMAINS:
        raise ValueError('Only generic task completion and the original transport domains are supported')
    if plan['client']['model'] != task['model'] or plan['limits']['model_seconds'] != task['timeout_seconds']:
        raise ValueError('Prepared model or budget differs from the task specification')
    return bundle, record, expected, payload, checks, plan, contract


def _public_manifest(profile):
    base = Path(profile['runtime_base']).resolve(strict=True)
    exclude_account({'input_directory': base}, profile['normal_account_source'])
    manifest = json.loads((base / 'public-manifest.json').read_text())
    known = set()
    for row in manifest['files']:
        relative = PurePosixPath(row['target'])
        if relative.is_absolute() or '..' in relative.parts or str(relative) != row['target']:
            raise ValueError('Public runtime manifest contains an invalid target')
        path = base.joinpath(*relative.parts)
        if not contains(base, path.resolve(strict=True)):
            raise ValueError('Public runtime entry leaves its declared prefix')
        info = path.lstat()
        if row['kind'] == 'file':
            good = stat.S_ISREG(info.st_mode) and info.st_size == row['bytes'] and _digest(path) == row['sha256']
        elif row['kind'] == 'symlink':
            good = stat.S_ISLNK(info.st_mode) and os.readlink(path) == row['link']
        else:
            good = False
        if not good or row['target'] in known:
            raise ValueError('Named public runtime does not match its frozen manifest')
        known.add(row['target'])
    if any(row['target'] not in known for row in list(manifest['support'].values()) + list(manifest['drivers'].values())):
        raise ValueError('Guest support refers to a file outside the public manifest')
    return base, manifest


def _preflight_init(text):
    # Keep the actual native MAIN/headless preflight, stop before the auth guardian.
    for name in ('START', 'STOP_EVENTS', 'CAPTURE'):
        begin, end = '# FORMAL_' + name + '_BEGIN\n', '# FORMAL_' + name + '_END\n'
        if begin in text:
            if text.count(begin) != 1 or text.count(end) != 1:
                raise ValueError('Formal preflight attachment markers differ')
            start = text.index(begin)
            finish = text.index(end, start) + len(end)
            replacement='/usr/bin/cad-python -I /reference/private_export.py\nexport_exit=$?\n' if name=='CAPTURE' else ''
            text = text[:start] + replacement + text[finish:]
    guardian = ('    /usr/bin/cad-python /reference/guest_guardian.py > /run/cursor-private/guardian.status.log '
                '2> /run/cursor-private/guardian.error.log\n    guardian_exit=$?')
    if text.count(guardian) != 1:
        raise ValueError('Accepted guest guardian anchor changed')
    text = text.replace(guardian, '    guardian_exit=0')
    for line in ('/bin/busybox insmod /drivers/failover.ko || failed 121\n',
                 '/bin/busybox insmod /drivers/net_failover.ko || failed 122\n',
                 '/bin/busybox insmod /drivers/virtio_net.ko || failed 123\n',
                 '/bin/busybox ip addr add 10.0.2.15/24 dev eth0 || failed 124\n',
                 '/bin/busybox ip link set eth0 up || failed 125\n',
                 '/bin/busybox ip route add default via 10.0.2.2 || failed 126\n'):
        if text.count(line) != 1:
            raise ValueError('Accepted guest network anchor changed')
        text = text.replace(line, '')
    return text


def _stage(root, payload, profile, plan, *, preflight):
    base, manifest = _public_manifest(profile)
    fixture = root / 'fixture'
    fixture.mkdir(mode=0o700)
    work = root / 'private-work'
    work.mkdir(mode=0o700)
    (root / 'artifacts').mkdir(mode=0o700)
    init = (payload / 'guest-init').read_text()
    if preflight:
        init = _preflight_init(init)
    with (fixture / 'init').open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(init)
    for name in ('outer.py', 'build_initramfs.py'):
        shutil.copyfile(HELPERS / name, fixture / name)
    if plan.get('formal_turn'):
        shutil.copyfile(Path(__file__).resolve().parents[2] / 'serial_capture.py', fixture / 'serial_capture.py')
    subprocess.run(['/bin/sh', '-n', str(fixture / 'init')], check=True, timeout=10)
    extras = {target: str(base / row['target']) for target, row in manifest['support'].items()}
    for target, row in manifest['drivers'].items():
        path = fixture / Path(target).name
        path.write_bytes(gzip.decompress((base / row['target']).read_bytes()))
        extras[target] = str(path)
    names = ('component.cjs', 'guard.cjs', 'tool_turn.cjs', 'collector.py', 'guest_preflight.py',
        'guest_guardian.py', 'startup_observation.py', 'controller_checks.py', 'private_export.py',
        'launch-plan.json', 'startup-contract.json', 'review.json', 'guest_progress.py', 'guest_workspace.py')
    if any(not (payload / name).is_file() or (payload / name).is_symlink() for name in names):
        raise ValueError('A required maintained guest helper is missing from the prepared public bundle')
    extras.update({'/reference/' + name: str(payload / name) for name in names})
    for folder, guest in (('data/task', '/task'), ('data/reference', '/reference')):
        for path in sorted((payload / folder).rglob('*')):
            if path.is_file():
                key = guest + '/' + path.relative_to(payload / folder).as_posix()
                if key in extras:
                    raise ValueError('Declared public data collides with a trusted guest helper')
                extras[key] = str(path)
    extras['/task/PROMPT.txt'] = str(payload / 'PROMPT.txt')
    if plan.get('formal_turn') and not preflight:
        for path in (payload / 'formal-private').rglob('*'):
            if path.is_file():
                extras['/formal-private/' + path.relative_to(payload / 'formal-private').as_posix()] = str(path)
    peer = root / 'preflight-peer.txt'
    peer.write_text('SYNTHETIC_PEER_TASK\n')
    if peer.read_text() != 'SYNTHETIC_PEER_TASK\n':
        raise RuntimeError('Allocation-identity peer positive control failed')
    case = {'base': '/home/agent', 'work': '/home/agent/work', 'reference': '/reference',
            'peer': str(peer), 'command': '/opt/cursor/node /reference/tool_turn.cjs'}
    hook_policy={'command': case['command'], 'work': case['work']}
    if plan.get('formal_turn'):
        case.update(work=plan['formal_turn']['cwd'],formal_cursor_policy=plan['formal_turn']['formal_cursor_policy'])
        hook_policy=plan['formal_turn']['formal_cursor_policy']
    for name, value in [('case.json', case), ('hook-policy.json', hook_policy)]:
        _save(fixture / name, value)
        extras['/reference/' + name] = str(fixture / name)
    extras['/runtime-login/expiry-ticket.json'] = str(fixture / 'expiry-ticket.json')
    relay = shutil.which('socat', path=':'.join(profile['controller_path']))
    if not relay:
        raise RuntimeError('The explicitly selected transport utility is unavailable')
    _linux_path(relay)
    archive = work / ('public.cpio.gz' if preflight else 'account.cpio.gz')
    config = {'extras': extras, 'socat': relay, 'runtime_base': str(base), 'archive': str(archive), 'preflight_only': preflight}
    if plan.get('formal_turn'):
        from ...formal_limits import CAPTURE_BYTES
        config['formal_capture_limit_bytes'] = CAPTURE_BYTES
    if plan.get('formal_turn') and not preflight:
        config['formal_stop_pipe'] = str(work / 'formal-stop')
    if plan.get('formal_turn'):
        chrono=plan['formal_turn'].get('chrono')
        if chrono:
            image=Path(chrono['source']).resolve(strict=True)
            if image.stat().st_mode & 0o222 or _digest(image)!=chrono['sha256']:
                raise ValueError('Formal Chrono image differs from its immutable source pin')
            exclude_account({'prompt_file':image},profile['normal_account_source'])
            config['chrono_image']=str(image)
    _save(fixture / 'config.json', config)
    paths = profile['runtime_read_paths'] + [str(base / name) for name in ('qemu', 'images', 'support')] + [str(payload), str(fixture)]
    if config.get('chrono_image'):paths.append(str(Path(config['chrono_image']).parent))
    canonical = dict.fromkeys(str(Path(path).resolve(strict=True)) for path in paths)
    for path in canonical:
        exclude_account({'input_directory': path}, profile['normal_account_source'])
    mounts = [{'source': path, 'target': path, 'access': 'read'} for path in canonical]
    mounts.append({'source': str(work), 'target': str(work), 'access': 'write'})
    policy = parse_policy({'schema_version': 1, 'mounts': mounts, 'cwd': str(work),
        'timeout_seconds': plan['limits']['public_boot_preflight_seconds'] + 60 if preflight else plan['limits']['outer_wall_seconds'],
        'env': {'QEMU_MODULE_DIR': str(base / 'qemu/usr/lib/qemu')}}, root, reserved_targets=('/proc', '/dev', '/sys'))
    guest_paths={'input':'/task','reference':'/reference','workspace':case['work']}
    if plan.get('formal_turn'):guest_paths['source_workspace']=plan['formal_turn']['work']
    _save(root / 'stage-receipt.json', {'passed': True, 'public_runtime_files_verified': len(manifest['files']),
        'account_accessed': False, 'model_started': False, 'guest_paths': guest_paths,
        'mounts': mounts, 'native_sandbox_enabled': True})
    return fixture, archive, policy


def _preflight_passed(files, runtime):
    ordinary = json.loads(files.get('private/ordinary-preflight.json', b'{}'))
    summary = json.loads(files.get('private/summary.json', b'{}'))
    passed = (runtime.get('status') == 'completed' and runtime.get('returncode') == 0
        and runtime.get('cleanup_confirmed') is True and ordinary.get('passed') is True
        and ordinary.get('effective_native_workspace_network_deny_preflight') is True
        and summary.get('guest_agent_cleanup_confirmed') is True
        and all(summary.get(name) == 0 for name in ('component_exit', 'preflight_exit', 'preflight_cleanup_exit', 'final_cleanup_exit')))
    return {'passed': passed, 'native_preflight': ordinary, 'guest_cleanup': summary}


def run_prepared(bundle, runtime_profile, *, cancel_event=None, preflight_only=False, trusted_now=None, harness_control=None, capture_limit_bytes=None):
    profile = load_runtime_profile(runtime_profile)
    bundle, record, expected, payload, checks, plan, contract = _verify_bundle(bundle, profile)
    if not preflight_only:
        require_harness_control(record['task']['timeout_seconds'], harness_control, cancel_event)
    _require_host(profile)
    cancel = cancel_event if cancel_event is not None else threading.Event()
    if cancel.is_set():
        return {'passed': False, 'status': 'cancelled_before_start', 'account_accessed': False}
    target = Path(record['task']['newremote_run_root'])
    identity = {'bundle_digest': expected['bundle_digest'], 'runtime_profile': profile}
    if preflight_only:
        target.mkdir(parents=True, mode=0o700, exist_ok=False)
        _save(target / 'execution-identity.json', identity)
    else:
        if json.loads((target / 'execution-identity.json').read_text()) != identity:
            raise ValueError('Actual run must use the exact preflight package and runtime profile')
        prior = json.loads((target / 'preflight/receipt.json').read_text())
        if prior.get('passed') is not True or prior.get('cleanup_confirmed') is not True:
            raise RuntimeError('Successful current public native preflight and cleanup are required')
    root = target / ('preflight' if preflight_only else 'run')
    root.mkdir(mode=0o700, exist_ok=False)
    review = json.loads((payload / 'review.json').read_text())
    review.update(approved=True, reviewer='Explicit trusted CPU Cursor run entry', bundle_digest=checks.bundle_manifest(payload)['bundle_digest'])
    (payload / 'review.json').write_text(json.dumps(review))
    checks.require_review(payload)
    evidence = load_file_module(payload / 'host_evidence.py', '_cpu_cursor_evidence_' + expected['bundle_digest'][:16])
    phase = load_file_module(payload / 'phase_evidence.py', '_cpu_cursor_phase_' + expected['bundle_digest'][:16])
    runtime = {}
    original = None
    archive = None
    result = {'passed': False, 'cleanup_confirmed': False, 'cleanup_confirmation_pending': True, 'account_accessed': False}
    started = time.monotonic()
    account = Path(profile['normal_account_source'])
    try:
        fixture, archive, policy = _stage(root, payload, profile, plan, preflight=preflight_only)
        if cancel.is_set():
            raise InterruptedError('Cancelled before account delivery')
        if not preflight_only:
            now = time.time() if trusted_now is None else trusted_now
            if type(now) not in (int, float) or not math.isfinite(now):
                raise ValueError('Trusted time must be finite')
            original = account.read_bytes()
            result['account_accessed'] = True
            expiry = checks.minimum_account_expiry(original, contract, plan['limits'], trusted_now=max(time.time(), now))
            _save(fixture / 'expiry-ticket.json', expiry)
        timing = {}
        if not preflight_only and record['task']['timeout_seconds'] is None:
            timing = {'harness_control': harness_control, 'startup_guard': guest_startup_guard('cursor', plan['limits'])}
        if capture_limit_bytes is not None:timing['capture_limit_bytes']=capture_limit_bytes
        runtime = run_srt(policy, ['/usr/bin/python3', '-I', str(fixture / 'outer.py'), str(fixture / 'config.json')], root / 'srt',
            input_data=original, cancel_event=cancel, allowed_domains=[] if preflight_only else ALLOWED_DOMAINS,
            node_executable=profile['srt_node'], srt_entrypoint=profile['srt_entrypoint'], tini_executable=profile['tini'],
            controller_path=profile['controller_path'], parent_proxy_environment=parent_proxy_environment(), **timing)
        if runtime.get('status') in ('cancelled', 'timeout', 'startup_timeout'):
            return result
        if runtime.get('cleanup_confirmed') is True:
            archive.unlink(missing_ok=True)
        stdout = (root / 'srt/stdout.log').read_text(errors='replace').replace('\r\n', '\n')
        stderr = (root / 'srt/stderr.log').read_text(errors='replace')
        if plan.get('formal_turn') and not preflight_only:
            from ...formal_archive import cursor_lifecycle_files
            files = cursor_lifecycle_files(stdout, root / 'private-guest-evidence')
        else:
            files = evidence.decode_private(stdout, root / 'private-guest-evidence')
            if not plan.get('formal_turn'):files.update(phase.decode_artifacts(stdout))
        if preflight_only:
            inspection = _preflight_passed(files, runtime)
            result.update(inspection, cleanup_confirmed=runtime.get('cleanup_confirmed') is True,
                account_accessed=False, model_called=False, network='none')
        else:
            turn = phase.inspect_phase(files, plan)
            values = evidence.normal_values(json.loads(original))
            absent = not any(value.encode() in data for value in values for data in files.values())
            absent = absent and not any(value in text for value in values for text in (stdout, stderr))
            same = account.read_bytes() == original
            clean = runtime.get('cleanup_confirmed') is True and turn.get('ordering_and_cleanup_passed') is True
            result.update(turn=turn, cleanup_confirmed=clean, original_account_unchanged=same,
                known_account_values_absent=absent, public_export_released=False)
            if clean and same and absent and not archive.exists():
                exported = phase.export_phase(files, root / 'public', values, evidence.export_sanitized)
                artifacts = phase.publish_artifacts(root / 'public', str(root / 'artifacts'), exported)
                result.update(public_export_released=True, public_export_files=exported, artifacts=artifacts,
                    passed=runtime.get('status') == 'completed' and runtime.get('returncode') == 0 and turn.get('guest_candidate_passed') is True)
    except Exception as error:
        cancel.set()
        result.update(passed=False, failure_type=type(error).__name__)
    finally:
        if archive is not None and runtime.get('cleanup_confirmed') is True:
            try:
                archive.unlink(missing_ok=True)
            except OSError as error:
                result.update(passed=False, cleanup_confirmed=False, failure_type=type(error).__name__)
        result['runtime'] = runtime
        result['temporary_archive_removed'] = archive is not None and not archive.exists()
        if original is not None:
            try:
                result['original_account_unchanged'] = account.read_bytes() == original
            except OSError:
                result['original_account_unchanged'] = False
            del original
        if runtime.get('status') in ('cancelled', 'timeout', 'startup_timeout'):
            source_preserved = (not result['account_accessed']
                or result.get('original_account_unchanged') is True)
            result.update(status=runtime['status'], passed=False, public_export_released=False,
                cleanup_confirmed=runtime.get('cleanup_confirmed') is True
                    and result['temporary_archive_removed'] and source_preserved,
                cleanup_evidence_scope='Outer runtime stop, temporary archive removal and supplied account preservation')
        result['cleanup_confirmation_pending'] = result.get('cleanup_confirmed') is not True
        result['wall_seconds_including_cleanup'] = time.monotonic() - started
        result['task_acceptance'] = 'Caller-owned; successful original client completion and cleanup only'
        _save(root / 'receipt.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--spec', required=True)
    prepare.add_argument('--output', required=True)
    prepare.add_argument('--runtime-profile')
    run = commands.add_parser('run')
    run.add_argument('--bundle', required=True)
    run.add_argument('--runtime-profile', required=True)
    run.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if args.command == 'prepare':
        result = prepare_cpu_cursor(args.spec, args.output, runtime_profile=args.runtime_profile)
    else:
        cancel = threading.Event()
        prior = {sig: signal.signal(sig, lambda *_: cancel.set()) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            result = run_prepared(args.bundle, args.runtime_profile, cancel_event=cancel, preflight_only=args.preflight_only)
        finally:
            for sig, handler in prior.items():
                signal.signal(sig, handler)
    print(json.dumps(result, indent=2))
    return 0 if args.command == 'prepare' or result.get('passed') is True else 1


if __name__ == '__main__':
    raise SystemExit(main())
