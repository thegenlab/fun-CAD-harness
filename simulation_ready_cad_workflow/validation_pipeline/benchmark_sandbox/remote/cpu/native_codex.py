"""Reusable original Codex runner for an explicitly selected existing CPU allocation.

Preparation copies public inputs only. Actual execution is a separate Linux-only
call; it never creates allocations, changes host policy, installs a runtime or
loads executable code from historical experiment directories.
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import stat
import sys
import threading
import time
import uuid

from ._native.controller import invoke
from ._native.runtime_support import parent_proxy_environment
from ...codex_api_provider import (api_provider_domains, normalize_api_provider,
                                  validate_original_api_key_file)

PACKAGE = Path(__file__).resolve().parents[2]
SUPPORT = Path(__file__).resolve().with_name('_native')
TASK_FIELDS = {'schema_version', 'client', 'prompt_file', 'input_directory', 'reference_directory',
               'newremote_run_root', 'model', 'timeout_seconds'}
RUNTIME_FIELDS = {'schema_version', 'backend', 'allocation_id', 'node', 'uid', 'gid',
    'python_executable', 'codex_executable', 'expected_codex_version', 'srt_node', 'srt_entrypoint',
    'tini', 'controller_path', 'runtime_read_paths', 'ssl_cert_file', 'normal_account_source',
    'trusted_utc_epoch', 'model_api', 'expected_seccomp_sha256'}
WRAPPER_DIGEST = '9360f130079358efc93086308a221ceb47a0346710fe605f416335041943f36e'
LOCAL = 'local'   # allocation_id of a profile for an ordinary machine outside Slurm
# Oldest and newest original Codex CLI release this composition has been run with. Every turn still starts
# with the no-account preflight inside the sandbox, which checks the installed release against the profile.
CODEX_VERSIONS = ((0, 155, 1), (0, 172, 0))


def supported_codex_version(text):
    if not isinstance(text, str) or not re.fullmatch(r'\d+\.\d+\.\d+', text):
        return False
    return CODEX_VERSIONS[0] <= tuple(map(int, text.split('.'))) <= CODEX_VERSIONS[1]


DOMAINS = ['chatgpt.com', 'api.openai.com', 'auth.openai.com']
MAX_PUBLIC_BYTES = 64 * 1024 * 1024
MAX_MODEL_SECONDS = 604800 - 210


def _within(path, parent):
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _overlap(left, right):
    return _within(left, right) or _within(right, left)


def _absolute(value, label):
    if (not isinstance(value, str) or not value.startswith('/') or value == '/'
            or str(PurePosixPath(value)) != value or '..' in PurePosixPath(value).parts
            or '\\' in value or re.search(r'[\s\x00-\x1f\x7f]', value)):
        raise ValueError(label + ' must be an explicit normalized non-root Linux path')
    return value


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _save(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def _runtime(value):
    value = _json(value) if isinstance(value, (str, Path)) else dict(value)
    required = RUNTIME_FIELDS - {'trusted_utc_epoch', 'model_api', 'expected_seccomp_sha256'}
    if (set(value) - RUNTIME_FIELDS or required - set(value) or type(value.get('schema_version')) is not int
            or value['schema_version'] != 1 or value.get('backend') != 'cpu_native_codex'):
        raise ValueError('Use exactly the documented trusted cpu_native_codex runtime fields')
    for key in ('allocation_id', 'node'):
        if not isinstance(value[key], str) or not re.fullmatch(r'[A-Za-z0-9_-]+', value[key]):
            raise ValueError('Explicit CPU allocation and node identity required')
    for key in ('uid', 'gid'):
        if type(value[key]) is not int or value[key] < 1:
            raise ValueError('Explicit non-root CPU uid/gid required')
    if not supported_codex_version(value['expected_codex_version']):
        raise ValueError('This composition supports the original Codex CLI releases %s to %s; this profile names %r'
                         % ('.'.join(map(str, CODEX_VERSIONS[0])), '.'.join(map(str, CODEX_VERSIONS[1])),
                            value['expected_codex_version']))
    for key in ('python_executable', 'codex_executable', 'srt_node', 'srt_entrypoint', 'tini', 'ssl_cert_file', 'normal_account_source'):
        _absolute(value[key], key)
    for key in ('controller_path', 'runtime_read_paths'):
        if not isinstance(value[key], list) or not value[key]:
            raise ValueError('Explicit trusted runtime directory list required: ' + key)
        for path in value[key]:
            _absolute(path, key)
    if any(_within(PurePosixPath(value['normal_account_source']), PurePosixPath(path))
           for path in value['runtime_read_paths']):
        raise ValueError('Readonly runtime grants must exclude the original account source')
    if 'expected_seccomp_sha256' in value and not re.fullmatch(r'[0-9a-f]{64}', str(value['expected_seccomp_sha256'])):
        raise ValueError('The selected rebuilt seccomp wrapper requires its reviewed digest')
    if 'trusted_utc_epoch' in value and (type(value['trusted_utc_epoch']) not in (int, float)
            or not math.isfinite(value['trusted_utc_epoch']) or value['trusted_utc_epoch'] <= 0):
        raise ValueError('trusted_utc_epoch must be a finite trusted timestamp')
    if 'model_api' in value:
        value['model_api'] = normalize_api_provider(value['model_api'])
    return value


def _exclude_account(task, runtime):
    account = Path(runtime['normal_account_source']).expanduser().resolve()
    for key in ('source_spec', 'prompt_file'):
        if Path(task[key]).resolve() == account:
            raise ValueError('Public task files cannot be the selected normal account source')
    for key in ('input_directory', 'reference_directory'):
        if _within(account, Path(task[key]).resolve()):
            raise ValueError('Public task folder encompasses the selected normal account source')
    remote = PurePosixPath(task['newremote_run_root'])
    protected = [runtime[k] for k in ('normal_account_source', 'python_executable', 'codex_executable',
                 'srt_node', 'srt_entrypoint', 'tini', 'ssl_cert_file')] + runtime['runtime_read_paths'] + runtime['controller_path']
    if any(_overlap(remote, PurePosixPath(path)) for path in protected):
        raise ValueError('Fresh remote root overlaps a trusted runtime/account path')


def _task(path, runtime=None, formal=False):
    source = Path(path).expanduser().resolve(strict=True)
    if runtime is not None and source == Path(runtime['normal_account_source']).resolve():
        raise ValueError('The account file cannot be opened as a task specification')
    value = _json(source)
    if (not isinstance(value, dict) or set(value) != TASK_FIELDS or type(value.get('schema_version')) is not int
            or value['schema_version'] != 1 or value.get('client') != 'codex'):
        raise ValueError('Use exactly the documented version1 original Codex remote task fields')
    if value['timeout_seconds'] is not None and (type(value['timeout_seconds']) is not int or not 1 <= value['timeout_seconds'] <= MAX_MODEL_SECONDS):
        raise ValueError('timeout_seconds must be null for Harness control or leave 210 seconds within the smoke bound')
    model = value['model']
    if (not isinstance(model, str) or not model or model.startswith('-') or len(model) > 256
            or re.search(r'[\s\x00-\x1f\x7f]', model)):
        raise ValueError('An explicit original-client model identifier is required')
    _absolute(value['newremote_run_root'], 'newremote_run_root')
    remote = PurePosixPath(value['newremote_run_root'])
    if any(_overlap(remote, PurePosixPath(path)) for path in ('/proc', '/dev', '/sys', '/bin', '/usr', '/lib', '/lib64', '/etc')):
        raise ValueError('Remote run root overlaps an operating-system region')
    for key in ('prompt_file', 'input_directory', 'reference_directory'):
        raw = value[key]
        if not isinstance(raw, str) or not raw or '\0' in raw:
            raise ValueError('Explicit public source required: ' + key)
        path = Path(raw).expanduser()
        path = path if path.is_absolute() else source.parent / path
        if path.is_symlink():
            raise ValueError('Public source roots must be ordinary files or directories')
        path = path.resolve(strict=True)
        if not (path.is_file() if key == 'prompt_file' else path.is_dir()):
            raise ValueError('Wrong public source type: ' + key)
        if key != 'prompt_file' and path == Path(path.anchor):
            raise ValueError('Public source directories cannot be a filesystem root')
        value[key] = str(path)
    value['source_spec'] = str(source)
    if runtime is not None:
        _exclude_account(value, runtime)
    prompt_size = Path(value['prompt_file']).stat().st_size
    # A Harness turn's prompt carries the previous evaluation's feedback and is bounded like every other
    # formal client's (formal_limits.PROMPT_BYTES, which the in-sandbox launcher also applies).
    from ...formal_limits import PROMPT_BYTES
    limit = PROMPT_BYTES if formal else 65536
    if not 1 <= prompt_size <= limit:
        raise ValueError('Public prompt must contain 1 through %d bytes' % limit)
    return value


def _stream_digest(path, destination=None):
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as source:
        while block := source.read(1024 * 1024):
            if destination is not None:
                destination.write(block)
            digest.update(block)
            size += len(block)
    return size, digest.hexdigest()


def _copy_public(source, target, inventory, prefix, *, formal=False):
    if formal and prefix == 'reference':
        # Native Codex uses disk, not the guest tmpfs. Allow one full author
        # workspace plus the public SDK, review plan and response schema.
        from ...formal_limits import PUBLIC_INPUT_BYTES
        from ...offline_volumes import CPU_WORK_BYTES
        from ..hpc.prepare import checked_source_files
        checked_source_files(source, formal=True, file_limit=CPU_WORK_BYTES,
                             tree_limit=CPU_WORK_BYTES + PUBLIC_INPUT_BYTES)
    elif formal:
        from ..hpc.prepare import source_files
        source_files(source, formal=True)
    target.mkdir(parents=True, exist_ok=False)
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise ValueError('Public task trees must not contain links')
        if path.is_dir():
            (target / path.relative_to(source)).mkdir(exist_ok=True)
            continue
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError('Public task trees must contain regular files only')
        if not formal and path.stat().st_size + sum(row['bytes'] for row in inventory) > MAX_PUBLIC_BYTES:
            raise ValueError('Prepared public task exceeds the 64 MiB bound')
        relative = path.relative_to(source)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as stream:
            size, digest = _stream_digest(path, stream)
        inventory.append({'path': prefix + '/' + relative.as_posix(), 'bytes': size, 'sha256': digest})


def prepare_cpu_codex(spec_path, output_directory, *, planned_runtime=None, formal=False):
    """Create a fresh public input bundle; never open an account or start a process."""
    runtime = _runtime(planned_runtime) if planned_runtime is not None else None
    task = _task(spec_path, runtime, formal)
    output = Path(output_directory).expanduser().resolve()
    if output.exists() or not output.parent.is_dir():
        raise ValueError('Prepared bundle must be new with an existing parent')
    if any(_overlap(output, Path(task[key])) for key in ('input_directory', 'reference_directory', 'prompt_file', 'source_spec')):
        raise ValueError('Prepared output cannot overlap any public task source')
    output.mkdir(mode=0o700)
    inventory = []
    _copy_public(Path(task['input_directory']), output / 'input', inventory, 'input', formal=formal)
    _copy_public(Path(task['reference_directory']), output / 'reference', inventory, 'reference', formal=formal)
    prompt = Path(task['prompt_file']).read_bytes()
    (output / 'PROMPT.txt').write_bytes(prompt)
    inventory.append({'path': 'PROMPT.txt', 'bytes': len(prompt), 'sha256': hashlib.sha256(prompt).hexdigest()})
    _save(output / 'task.json', task)
    manifest = {'schema_version': 1, 'client': 'codex', 'task': task, 'files': inventory,
                'prepared_with_account_path_exclusion': runtime is not None,
                'account_read': False, 'model_started': False, 'runtime_started': False,
                'newremote_run_root': task['newremote_run_root']}
    _save(output / 'bundle.json', manifest)
    return {'bundle': str(output), 'client': 'codex', 'prepared': True, 'account_read': False,
            'model_started': False, 'newremote_run_root': task['newremote_run_root']}


def _require_allocation(runtime):
    if sys.version_info < (3, 9) or sys.platform != 'linux':
        raise RuntimeError('The original CPU runner requires Linux Python 3.9 or newer')
    local = runtime['allocation_id'] == LOCAL
    # A local profile is for an ordinary machine and is valid only outside any Slurm job.
    allocated = 'SLURM_JOB_ID' not in os.environ if local else os.environ.get('SLURM_JOB_ID') == runtime['allocation_id']
    if (not allocated or platform.node().split('.')[0] != runtime['node']
            or os.getuid() != runtime['uid'] or os.getgid() != runtime['gid']):
        raise RuntimeError('The explicit existing allocation (or local host), node and uid/gid must match')
    parent_proxy_environment(local)


def _clock(runtime):
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if str(uuid.UUID(boot)) != boot or time.get_clock_info('monotonic').implementation != 'clock_gettime(CLOCK_MONOTONIC)':
        raise RuntimeError('CPU source monotonic clock is unavailable')
    return {'kind': 'linux-clock-monotonic', 'environment': 'local' if runtime['allocation_id'] == LOCAL else 'ce-cpu',
            'allocation': runtime['allocation_id'],
            'node': runtime['node'], 'boot_id': boot, 'time_namespace': 'initial'}


def _canonical_boundaries(remote_root, runtime, resolver=None):
    """Check actual ordinary path aliases, including the selected account path."""
    resolve = resolver or (lambda value: str(Path(value).resolve()))
    root = PurePosixPath(resolve(remote_root))
    account = PurePosixPath(resolve(runtime['normal_account_source']))
    reads = list(dict.fromkeys(resolve(path) for path in runtime['runtime_read_paths']))
    if any(_within(account, PurePosixPath(path)) for path in reads):
        raise ValueError('Canonical readonly runtime folder encompasses the normal account source')
    protected = [resolve(runtime[name]) for name in ('normal_account_source', 'python_executable',
        'codex_executable', 'srt_node', 'srt_entrypoint', 'tini', 'ssl_cert_file')]
    protected += reads + [resolve(path) for path in runtime['controller_path']]
    if any(_overlap(root, PurePosixPath(path)) for path in protected):
        raise ValueError('Canonical run root overlaps a protected runtime/account path')
    if any(_overlap(root, PurePosixPath(path)) for path in ('/proc', '/dev', '/sys', '/bin', '/usr', '/lib', '/lib64', '/etc')):
        raise ValueError('Canonical run root overlaps an operating-system region')
    return str(root), reads


def _build_config(task, runtime, root, paths, clock):
    root = PurePosixPath(str(root))
    controller = root / 'controller'
    public = controller / 'public'
    seconds = task['timeout_seconds']
    return {'pair_root': str(root), 'public_code': str(controller / 'code'), 'trusted_public': str(public),
        'controller_root': str(controller / 'evidence'), 'srt_output': str(controller / 'srt'),
        'input': str(root / 'input'), 'reference': str(root / 'reference'), 'work': str(root / 'work'),
        'prompt_file': str(controller / 'PROMPT.txt'), 'config_path': str(public / 'config.json'),
        'preflight_launcher': str(public / 'preflight.py'), 'inner_launcher': str(public / 'inner.py'),
        'expected_seccomp_sha256': runtime.get('expected_seccomp_sha256', WRAPPER_DIGEST),
        'runtime_read_paths': list(paths) + [str(public)], 'ssl_cert_file': runtime['ssl_cert_file'],
        'srt_entrypoint': runtime['srt_entrypoint'], 'srt_node': runtime['srt_node'], 'tini': runtime['tini'],
        'controller_path': runtime['controller_path'], 'source_clock_domain': clock,
        'model': task['model'], 'reasoning_effort': 'low', 'authoring_timeout_seconds': seconds,
        'model_api': runtime.get('model_api'), 'allowed_domains': api_provider_domains(runtime.get('model_api')),
        'outer_timeout_seconds': None if seconds is None else seconds + 210,
        'controller_timeout_seconds': None if seconds is None else seconds + 300,
        'startup_timeout_seconds': 120, 'timer_owner': 'harness' if seconds is None else 'sandbox_smoke',
        'validation_only': False, 'local_host': runtime['allocation_id'] == LOCAL, 'runtime': {name: runtime[name] for name in ('python_executable', 'codex_executable', 'expected_codex_version')},
        'task_policy': {'schema_version': 1, 'cwd': str(root / 'work'), 'timeout_seconds': seconds,
            'mounts': [{'source': str(root / name), 'target': str(root / name), 'access': access}
                       for name, access in (('input', 'read'), ('reference', 'read'), ('work', 'write'))]}}


def _stage(bundle, runtime, *, harness_control=None, cancel_event=None, formal_turn=None):
    manifest = _json(bundle / 'bundle.json')
    task = manifest['task']
    if (task != _json(bundle / 'task.json') or set(task) != TASK_FIELDS | {'source_spec'}
            or task.get('client') != 'codex'
            or task.get('timeout_seconds') is not None and (type(task['timeout_seconds']) is not int
                or not 1 <= task['timeout_seconds'] <= MAX_MODEL_SECONDS)):
        raise ValueError('Prepared task configuration is inconsistent')
    if task['timeout_seconds'] is None:
        from ...execution import validate_harness_control
        validate_harness_control(harness_control, cancel_event)
    _absolute(task['newremote_run_root'], 'newremote_run_root')
    model = task['model']
    if not isinstance(model, str) or not model or model.startswith('-') or re.search(r'[\s\x00-\x1f\x7f]', model):
        raise ValueError('Prepared model identifier is invalid')
    _exclude_account(task, runtime)
    seen = set()
    for row in manifest['files']:
        relative = PurePosixPath(row['path'])
        if (relative.is_absolute() or '..' in relative.parts or str(relative) != row['path']
                or not relative.parts or relative.parts[0] not in ('input', 'reference', 'PROMPT.txt')
                or row['path'] in seen):
            raise ValueError('Prepared public file inventory is invalid')
        seen.add(row['path'])
        path = bundle / row['path']
        if (path.is_symlink() or not path.is_file() or path.stat().st_size != row['bytes']
                or _stream_digest(path) != (row['bytes'], row['sha256'])):
            raise ValueError('Prepared public task bytes changed')
    if 'PROMPT.txt' not in seen:
        raise ValueError('Prepared public prompt is absent')
    canonical_root, paths = _canonical_boundaries(task['newremote_run_root'], runtime)
    root = Path(canonical_root)
    if root.exists() or not root.parent.is_dir() or _overlap(root, bundle) or _overlap(root, PACKAGE):
        raise ValueError('Actual remote run root must be fresh and separate from its bundle/package')
    for name in ('python_executable', 'codex_executable', 'srt_node', 'srt_entrypoint', 'tini', 'ssl_cert_file'):
        if not Path(runtime[name]).is_file():
            raise RuntimeError('Selected public runtime file is unavailable: ' + name)
    wrapper = Path(runtime['srt_entrypoint']).parent.parent / 'vendor/seccomp/x64/apply-seccomp'
    if hashlib.sha256(wrapper.read_bytes()).hexdigest() != runtime.get('expected_seccomp_sha256', WRAPPER_DIGEST):
        raise RuntimeError('Only the reviewed private SRT wrapper is supported')
    paths = list(dict.fromkeys(str(Path(path).resolve(strict=True)) for path in paths))
    if any(not Path(path).is_dir() for path in paths):
        raise RuntimeError('Declared readonly runtime folders must exist')
    if not any(_within(Path(runtime['ssl_cert_file']).resolve(), Path(path)) for path in paths):
        raise ValueError('The public CA file must be in a declared readonly runtime folder')
    root.mkdir(mode=0o700)
    _save(root / 'launch-started.json', {'utc': datetime.now(timezone.utc).isoformat(),
        'pid': os.getpid(), 'allocation': runtime['allocation_id'], 'account_read': False})
    shutil.copytree(bundle / 'input', root / 'input')
    shutil.copytree(bundle / 'reference', root / 'reference')
    (root / 'work').mkdir(mode=0o700)
    controller = root / 'controller'
    public = controller / 'public'
    shutil.copytree(SUPPORT, public, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    # A sealed installed release is readonly. Only this fresh staged directory
    # must permit its controller-owned config before the existing final seal.
    public.chmod(0o700)
    code = controller / 'code'
    package = code / 'simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox'
    package.mkdir(parents=True)
    for path in PACKAGE.glob('*.py'):
        shutil.copyfile(path, package / path.name)
    prompt = controller / 'PROMPT.txt'
    shutil.copyfile(bundle / 'PROMPT.txt', prompt)
    evidence = controller / 'evidence'
    evidence.mkdir(mode=0o700)
    config = _build_config(task, runtime, root, paths, _clock(runtime))
    if formal_turn is not None:
        formal = dict(formal_turn)
        source = Path(formal.pop('work_source')).resolve(strict=True)
        if any(path.is_symlink() for path in source.rglob('*')):
            raise ValueError('Formal work seed must contain ordinary files')
        shutil.copytree(source, root / 'work', dirs_exist_ok=True)
        seed = formal.pop('session_state_source', None)
        if seed:
            from ...formal_state import load_seed
            load_seed(seed, 'codex', formal['session_id'])
            shutil.copytree(seed, controller / 'session-seed')
        config['reasoning_effort'] = formal.pop('reasoning_effort', 'medium' if formal.get('readonly') else 'high')
        config['formal_turn'] = formal
        from ...formal_review import rebind_review_inputs
        rebind_review_inputs(root / 'reference', controller)
        from ...formal_relocation import relocate_draft_inputs
        relocate_draft_inputs(root / 'work', originals=controller / 'draft-source-originals',
            report_path=controller / 'draft-source-relocation.json', rebind=True)
        if formal.get('readonly'):
            response_work = root / 'response-work'
            response_work.mkdir(mode=0o700)
            config['work'] = str(response_work)
            config['task_policy']['cwd'] = str(response_work)
            config['task_policy']['mounts'][-1]['access'] = 'read'
            config['task_policy']['mounts'].append({'source': str(response_work), 'target': str(response_work), 'access': 'write'})
    _save(public / 'config.json', config)
    for source in (root / 'input', root / 'reference', public, code):
        for path in [source, *source.rglob('*')]:
            path.chmod(0o555 if path.is_dir() else 0o444)
    return config


def _expiry(raw, runtime, seconds):
    document = json.loads(raw)
    token = document.get('tokens', {}).get('access_token') if isinstance(document, dict) else None
    if not isinstance(token, str) or len(token.split('.')) != 3:
        raise ValueError('The selected original ChatGPT login file schema is unsupported')
    segment = token.split('.')[1]
    claims = json.loads(base64.urlsafe_b64decode(segment + '=' * (-len(segment) % 4)))
    expiry = claims.get('exp')
    now = max(time.time(), runtime.get('trusted_utc_epoch', 0))
    required = 600 if seconds is None else seconds + 600
    if type(expiry) not in (int, float) or not math.isfinite(expiry) or expiry - now < required:
        raise ValueError('Normal login does not cover the required bootstrap or smoke validity period')
    return document


def _values(value):
    if isinstance(value, dict):
        return [part for child in value.values() for part in _values(child)]
    if isinstance(value, list):
        return [part for child in value for part in _values(child)]
    return [value.encode('utf-8')] if isinstance(value, str) and len(value) >= 16 else []


ACCOUNT_IDENTIFIERS = ('account_id', 'login_owner_id')   # who is logged in; not a means to log in


def _account_identifiers(raw):
    """Values of a ChatGPT login file that only name the account. Codex releases since 0.16x write the account
    id into the session's own rollout, so the private session state a later turn resumes from may hold them.
    They are still withheld from every exported work file and from the published evidence."""
    try:
        tokens = json.loads(raw).get('tokens')
    except (ValueError, AttributeError):
        return []
    return [tokens[key].encode('utf-8') for key in ACCOUNT_IDENTIFIERS
            if isinstance(tokens, dict) and isinstance(tokens.get(key), str)]


def _validate_authentication(raw, runtime, seconds):
    """Validate the original file in its selected mode without transforming bytes."""
    if runtime.get('model_api') is not None:
        metadata = validate_original_api_key_file(raw)
        document = json.loads(raw)
        # API keys can be short in a synthetic acceptance fixture; never drop a
        # validated key from the publication scan because of its length.
        return metadata, [document['OPENAI_API_KEY'].encode('utf-8')]
    document = _expiry(raw, runtime, seconds)
    return {'auth_mode': 'chatgpt_original_file', 'api_route_selected': False,
            'validity_scope': 'bootstrap_only' if seconds is None else 'bounded_smoke',
            'indefinite_authentication_claimed': False}, _values(document)


def _publish(config, secrets, session_identifiers=()):
    root = Path(config['pair_root'])
    work = Path(config['work'])
    selected = []
    total = 0
    formal = bool(config.get('formal_turn'))
    from ...offline_volumes import CPU_WORK_BYTES
    file_bytes = CPU_WORK_BYTES if formal else 64 * 1024 * 1024
    total_bytes = CPU_WORK_BYTES if formal else 256 * 1024 * 1024
    if formal:
        from ...formal_state import exclude_work_path, work_export_issues
        config['formal_export_issues'] = work_export_issues(work)
    for folder, dirs, names in os.walk(work, followlinks=False):
        dirs[:] = [name for name in dirs if (formal or not name.startswith('.'))
                  and (not formal or not exclude_work_path((Path(folder) / name).relative_to(work)))
                  and not (Path(folder) / name).is_symlink()]
        for name in names:
            source = Path(folder) / name
            if ((not formal and name.startswith('.'))
                    or formal and exclude_work_path(source.relative_to(work))
                    or name in ('auth.json', 'credentials.json')):
                continue
            info = source.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            total += info.st_size
            if info.st_size > file_bytes or total > total_bytes:
                raise RuntimeError('Ordinary output exceeds the declared export bound')
            if formal:
                selected.append((source.relative_to(work).as_posix(), source))
                continue
            data = source.read_bytes()
            if any(value in data for value in secrets):
                raise RuntimeError('Known account value withheld ordinary export')
            selected.append((source.relative_to(work).as_posix(), data))
    home = Path(config['srt_output']) / 'private-home'
    evidence = {}
    for name in ('events.jsonl', 'client.stderr.log', 'client-result.json', 'response.json'):
        path = home / name
        if path.is_file():
            if path.stat().st_size > 16 * 1024 * 1024:
                raise RuntimeError('Private event capture exceeds the public export bound')
            data = path.read_bytes()
            if any(value in data for value in secrets):
                raise RuntimeError('Known account value withheld evidence publication')
            evidence[name] = data
    state = {}
    if config.get('formal_turn'):
        from ...formal_state import capture_session, original_events
        if original_events(home / 'events.jsonl'):
            state = capture_session('codex', config['formal_turn'], home, config['work'], home / 'events.jsonl')
            credentials = [value for value in secrets if value not in session_identifiers]
            if any(value in data for value in credentials for data in state.values()):
                raise RuntimeError('Known account value withheld private session handoff')
    destination = root / 'public'
    if formal:
        from ...offline_volumes import export, restore
        volumes = root / 'offline-volumes'
        index = export(volumes, selected, secrets)
    destination.mkdir(mode=0o700)
    inventory = []
    if formal:
        restore(volumes, destination / 'work', index)
        inventory.extend({'path': 'work/' + name, 'bytes': source.stat().st_size} for name, source in selected)
        selected = []
    for prefix, files in (('work', selected), ('evidence', evidence.items())):
        for name, data in files:
            path = destination / prefix / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(data)
            inventory.append({'path': prefix + '/' + name, 'bytes': len(data)})
    for name, data in state.items():
        path = root / 'session-state' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(data)
        path.chmod(0o600)
    if formal and not config['formal_export_issues']:
        # Verified work is durable in public/work. Keep failed handoffs for diagnosis.
        # Cleanup errors must not invalidate a completed turn.
        try:
            for i in range(len(index)):
                (volumes / f'{i}.tgz').unlink()
            (volumes / 'index.json').unlink()
            volumes.rmdir()
        except OSError:
            config['volume_cleanup_pending'] = True
    return inventory


def run_prepared(bundle, runtime_profile, cancel_event=None, *, preflight_only=False, harness_control=None,
                 formal_turn=None, report=None):
    """Run only within the named existing CPU allocation; preflight never opens auth."""
    started = time.monotonic()
    runtime = _runtime(runtime_profile)
    _require_allocation(runtime)
    cancel = cancel_event if cancel_event is not None else threading.Event()
    if cancel.is_set():
        return {'passed': False, 'status': 'cancelled_before_staging', 'account_read': False,
                'model_started': False, 'cleanup_confirmed': True}
    config = _stage(Path(bundle).resolve(strict=True), runtime,
                    harness_control=harness_control, cancel_event=cancel_event, formal_turn=formal_turn)
    root = Path(config['pair_root'])
    result = {'client': 'codex', 'backend': 'cpu_native_codex', 'preflight_only': bool(preflight_only),
              'account_read': False, 'model_started': False, 'passed': False,
              'timer_owner': config.get('timer_owner', 'sandbox_smoke'),
              'task_acceptance': 'caller_owned', 'process_memory_credential_boundary': 'unverified'}
    original = None
    account = Path(runtime['normal_account_source'])
    try:
        preflight = invoke(config, 'preflight', cancel_event=cancel)
        check = next((row.get('receipt', {}) for row in preflight['rows'] if row.get('type') == 'preflight'), {})
        result.update(preflight=check, cleanup_confirmed=preflight['cleanup_confirmed'],
                      cleanup_confirmation_pending=preflight['cleanup_confirmation_pending'])
        if check.get('passed') is not True or not preflight['cleanup_confirmed'] or cancel.is_set():
            result['status'] = 'cancelled' if cancel.is_set() else 'preflight_failed'
        elif preflight_only:
            result.update(passed=True, status='preflight_completed')
        else:
            original = account.read_bytes()
            result['account_read'] = True
            if not 0 < len(original) <= 256 * 1024:
                raise ValueError('Unexpected normal one-file login size')
            authentication, secrets = _validate_authentication(original, runtime, config['controller_timeout_seconds'])
            result['authentication'] = authentication
            result.update(cleanup_confirmed=False, cleanup_confirmation_pending=True)
            invocation = invoke(config, 'run', original, cancel_event=cancel, report=report)
            terminal = next((row.get('receipt', {}) for row in reversed(invocation['rows']) if row.get('type') == 'terminal'), {})
            same = account.read_bytes() == original
            clean = invocation['cleanup_confirmed'] and terminal.get('cleanup_confirmed') is True
            result.update(status='completed' if terminal.get('passed') is True else 'client_failed',
                runtime=terminal.get('runtime', {}), client_result=terminal.get('client_result', {}),
                turn_completed=terminal.get('turn_completed') is True, model_started=terminal.get('shared_input_released') is True,
                cleanup_confirmed=clean, cleanup_confirmation_pending=not clean,
                temporary_account_removed=terminal.get('temporary_account_removed') is True,
                original_account_unchanged=same, owned_worker_pid=invocation.get('owned_worker_pid'),
                owned_worker_stopped=invocation['owned_worker_stopped'], io_threads_stopped=invocation['io_threads_stopped'])
            if clean and same and result['temporary_account_removed']:
                result['public_export_files'] = _publish(config, secrets, _account_identifiers(original))
                if config.get('volume_cleanup_pending'):
                    result['volume_cleanup_pending'] = True
                result['public_export_released'] = True
                result['work_export_complete'] = not config.get('formal_export_issues', [])
                result['export_skipped'] = config.get('formal_export_issues', [])
            else:
                result['public_export_released'] = False
            result['passed'] = (terminal.get('passed') is True and invocation['returncode'] == 0
                and not invocation.get('observation_error') and result['public_export_released'])
            if formal_turn is not None and not result.get('work_export_complete'):
                result['passed'] = False
    except Exception as error:
        cancel.set()
        result.update(status='failed', error_type=type(error).__name__, passed=False)
    finally:
        if original is not None:
            try:
                result['original_account_unchanged'] = account.read_bytes() == original
            except OSError:
                result['original_account_unchanged'] = False
            if not result['original_account_unchanged']:
                result['passed'] = False
            del original
        result['wall_seconds_including_preparation_and_cleanup'] = time.monotonic() - started
        _save(root / 'receipt.json', result)
    return result
