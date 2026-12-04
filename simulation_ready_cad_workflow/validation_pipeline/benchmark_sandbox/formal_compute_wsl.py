"""Windows transport for offline compute bounded by its real Linux ancestor."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import threading
import time
import uuid

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_relocation import map_paths, rebind_source_stats

CODE_ROOT = Path(__file__).resolve().parents[3]
_FIELDS = {'schema_version', 'backend', 'controller_python', 'interpreter_map', 'runtime',
           'runtime_read_paths', 'distribution', 'staging_root', 'run_user'}
_ENVIRONMENT = {'LANG', 'LC_ALL', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'PYTHONHASHSEED', 'SIMREADY_CONSTRUCTION_GUARDED_REQUEST'}


def _inside(path, root):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _linux_path(value):
    if (not isinstance(value, str) or not value.startswith('/') or value == '/'
            or str(PurePosixPath(value)) != value or '..' in PurePosixPath(value).parts or '\\' in value):
        raise ValueError('A normalized absolute Linux runtime path is required')
    return value


def validate_profile(profile):
    if (not isinstance(profile, dict) or set(profile) != _FIELDS or type(profile.get('schema_version')) is not int
            or profile['schema_version'] != 1 or profile.get('backend') != 'wsl_srt'
            or profile.get('distribution') != 'CADHarness-Isolation' or profile.get('run_user') != 'harness'):
        raise ValueError('Use the explicit version1 CADHarness-Isolation wsl_srt compute profile')
    root = PurePosixPath(_linux_path(profile['staging_root']))
    base = PurePosixPath('/cadharness-benchmark-sandbox')
    if root == base or not _inside(root, base):
        raise ValueError('WSL compute staging must be a child of the existing isolated runtime root')
    if not isinstance(profile['interpreter_map'], dict) or not profile['interpreter_map']:
        raise ValueError('Explicit host-to-Linux compute interpreters are required')
    if not isinstance(profile['runtime_read_paths'], list) or not profile['runtime_read_paths']:
        raise ValueError('An explicit readonly public runtime closure is required')
    for key in profile['interpreter_map']:
        if not isinstance(key, str) or not (Path(key).is_absolute() or PureWindowsPath(key).is_absolute()):
            raise ValueError('Host interpreter aliases must be absolute')
    for value in [profile['controller_python'], *profile['interpreter_map'].values(), *profile['runtime_read_paths']]:
        path = PurePosixPath(_linux_path(value))
        if (_inside(root, path) or _inside(path, root) or str(path) in {'/home', '/root'}):
            raise ValueError('Public runtime paths cannot expose staging trees or whole homes')
    runtime = profile['runtime']
    allowed = {'node_executable', 'srt_entrypoint', 'tini_executable', 'controller_path'}
    if not isinstance(runtime, dict) or set(runtime) - allowed or (allowed - {'controller_path'}) - set(runtime):
        raise ValueError('Offline WSL compute cannot configure accounts or network transport')
    for key in ('node_executable', 'srt_entrypoint', 'tini_executable'):
        _linux_path(runtime[key])
    if 'controller_path' in runtime:
        if not isinstance(runtime['controller_path'], list) or not runtime['controller_path']:
            raise ValueError('controller_path must be an explicit directory list')
        for value in runtime['controller_path']:
            _linux_path(value)
    return profile


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def _copy_tree(source, target, rows, linux):
    source = Path(source)
    target.mkdir(parents=True, exist_ok=False)
    for path in sorted(source.rglob('*')):
        relative = path.relative_to(source)
        if path.is_symlink():
            raise ValueError('WSL compute stages only ordinary declared files')
        destination = target / relative
        if path.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            rows.append({'host': str(path), 'staged': str(destination), 'linux': linux + '/' + relative.as_posix(),
                         'original_sha256': _sha(destination), 'json': path.suffix.lower() == '.json'})
        else:
            raise ValueError('WSL compute cannot stage special files')


def prepare_call(command, *, profile, workspace, project, inputs, outputs, timeout_seconds,
                 max_rss_bytes, max_output_bytes, env, input_bytes, cwd, experimental_no_timeout):
    from .formal_compute import validate_data_grants
    from .formal_worker import stage_public_sdk
    from .agents.runtime import DGRAM_SHA256
    profile = validate_profile(profile)
    if type(max_output_bytes) is not int or max_output_bytes <= 0 or 2 * max_output_bytes > 256 * 1024 * 1024:
        raise ValueError('The declared per-stream output limit exceeds the trusted capture capacity')
    workspace, project = Path(workspace).resolve(), Path(project).resolve()
    selected_inputs, output_roots = validate_data_grants(workspace, project, inputs, outputs)
    interpreter = str(Path(command[0]).resolve(strict=True))
    interpreters = {str(Path(key).resolve()): value for key, value in profile['interpreter_map'].items()}
    if interpreter not in interpreters:
        raise ValueError('The requested interpreter is not declared in the WSL compute profile')
    identity = uuid.uuid4().hex
    scratch = workspace / '.runtime_runs/sandbox_compute' / identity
    scratch.mkdir(parents=True, exist_ok=False)
    root = profile['staging_root'] + '/' + identity
    stage = scratch / 'stage'
    stage.mkdir()
    sdk = stage / 'sdk'
    selected_template = stage_public_sdk(CODE_ROOT, sdk, project)
    mappings = [(str(CODE_ROOT / 'simulation_ready_cad_workflow'), root + '/sdk/simulation_ready_cad_workflow'),
        (str(CODE_ROOT / 'benchmark_templates'), root + '/sdk/benchmark_templates'),
        (str(workspace / 'simulation_ready_cad_workflow'), root + '/sdk/simulation_ready_cad_workflow'),
        (str(workspace / 'benchmark_templates'), root + '/sdk/benchmark_templates')]
    if selected_template is not None:
        from ..slim_harness.modes import settings
        template = Path(settings(project)['template_file']).resolve(strict=True)
        mappings.append((str(template), root + '/sdk/' + selected_template.relative_to(sdk).as_posix()))
    mounts = [{'source': str(sdk), 'target': root + '/sdk', 'access': 'read'}]
    files = []
    output_maps = []
    for index, source in enumerate(output_roots):
        target = stage / 'outputs' / str(index)
        linux = root + '/outputs/' + str(index)
        _copy_tree(source, target, files, linux)
        mounts.append({'source': str(target), 'target': linux, 'access': 'write'})
        mappings.append((str(source), linux))
        output_maps.append({'host': str(source), 'linux': linux, 'index': str(index)})
    for index, source in enumerate(selected_inputs):
        source = Path(source)
        if source.is_dir() and any(_inside(source, Path(out)) for out in output_roots):
            continue
        if source.is_dir() and any(_inside(Path(out), source) for out in output_roots):
            raise ValueError('A readonly compute input cannot enclose a writable output')
        target = stage / 'inputs' / str(index)
        linux = root + '/inputs/' + str(index)
        if source.is_dir():
            _copy_tree(source, target, files, linux)
            mappings.append((str(source), linux))
        else:
            target.mkdir(parents=True)
            copied = target / source.name
            shutil.copyfile(source, copied)
            linux_file = linux + '/' + source.name
            files.append({'host': str(source), 'staged': str(copied), 'linux': linux_file,
                          'original_sha256': _sha(copied), 'json': source.suffix.lower() == '.json'})
            mappings.append((str(source), linux_file))
        mounts.append({'source': str(target), 'target': linux, 'access': 'read'})
    for index, row in enumerate(files):
        if row['json']:
            path = Path(row['staged'])
            try:
                original = json.loads(path.read_text(encoding='utf-8-sig'))
            except (ValueError, UnicodeError):
                continue
            original_path = scratch / 'original-json' / (str(index) + '.json')
            original_path.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, original_path)
            mapped = map_paths(original, mappings)
            if mapped != original:
                _save(path, mapped)
            row['original_copy'] = str(original_path)
        row['staged_sha256'] = _sha(row['staged'])
    selected_cwd = Path(cwd).resolve() if cwd is not None else workspace
    linux_cwd = root + '/sdk' if selected_cwd in {workspace, CODE_ROOT} else map_paths(str(selected_cwd), mappings)
    if not any(_inside(PurePosixPath(linux_cwd), PurePosixPath(mount['target'])) for mount in mounts):
        raise ValueError('Compute cwd is outside the declared staged view')
    environment = {key: value for key, value in dict(env or {}).items() if key in _ENVIRONMENT}
    environment = map_paths(environment, mappings)
    environment.update(PYTHONPATH=root + '/sdk', PYTHONDONTWRITEBYTECODE='1')
    command = [interpreters[interpreter], *map_paths([str(part) for part in command[1:]], mappings)]
    controller = root + '/__controller'
    job = {'schema_version': 1, 'profile': profile, 'root': root, 'controller': controller, 'identity': identity,
        'command': command, 'outputs': output_maps, 'files': files, 'mappings': mappings,
        'capture_limit_bytes': 2 * max_output_bytes,
        'policy': {'schema_version': 1, 'cwd': linux_cwd, 'env': environment, 'timeout_seconds': None,
            'mounts': [{'source': item['target'], 'target': item['target'], 'access': item['access']} for item in mounts]},
        'limits': {'timeout_seconds': timeout_seconds, 'max_rss_bytes': max_rss_bytes,
                   'max_output_bytes': max_output_bytes, 'experimental_no_timeout': experimental_no_timeout}}
    _save(scratch / 'job.json', job)
    (scratch / 'stdin.bin').write_bytes(input_bytes)
    staging = {'run_root': str(scratch), 'runtime_profile': {'distribution': profile['distribution'],
        'python_executable': '/usr/bin/python3', 'staging_root': root}, 'prompt_file': str(scratch / 'job.json'),
        'staging_mounts': mounts, 'config': {'pair_root': root, 'work': linux_cwd,
            'task_policy': job['policy'], 'srt_entrypoint': profile['runtime']['srt_entrypoint'],
            'runtime': {'run_user': profile['run_user'], 'srt_wrapper_sha256': DGRAM_SHA256}}}
    plan = {'scratch': scratch, 'job': job, 'staging': staging, 'profile': profile}
    parent_stop = os.environ.get('CADHARNESS_SANDBOX_STOP_FILE')
    if parent_stop:
        parent_stop = Path(parent_stop).resolve()
        if parent_stop.parent != project or not parent_stop.name.startswith('sandbox-stop-'):
            raise ValueError('The parent stop marker must belong to this project supervisor')
        import psutil
        plan['host_supervision'] = {'stop_file': str(parent_stop), 'workflow_pid': os.getpid(),
            'workflow_started_at_epoch': psutil.Process().create_time()}
    return plan


def _controller_archive(plan):
    from .agents.staging import build_public_archive
    stream = io.BytesIO(build_public_archive(plan['staging']))
    with tarfile.open(fileobj=stream, mode='a') as archive:
        def add(name, data):
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
        for name in ('bounded_subprocess.py', 'process_containment.py', 'system_probe.py', 'memory_budget.py'):
            add('__controller/public-code/simulation_ready_cad_workflow/validation_pipeline/runtime/' + name,
                (CODE_ROOT / 'simulation_ready_cad_workflow/validation_pipeline/runtime' / name).read_bytes())
        add('__controller/public-code/simulation_ready_cad_workflow/validation_pipeline/runtime/__init__.py', b'')
        add('__controller/compute-job.json', json.dumps(plan['job']).encode('utf-8'))
        add('__controller/compute-stdin.bin', (plan['scratch'] / 'stdin.bin').read_bytes())
    return stream.getvalue()


def _wsl(profile, user=None):
    return ['wsl.exe', '-d', profile['distribution'], '-u', user or profile['run_user'], '--exec']


def _stage(plan):
    from .agents.staging import STAGE
    root = plan['job']['root']
    stage = 'from pathlib import Path\nPath(__import__("sys").argv[1]).parent.mkdir(parents=True,exist_ok=True)\n' + STAGE
    stage += "\nimport sys\nsys.path.insert(0,str(root/'__controller/public-code'))\n"
    stage += 'from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_compute_wsl import finalize_staging\n'
    stage += "finalize_staging(root/'__controller/compute-job.json')\n"
    result = subprocess.run(_wsl(plan['profile'], 'root') + ['/usr/bin/python3', '-B', '-c', stage, root],
        input=_controller_archive(plan), capture_output=True, timeout=90,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    (plan['scratch'] / 'stage.stdout.log').write_bytes(result.stdout)
    (plan['scratch'] / 'stage.stderr.log').write_bytes(result.stderr)
    if result.returncode:
        raise RuntimeError('WSL public compute staging failed; preserve its original receipt')


def finalize_staging(job_path):
    """Trusted staging step, after physical copies exist and before any workload."""
    job_path = Path(job_path)
    job = json.loads(job_path.read_text())
    roots = [Path(item['target']) for item in job['policy']['mounts']]
    records = []
    manifest = []
    executed = job_path.parent / 'executed-inputs'
    executed.mkdir()
    for index, row in enumerate(job['files']):
        path = Path(row['linux'])
        if _sha(path) != row.get('staged_sha256', row['original_sha256']):
            raise ValueError('Staged compute bytes differ from their explicit source snapshot')
        if row['json']:
            try:
                value = json.loads(path.read_text(encoding='utf-8-sig'))
            except (ValueError, UnicodeError):
                value = None
            if value is not None:
                rebound = rebind_source_stats(value, allowed_roots=roots, records=records, location=row['linux'])
                if rebound != value:
                    _save(path, rebound)
            shutil.copyfile(path, executed / (str(index) + '.json'))
            (executed / (str(index) + '.json')).chmod(0o444)
        manifest.append({**row, 'executed_sha256': _sha(path)})
    _save(job_path.parent / 'relocation-inputs.json', {'files': manifest, 'source_stat_relocations': records,
        'source_hashes_rewritten': False, 'original_files_modified': False})


def _driver(job_path):
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.policy import parse_policy
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.srt import run_srt
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.execution import HarnessControl
    job_path = Path(job_path)
    job = json.loads(job_path.read_text())
    policy = dict(job['policy'])
    paths = list(dict.fromkeys(str(Path(path).resolve(strict=True)) for path in job['profile']['runtime_read_paths']))
    policy['mounts'] = policy['mounts'] + [{'source': path, 'target': path, 'access': 'read'} for path in paths]
    # Coalesce contained public runtime roots without widening the actual view.
    reads = [item for item in policy['mounts'] if item['access'] == 'read']
    policy['mounts'] = [item for item in policy['mounts'] if item['access'] == 'write' or not any(
        item != other and _inside(Path(item['target']), Path(other['target'])) for other in reads)]
    checked = parse_policy(policy, job_path.parent, reserved_targets=('/proc', '/dev', '/sys'))
    cancel, finished = threading.Event(), threading.Event()
    def watch():
        while not finished.wait(.025):
            if (job_path.parent / 'stop-requested').exists():
                cancel.set()
                return
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: cancel.set())
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        receipt = run_srt(checked, job['command'], job_path.parent / 'adapter',
            input_data=(job_path.parent / 'compute-stdin.bin').read_bytes(), cancel_event=cancel,
            harness_control=HarnessControl(cancel), allowed_domains=[],
            capture_limit_bytes=job['capture_limit_bytes'], **job['profile']['runtime'])
        _save(job_path.parent / 'boundary-result.json', receipt)
    finally:
        finished.set()
        watcher.join(timeout=1)


def _capture_runtime_bindings(value, *, output, roots, identity, evidence, records):
    if isinstance(value, list):
        return [_capture_runtime_bindings(child, output=output, roots=roots, identity=identity,
            evidence=evidence, records=records) for child in value]
    if not isinstance(value, dict):
        return value
    result = {key: _capture_runtime_bindings(child, output=output, roots=roots, identity=identity,
        evidence=evidence, records=records) for key, child in value.items()}
    bindings = result.get('runtime_bindings')
    if isinstance(bindings, dict):
        relocated = {}
        for name, expected in bindings.items():
            source = Path(name).resolve(strict=True)
            if not any(_inside(source, root) for root in roots) or not source.is_file():
                raise ValueError('Runtime binding is outside the declared readonly public runtime/SDK roots')
            if not isinstance(expected, str) or _sha(source) != expected:
                raise ValueError('Runtime binding bytes do not match their original expected SHA')
            key = str(source)
            if key not in evidence:
                target = output / 'runtime-evidence' / identity / (str(len(evidence)) + '-' + source.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream, source.open('rb') as original:
                    shutil.copyfileobj(original, stream)
                if _sha(target) != expected:
                    raise ValueError('Captured public runtime evidence changed during copying')
                target.chmod(0o444)
                evidence[key] = str(target)
                records.append({'original_linux_path': name, 'resolved_runtime_path': key,
                    'evidence_path': str(target), 'sha256': expected, 'runtime_identity': str(source.parent)})
            relocated[evidence[key]] = expected
        result['runtime_bindings'] = relocated
    return result


def _prepare_runtime_evidence(job, controller):
    roots = [Path(path).resolve(strict=True) for path in job['profile']['runtime_read_paths']]
    roots.append(Path(job['root']) / 'sdk')
    evidence, records, changes = {}, [], []
    seeds = {row['linux']: row['executed_sha256'] for row in json.loads(
        (controller / 'relocation-inputs.json').read_text())['files']}
    for item in job['outputs']:
        output = Path(item['linux'])
        for path in sorted(output.rglob('*.json')):
            if path.is_symlink() or not path.is_file():
                raise ValueError('Compute output must contain ordinary files')
            if seeds.get(str(path)) == _sha(path):
                continue
            try:
                value = json.loads(path.read_text(encoding='utf-8-sig'))
            except (ValueError, UnicodeError):
                continue
            updated = _capture_runtime_bindings(value, output=output, roots=roots, identity=job['identity'],
                evidence=evidence, records=records)
            if updated != value:
                relative = Path(item['index']) / path.relative_to(output)
                original = controller / 'raw-runtime-bindings' / relative
                original.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, original)
                before = _sha(path)
                _save(path, updated)
                changes.append({'path': str(path), 'original_sha256': before, 'evidence_rebased_sha256': _sha(path)})
    _save(controller / 'runtime-evidence-manifest.json', {'files': records, 'documents': changes,
        'binding_hashes_changed': False, 'source': 'Stopped boundary; verified declared readonly public files only'})


def _export(job, controller, result):
    archive = controller / 'export.tar'
    with tarfile.open(archive, 'w', format=tarfile.PAX_FORMAT) as stream:
        for item in job['outputs'] if result.get('cleanup_confirmed') else []:
            root = Path(item['linux'])
            for path in sorted(root.rglob('*')):
                if path.is_symlink() or not (path.is_file() or path.is_dir()):
                    raise ValueError('Compute output contains a non-ordinary entry')
                stream.add(path, arcname='outputs/' + item['index'] + '/' + path.relative_to(root).as_posix(), recursive=False)
        for name in ('controller-result.json', 'boundary-result.json', 'relocation-inputs.json', 'runtime-evidence-manifest.json'):
            path = controller / name
            if path.is_file():
                stream.add(path, arcname='metadata/' + name, recursive=False)
        for name in ('executed-inputs', 'raw-runtime-bindings'):
            root = controller / name
            if root.is_dir():
                for path in root.rglob('*'):
                    if path.is_file() and not path.is_symlink():
                        stream.add(path, arcname='metadata/' + name + '/' + path.relative_to(root).as_posix(), recursive=False)
        for name in ('stdout.log', 'stderr.log'):
            path = controller / 'adapter' / name
            if path.is_file():
                stream.add(path, arcname='metadata/' + name, recursive=False)


def _linux_controller(job_path):
    from simulation_ready_cad_workflow.validation_pipeline.runtime.bounded_subprocess import run_bounded_subprocess, BoundedSubprocessError
    job_path = Path(job_path)
    job = json.loads(job_path.read_text())
    controller = job_path.parent
    if os.name != 'posix' or os.getuid() != 1000:
        raise RuntimeError('The existing isolated Linux harness user is required')
    started = time.monotonic()
    result = {'schema_version': 1, 'measurement_environment': 'Linux ancestor outside SRT',
        'distribution': job['profile']['distribution'], 'linux_controller_pid': os.getpid(),
        'cleanup_confirmed': False, 'error': None, 'memory_budget': None}
    stop_path = controller / 'stop-requested'
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stop_path.touch(exist_ok=True))
    try:
        outer = run_bounded_subprocess([job['profile']['controller_python'], '-I', str(Path(__file__).resolve()), '--driver', str(job_path)],
            cwd=str(controller), env=None, input_bytes=b'', cooperative_stop=lambda _: stop_path.touch(exist_ok=True),
            cleanup_grace_seconds=5, **job['limits'])
        result['memory_budget'] = outer.memory_budget
    except BoundedSubprocessError as error:
        result.update(error={'code': error.code, 'message': error.message},
            memory_budget=getattr(error, 'memory_budget', None), cooperative_cleanup=getattr(error, 'cooperative_cleanup', None))
    except Exception as error:
        result['error'] = {'code': 'FORMAL_SANDBOX_RUNTIME', 'message': type(error).__name__}
    receipt = json.loads((controller / 'boundary-result.json').read_text()) if (controller / 'boundary-result.json').is_file() else {}
    result.update(boundary_receipt=receipt, cleanup_confirmed=receipt.get('cleanup_confirmed') is True,
                  returncode=receipt.get('returncode'))
    if result['cleanup_confirmed']:
        try:
            _prepare_runtime_evidence(job, controller)
        except Exception as error:
            result['provenance_error_type'] = type(error).__name__
            if result['error'] is None:
                result['error'] = {'code': 'FORMAL_SANDBOX_PROVENANCE', 'message': str(error)}
    result['linux_wall_seconds_including_cleanup'] = time.monotonic() - started
    _save(controller / 'controller-result.json', result)
    _export(job, controller, result)


def _stop(plan):
    marker = plan['job']['controller'] + '/stop-requested'
    return subprocess.run(_wsl(plan['profile']) + ['/usr/bin/python3', '-I', '-c',
        'from pathlib import Path;import sys;Path(sys.argv[1]).touch(exist_ok=True)', marker],
        stdin=subprocess.DEVNULL, capture_output=True, timeout=15,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def _invoke(plan):
    profile, scratch, job = plan['profile'], plan['scratch'], plan['job']
    helper = job['controller'] + '/public-code/simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox/formal_compute_wsl.py'
    command = _wsl(profile) + [profile['controller_python'], '-I', helper, '--controller', job['controller'] + '/compute-job.json']
    with (scratch / 'controller.stdout.log').open('xb') as out, (scratch / 'controller.stderr.log').open('xb') as err:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        active_path = None
        active = None
        if plan.get('host_supervision'):
            from ..mechanism.io import write_json_atomic
            active = {**plan['host_supervision'], 'controller_pid': process.pid, 'status': 'running',
                'controller_kind': 'owned_wsl_transport', 'measurement_environment': 'Linux ancestor outside SRT'}
            active_path = Path(active['stop_file'] + '.active.json')
            write_json_atomic(active_path, active)
        try:
            timeout = job['limits']['timeout_seconds']
            deadline = None if timeout is None else time.monotonic() + timeout + 120
            stop_sent = False
            stop_deadline = None
            while process.poll() is None:
                if active is not None and Path(active['stop_file']).exists() and not stop_sent:
                    _stop(plan)
                    stop_sent = True
                    stop_deadline = time.monotonic() + 90
                if ((deadline is not None and time.monotonic() > deadline)
                        or (stop_deadline is not None and time.monotonic() > stop_deadline)):
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    process.wait(timeout=.1)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            _stop(plan)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            raise
        finally:
            if active_path is not None:
                write_json_atomic(active_path, {**active, 'status': 'stopped', 'transport_exited': process.poll() is not None})
    return process.returncode


def _fetch(plan):
    archive = plan['scratch'] / 'recovered.tar'
    remote = plan['job']['controller'] + '/export.tar'
    with archive.open('xb') as output, (plan['scratch'] / 'fetch.stderr.log').open('xb') as errors:
        result = subprocess.run(_wsl(plan['profile']) + ['/usr/bin/python3', '-I', '-c',
            'import shutil,sys;from pathlib import Path\nwith Path(sys.argv[1]).open("rb") as stream:shutil.copyfileobj(stream,sys.stdout.buffer,1024*1024)', remote],
            stdin=subprocess.DEVNULL, stdout=output, stderr=errors, timeout=90,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise RuntimeError('WSL compute evidence export is unavailable; preserve the owned Linux run')
    raw = plan['scratch'] / 'recovered-raw'
    raw.mkdir()
    extract_archive(archive, raw, {item['index'] for item in plan['job']['outputs']})
    return raw


def extract_archive(archive, raw, output_indices):
    raw = Path(raw).resolve(strict=True)
    devices = {'CON', 'PRN', 'AUX', 'NUL', *('COM' + str(i) for i in range(1, 10)),
               *('LPT' + str(i) for i in range(1, 10))}
    with tarfile.open(archive, 'r:') as stream:
        for member in stream:
            name = PurePosixPath(member.name)
            if ('\\' in member.name or ':' in member.name or str(name) != member.name
                    or name.is_absolute() or '..' in name.parts or not name.parts or name.parts[0] not in {'outputs', 'metadata'}
                    or not (member.isfile() or member.isdir())):
                raise ValueError('Unexpected compute export entry')
            if any(part.endswith(('.', ' ')) or part.split('.', 1)[0].upper() in devices for part in name.parts):
                raise ValueError('Compute output requires ordinary portable Windows filenames')
            if name.parts[0] == 'outputs' and (len(name.parts) < 2 or name.parts[1] not in output_indices):
                raise ValueError('Compute output does not belong to this call')
            path = raw.joinpath(*name.parts).resolve()
            if path == raw or not _inside(path, raw):
                raise ValueError('Compute export path leaves this fresh recovery directory')
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('xb') as target:
                    shutil.copyfileobj(stream.extractfile(member), target)


def recover_outputs(plan, raw):
    """Retain raw executed bytes and relocate only owned published output copies."""
    job = plan['job']
    metadata = raw / 'metadata'
    inputs = json.loads((metadata / 'relocation-inputs.json').read_text())
    executed = {row['linux']: row for row in inputs['files']}
    reverse = [(after, before) for before, after in job['mappings']]
    changes, published = [], []
    pending_json = []
    for item in job['outputs']:
        source = raw / 'outputs' / item['index']
        target = Path(item['host'])
        if not source.is_dir():
            continue
        for path in sorted(source.rglob('*')):
            relative = path.relative_to(source)
            destination = target / relative
            if path.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            if destination.is_symlink():
                raise ValueError('An owned output destination became a link')
            linux = item['linux'] + '/' + relative.as_posix()
            seed = executed.get(linux)
            digest = _sha(path)
            if seed and digest == seed['executed_sha256'] and destination.is_file() and _sha(destination) == seed['original_sha256']:
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix.lower() == '.json':
                try:
                    value = json.loads(path.read_text(encoding='utf-8-sig'))
                except (ValueError, UnicodeError):
                    value = None
                if value is not None:
                    pending_json.append((path, destination, value, digest))
                    continue
            shutil.copyfile(path, destination)
            if 'runtime-evidence' in relative.parts:
                destination.chmod(0o444)
            published.append({'path': str(destination), 'executed_sha256': digest, 'published_sha256': _sha(destination), 'bytes_changed': False})
    allowed = [Path(item['host']) for item in job['outputs']]
    allowed += [Path(before) for before, _ in job['mappings'] if Path(before).is_dir()]
    for source, destination, value, digest in pending_json:
        mapped = map_paths(value, reverse)
        mapped = rebind_source_stats(mapped, allowed_roots=allowed, records=changes, location=str(destination))
        if mapped == value:
            shutil.copyfile(source, destination)
        else:
            _save(destination, mapped)
        published.append({'path': str(destination), 'executed_sha256': digest,
            'published_sha256': _sha(destination), 'bytes_changed': _sha(destination) != digest})
    manifest = {'schema_version': 1, 'mappings': job['mappings'], 'inputs': inputs,
        'outputs': published, 'host_source_stat_relocations': changes,
        'raw_executed_evidence': str(raw), 'original_and_executed_request_hashes_preserved': True,
        'hash_fields_rewritten': False, 'physics_numeric_or_verdict_fields_changed': False}
    runtime_manifest = metadata / 'runtime-evidence-manifest.json'
    if runtime_manifest.is_file():
        manifest['runtime_evidence'] = map_paths(json.loads(runtime_manifest.read_text()), reverse)
    _save(plan['scratch'] / 'relocation-manifest.json', manifest)
    return manifest


def run_compute(command, *, profile, workspace, project, inputs, outputs, timeout_seconds,
                max_rss_bytes='auto', max_output_bytes=16 * 1024 * 1024, env=None, input_bytes=b'',
                cwd=None, experimental_no_timeout=False, runner=None):
    from .formal_compute import _error
    from ..runtime.bounded_subprocess import BoundedSubprocessResult
    started = time.monotonic()
    try:
        plan = prepare_call(command, profile=profile, workspace=workspace, project=project, inputs=inputs,
            outputs=outputs, timeout_seconds=timeout_seconds, max_rss_bytes=max_rss_bytes,
            max_output_bytes=max_output_bytes, env=env, input_bytes=input_bytes, cwd=cwd,
            experimental_no_timeout=experimental_no_timeout)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise _error('FORMAL_SANDBOX_CONFIGURATION', str(error)) from error
    # Never run the Windows caller's RSS monitor around wsl.exe. The staged
    # exact bounded_subprocess implementation observes real Linux descendants.
    try:
        _stage(plan)
        returncode = _invoke(plan)
        raw = _fetch(plan)
    except Exception as error:
        failure = _error('FORMAL_SANDBOX_TRANSPORT', type(error).__name__ + ': ' + str(error))
        failure.sandbox_evidence = str(plan['scratch'])
        raise failure from error
    metadata = raw / 'metadata'
    outcome = json.loads((metadata / 'controller-result.json').read_text())
    recovery_error = None
    if outcome.get('cleanup_confirmed') is True:
        try:
            recover_outputs(plan, raw)
        except (OSError, ValueError, TypeError) as error:
            recovery_error = type(error).__name__ + ': ' + str(error)
    observation = {**outcome, 'transport_returncode': returncode,
        'wall_seconds_including_staging_and_cleanup': time.monotonic() - started,
        'output_recovery_error': recovery_error, 'windows_process_rss_used': False}
    _save(plan['scratch'] / 'compute-observation.json', observation)
    if outcome.get('error'):
        failure = _error(outcome['error']['code'], outcome['error']['message'])
        failure.memory_budget = outcome.get('memory_budget')
        failure.cooperative_cleanup = outcome.get('cooperative_cleanup')
        failure.sandbox_evidence = str(plan['scratch'])
        failure.sandbox_output_recovery_pending = recovery_error is not None or not outcome.get('cleanup_confirmed')
        raise failure
    if outcome.get('cleanup_confirmed') is not True:
        raise _error('FORMAL_SANDBOX_CLEANUP', 'WSL boundary cleanup is unconfirmed; retain ' + str(plan['scratch']))
    if recovery_error:
        raise _error('FORMAL_SANDBOX_PROVENANCE', recovery_error)
    receipt = outcome.get('boundary_receipt', {})
    if receipt.get('status') in {'timeout', 'output_limit'}:
        code = 'BOUNDED_SUBPROCESS_TIMEOUT' if receipt['status'] == 'timeout' else 'BOUNDED_SUBPROCESS_OUTPUT_LIMIT'
        raise _error(code, 'The existing Linux SRT boundary reported ' + receipt['status'])
    if receipt.get('status') not in {'completed', 'command_failed'}:
        raise _error('FORMAL_SANDBOX_RUNTIME', 'The Linux compute boundary reported ' + str(receipt.get('status')))
    stdout = (metadata / 'stdout.log').read_bytes() if (metadata / 'stdout.log').is_file() else b''
    stderr = (metadata / 'stderr.log').read_bytes() if (metadata / 'stderr.log').is_file() else b''
    if len(stdout) > max_output_bytes or len(stderr) > max_output_bytes:
        raise _error('BOUNDED_SUBPROCESS_OUTPUT_LIMIT', 'Compute output exceeded the original per-stream output limit')
    return BoundedSubprocessResult(receipt['returncode'], stdout, stderr, outcome.get('memory_budget'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--controller')
    parser.add_argument('--driver')
    args = parser.parse_args()
    if bool(args.controller) == bool(args.driver):
        parser.error('Select exactly one trusted controller phase')
    if args.controller:
        _linux_controller(args.controller)
    else:
        _driver(args.driver)
