"""Offline file boundaries for trusted Harness launches of authored programs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import sys
import threading
import time
import uuid


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _inside(path, root):
    try:
        Path(path).relative_to(root)
        return True
    except ValueError:
        return False


def _error(code, message):
    from ..runtime.bounded_subprocess import BoundedSubprocessError
    return BoundedSubprocessError(code, message)


def sandbox_kind(workspace):
    """'shared-proc' when the installed sandbox keeps the container's /proc (srt.shared_proc); 'gvisor' for the
    full sandbox inside a gVisor kernel (gvisor_kernel), where it hides as much but takes longer to start;
    else 'full'. Results carry it, because the three do not hide the same things or take the same time."""
    profile = _profile(Path(workspace))
    if profile.get('backend') != 'srt':
        return 'full'
    from .srt import shared_proc
    from .gvisor_kernel import inside
    if shared_proc(profile['runtime']['srt_entrypoint']):
        return 'shared-proc'
    return 'gvisor' if inside() else 'full'


def _profile(workspace):
    selected = os.environ.get('CADHARNESS_SANDBOX_CONFIG')
    config_path = Path(selected).expanduser() if selected else workspace / '.runtime_runs/benchmark_sandbox/runtime.json'
    if not config_path.is_absolute():
        raise ValueError('The installed compute configuration must be absolute')
    config = _read(config_path)
    if not isinstance(config, dict) or config.get('schema_version') != 1 or not isinstance(config.get('compute'), dict):
        raise ValueError('Formal execution requires an installed offline compute profile')
    profile_path = Path(config['compute']['runtime_profile']).expanduser()
    if not profile_path.is_absolute():
        raise ValueError('The installed offline compute profile path must be absolute')
    profile = _read(profile_path)
    if isinstance(profile, dict) and profile.get('backend') == 'wsl_srt':
        from .formal_compute_wsl import validate_profile
        return validate_profile(profile)
    fields = {'schema_version', 'backend', 'controller_python', 'interpreter_map', 'runtime', 'runtime_read_paths'}
    if (not isinstance(profile, dict) or set(profile) - fields - {'runtime_mounts'} or fields - set(profile) or profile['schema_version'] != 1
            or profile['backend'] not in ('srt', 'nsjail')):
        raise ValueError('An explicit version1 offline SRT or NsJail compute profile is required')
    if 'runtime_mounts' in profile:
        if profile['backend'] != 'nsjail' or not isinstance(profile['runtime_mounts'], list):
            raise ValueError('Mapped readonly runtime directories are supported only by explicit NsJail profiles')
        for row in profile['runtime_mounts']:
            if (not isinstance(row, dict) or set(row) != {'source', 'target'}
                    or any(not isinstance(row[key], str) or not Path(row[key]).is_absolute()
                           or Path(row[key]).parent == Path(row[key]) for key in ('source', 'target'))):
                raise ValueError('Mapped runtime entries require absolute non-root source and target paths')
    if not isinstance(profile['interpreter_map'], dict) or not profile['interpreter_map']:
        raise ValueError('The trusted profile must select the permitted compute interpreters')
    if not isinstance(profile['runtime_read_paths'], list) or not profile['runtime_read_paths']:
        raise ValueError('The installed readonly runtime closure is required')
    paths = [profile['controller_python'], *profile['interpreter_map'].values(), *profile['runtime_read_paths']]
    for raw in paths:
        if not isinstance(raw, str) or not Path(raw).is_absolute() or Path(raw).parent == Path(raw):
            raise ValueError('Compute runtime paths must be explicit absolute non-root paths')
    allowed = ({'node_executable', 'srt_entrypoint', 'tini_executable', 'controller_path'}
               if profile['backend'] == 'srt' else {'nsjail_executable', 'tini_executable'})
    required = allowed - {'controller_path'}
    if (not isinstance(profile['runtime'], dict) or set(profile['runtime']) - allowed
            or required - set(profile['runtime'])):
        raise ValueError('Compute runtime cannot configure accounts or network transport')
    return profile


def _map(value, mappings):
    from .formal_relocation import map_paths
    return map_paths(value, mappings)


def _recover_outputs(receipt, output_roots, *, allowed_roots=(), evidence_root=None):
    snapshot = Path(receipt['snapshot_root']).resolve(strict=True)
    for target in output_roots:
        source = snapshot / target.as_posix().lstrip('/')
        if not source.is_dir():
            raise ValueError('The stopped compute snapshot is missing a declared output')
        for path in sorted(source.rglob('*')):
            relative = path.relative_to(source)
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
                raise ValueError('Compute output contains a non-ordinary entry')
            destination = target / relative
            if destination.is_symlink():
                raise ValueError('An output destination became a symbolic link')
            if path.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
    if allowed_roots:
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_relocation import rebind_source_stats
        records, documents = [], []
        for root in output_roots:
            for path in sorted(root.rglob('*.json')):
                try:
                    value = _read(path)
                except (OSError, ValueError):
                    continue
                rebound = rebind_source_stats(value, allowed_roots=allowed_roots, records=records, location=str(path))
                if rebound != value:
                    original = path.read_bytes()
                    if evidence_root is None:
                        raise ValueError('Copied-source relocation requires retained original evidence')
                    saved = Path(evidence_root) / 'before-host-stat-rebind' / (str(len(documents)) + '-' + path.name)
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    saved.write_bytes(original)
                    path.write_text(json.dumps(rebound), encoding='utf-8')
                    documents.append({'path': str(path), 'original_export': str(saved),
                        'original_export_sha256': hashlib.sha256(original).hexdigest(),
                        'mapped_export_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        if evidence_root is not None:
            (Path(evidence_root) / 'output-relocations.json').write_text(json.dumps({
                'documents': documents, 'source_stat_rebindings': records,
                'source_bytes_hashes_preserved': True}, indent=2), encoding='utf-8')


def geometry_inputs(scene):
    """Collect declared file locations; run_compute still checks their ownership."""
    found = []
    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in {'source_file', 'mesh_file', 'scene_file'} and isinstance(child, str) and Path(child).is_absolute():
                    found.append(Path(child).resolve().parent)
                elif isinstance(child, (dict, list)):
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    visit(scene)
    return list(dict.fromkeys(found))


def validate_data_grants(workspace, project, inputs, outputs):
    """Validate host ownership before either native or WSL staging."""
    workspace, project = Path(workspace).resolve(), Path(project).resolve()
    state = _read(project / 'workflow.json')
    if state.get('schema_version') != 'slim_harness_workflow_v1' or not _inside(project, workspace / '.runtime_runs/projects'):
        raise ValueError('Formal compute project must be the selected canonical Harness project')
    write_roots = [Path(path).resolve(strict=True) for path in outputs]
    draft_attempts = workspace / '.runtime_runs/author_tools'
    revision = project / 'runs' / ('r%02d' % int(state.get('revision', 1)))
    design = (revision / 'design').resolve()
    isolated_design = (workspace / '.runtime_runs/experiment_workspaces' / project.name / 'design').resolve()
    if not _inside(design, project) and design != isolated_design:
        raise ValueError('The current design resolves outside its own project workspace')
    owned_input_roots = [design]
    attempt_roots = []
    for path in write_roots:
        owner = None
        for parent in (revision / 'attempts', revision / 'template_runs', draft_attempts):
            if _inside(path, parent) and path != parent:
                name = path.relative_to(parent).parts[0]
                if parent.name == 'template_runs' and re.fullmatch(r'a[0-9]{3,}', name) is None:
                    continue
                owner = parent / name
                break
        if not path.is_dir() or owner is None:
            raise ValueError('Compute outputs must belong to one current-revision or Harness draft attempt')
        attempt_roots.append(owner)
    if not write_roots or len(set(attempt_roots)) != 1:
        raise ValueError('Compute outputs must be individual current-revision or Harness draft-attempt directories')
    owned_input_roots.extend(attempt_roots)
    selected_inputs = [Path(path).resolve(strict=True) for path in inputs]
    if any(not any(_inside(path, root) for root in [*owned_input_roots, *write_roots]) for path in selected_inputs):
        raise ValueError('Compute inputs must belong to this project; public source comes from the curated SDK')
    if any(_inside(left, right) or _inside(right, left) for i, left in enumerate(write_roots) for right in write_roots[i + 1:]):
        raise ValueError('Compute output roots must not overlap')
    return selected_inputs, write_roots


def _release_sdk(scratch, code_root):
    """Drop this call's private copy of the public SDK once its boundary is gone.

    The copy repeats the campaign code for every formal computation. The job,
    inputs, result, observation, logs and adapter evidence stay in place.
    """
    sdk = Path(scratch) / 'sdk'
    try:
        if sdk.is_symlink() or not sdk.is_dir():
            return
        shutil.rmtree(sdk)
        (Path(scratch) / 'sdk-released.json').write_text(json.dumps({
            'schema_version': 1, 'staged_from': str(code_root),
            'scope': 'Only the repeated public SDK copy was removed after confirmed boundary cleanup'}) + '\n',
            encoding='utf-8')
    except OSError:
        pass  # Bookkeeping only; the computation's outcome is already final.


def run_compute(command, *, workspace, project, inputs, outputs, timeout_seconds,
                max_rss_bytes='auto', max_output_bytes=16 * 1024 * 1024, env=None,
                input_bytes=b'', cwd=None, experimental_no_timeout=False, runner=None):
    from ..runtime.bounded_subprocess import run_bounded_subprocess, BoundedSubprocessResult, BoundedSubprocessError
    started = time.monotonic()
    runner = runner or run_bounded_subprocess
    workspace = Path(workspace).resolve()
    requested_project = Path(project).absolute() if project is not None else None
    project = requested_project.resolve() if requested_project is not None else None
    canonical_project = project is not None and (
        _inside(requested_project, workspace / '.runtime_runs/projects')
        or _inside(project, workspace / '.runtime_runs/projects'))
    try:
        state = _read(project / 'workflow.json') if project is not None and (project / 'workflow.json').is_file() else {}
        if not isinstance(state, dict):
            raise ValueError('Workflow state must be a JSON object')
    except (OSError, ValueError) as error:
        if canonical_project:
            raise _error('FORMAL_SANDBOX_CONFIGURATION', 'The selected formal workflow state is unavailable or invalid') from error
        state = {}
    schema = state.get('schema_version')
    options = {'timeout_seconds': timeout_seconds, 'max_rss_bytes': max_rss_bytes,
               'max_output_bytes': max_output_bytes, 'env': env, 'cwd': cwd or workspace,
               'input_bytes': input_bytes, 'experimental_no_timeout': experimental_no_timeout}
    draft = (schema == 'slim_sandbox_draft_v1' and workspace.name == '.cadharness-draft'
             and canonical_project)
    if canonical_project and schema != 'slim_harness_workflow_v1' and not draft:
        raise _error('FORMAL_SANDBOX_CONFIGURATION', 'A canonical formal project requires a valid Slim workflow schema')
    if draft or schema != 'slim_harness_workflow_v1':
        return runner(command, **options)
    from ..slim_harness.project_isolation import confined_compute
    isolated = confined_compute(workspace, project, env)
    if isolated is not None:
        return runner(command, **{**options, **isolated})
    try:
        profile = _profile(workspace)
        selected_inputs, write_roots = validate_data_grants(workspace, project, inputs, outputs)
        if profile['backend'] == 'wsl_srt':
            from .formal_compute_wsl import run_compute as run_wsl_compute
            return run_wsl_compute(command, profile=profile, workspace=workspace, project=project,
                inputs=selected_inputs, outputs=write_roots, timeout_seconds=timeout_seconds,
                max_rss_bytes=max_rss_bytes, max_output_bytes=max_output_bytes, env=env,
                input_bytes=input_bytes, cwd=cwd, experimental_no_timeout=experimental_no_timeout, runner=runner)
        if os.name != 'posix':
            raise ValueError('Offline compute requires its Linux controller; a Windows wrapper cannot certify guest RSS')
        command = [str(value) for value in command]
        interpreter = Path(command[0]).resolve(strict=True)
        interpreters = {str(Path(key).resolve()): value for key, value in profile['interpreter_map'].items()}
        if str(interpreter) not in interpreters:
            raise ValueError('The requested interpreter is not in the installed compute profile')
        scratch = workspace / '.runtime_runs/sandbox_compute' / uuid.uuid4().hex
        scratch.mkdir(parents=True, exist_ok=False)
        sdk = scratch / 'sdk'
        from .formal_worker import stage_public_sdk
        code_root = Path(__file__).resolve().parents[3]
        selected_template = stage_public_sdk(code_root, sdk, project)
        reference = scratch / 'inputs'
        reference.mkdir()
        mappings = [(str(workspace / 'simulation_ready_cad_workflow'), str(sdk / 'simulation_ready_cad_workflow')),
                    (str(workspace / 'benchmark_templates'), str(sdk / 'benchmark_templates')),
                    (str(code_root / 'simulation_ready_cad_workflow'), str(sdk / 'simulation_ready_cad_workflow')),
                    (str(code_root / 'benchmark_templates'), str(sdk / 'benchmark_templates'))]
        if selected_template is not None:
            from ..slim_harness.modes import settings
            mode = settings(project)
            mappings.append((str(Path(mode['template_file']).resolve(strict=True)), str(selected_template)))
        reads = []
        files = []
        for index, path in enumerate(selected_inputs):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ValueError('Compute inputs must be ordinary files or directories')
            if path.is_file():
                copied = reference / str(index) / path.name
                copied.parent.mkdir()
                mappings.append((str(path), str(copied)))
                files.append((path, copied))
            elif not any(_inside(path, out) for out in write_roots):
                if any(_inside(out, path) for out in write_roots):
                    raise ValueError('Readonly compute input cannot enclose a writable output')
                reads.append(path)
        relocations = []
        for path, copied in files:
            if path.suffix.lower() == '.json':
                original = _read(path)
                mapped = _map(original, mappings)
                if mapped == original:
                    shutil.copyfile(path, copied)
                else:
                    copied.write_text(json.dumps(mapped), encoding='utf-8')
            else:
                shutil.copyfile(path, copied)
            relocations.append({'source': str(path), 'staged': str(copied),
                'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'staged_sha256': hashlib.sha256(copied.read_bytes()).hexdigest(),
                'structured_path_mapping': path.suffix.lower() == '.json'})
        (scratch / 'input-relocations.json').write_text(json.dumps({'mappings': mappings, 'files': relocations}, indent=2), encoding='utf-8')
        runtime_reads = [Path(path).resolve(strict=True) for path in profile['runtime_read_paths']]
        runtime_mappings = [(Path(row['source']).resolve(strict=True), Path(row['target']))
                            for row in profile.get('runtime_mounts', [])]
        forbidden = [workspace / '.runtime_runs' / name for name in
                     ('projects', 'experiment_workspaces', 'author_tools', 'sandbox_compute')]
        if any(_inside(project, path) or _inside(workspace, path)
                or path in (Path('/'), Path('/home'), Path('/root'), Path.home())
                or any(_inside(path, area) or _inside(area, path) for area in forbidden)
                for path in [*runtime_reads, *(source for source, _target in runtime_mappings),
                             *(target for _source, target in runtime_mappings)]):
            raise ValueError('Installed runtime grants cannot contain the workspace or its projects')
        for index, (source, target) in enumerate(runtime_mappings):
            if not source.is_dir() or any(_inside(target, other) or _inside(other, target)
                    for other in [*runtime_reads, *(item[1] for item in runtime_mappings[:index])]):
                raise ValueError('Mapped runtime directories must be ordinary directories with disjoint targets')
        selected_interpreter = Path(interpreters[str(interpreter)])
        if runtime_mappings and not any(_inside(selected_interpreter, path) for path in
                   [*runtime_reads, *(target for _source, target in runtime_mappings)]):
            raise ValueError('The selected interpreter is outside the installed readonly runtime closure')
        read_roots = list(dict.fromkeys([*runtime_reads, *reads, reference, sdk]))
        read_roots = [path for path in read_roots if not any(path != other and _inside(path, other) for other in read_roots)]
        if any(not path.is_dir() for path in read_roots):
            raise ValueError('Compute runtime/input grants must be directories')
        environment = {name: value for name, value in dict(env or {}).items() if name in {
            'LANG', 'LC_ALL', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'PYTHONHASHSEED', 'SIMREADY_CONSTRUCTION_GUARDED_REQUEST'}}
        environment.update(PYTHONPATH=str(sdk), PYTHONDONTWRITEBYTECODE='1')
        environment = _map(environment, mappings)
        selected_cwd = Path(cwd).resolve() if cwd is not None else workspace
        selected_cwd = sdk if selected_cwd == workspace else selected_cwd
        if not any(_inside(selected_cwd, path) for path in [*read_roots, *write_roots]):
            raise ValueError('Compute cwd must be in its explicit view')
        policy = {'schema_version': 1, 'cwd': str(selected_cwd), 'env': environment,
            'timeout_seconds': None, 'mounts': [
                {'source': str(path), 'target': str(path), 'access': access}
                for access, paths in (('read', read_roots), ('write', write_roots)) for path in paths]}
        policy['mounts'].extend({'source': str(source), 'target': str(target), 'access': 'read'}
                                for source, target in runtime_mappings)
        command = [interpreters[str(interpreter)], *_map(command[1:], mappings)]
        from . import formal_relocation
        bootstrap = reference / 'compute-bootstrap.py'
        shutil.copyfile(Path(__file__).with_name('formal_compute_bootstrap.py'), bootstrap)
        shutil.copyfile(formal_relocation.__file__, reference / 'formal_relocation.py')
        ready_marker = 'FORMAL_COMPUTE_READY=' + uuid.uuid4().hex
        capture_bytes = 2 * max_output_bytes + len((ready_marker + '\n').encode())
        if type(max_output_bytes) is not int or max_output_bytes <= 0 or capture_bytes > 256 * 1024 * 1024:
            raise ValueError('Requested per-stream output limit exceeds the installed compute capture capability')
        bootstrap_config = reference / 'compute-bootstrap.json'
        bootstrap_config.write_text(json.dumps({'command': command, 'ready_marker': ready_marker,
            'rebind_snapshot_stats': profile['backend'] == 'nsjail',
            'json_inputs': [str(copied) for path, copied in files if path.suffix.lower() == '.json'],
            'derived_root': str(write_roots[0] / ('.compute-inputs-' + uuid.uuid4().hex)),
            'allowed_roots': [str(path) for path in [*read_roots, *write_roots]]}), encoding='utf-8')
        job = {'schema_version': 1, 'profile': profile, 'policy': policy, 'command': command,
               'max_output_bytes': max_output_bytes, 'result_dir': str(scratch / 'adapter'),
               'outputs': [str(path) for path in write_roots], 'harness_timeout_seconds': timeout_seconds,
               'bootstrap_command': [command[0], '-I', str(bootstrap), str(bootstrap_config)],
               'ready_marker': ready_marker, 'capture_limit_bytes': capture_bytes}
        parent_stop = os.environ.get('CADHARNESS_SANDBOX_STOP_FILE')
        if parent_stop:
            parent_stop = Path(parent_stop).resolve()
            if parent_stop.parent != project or not parent_stop.name.startswith('sandbox-stop-'):
                raise ValueError('The parent stop marker must belong to this project supervisor')
            import psutil
            job.update(parent_stop_file=str(parent_stop), workflow_pid=os.getpid(),
                       workflow_started_at_epoch=psutil.Process().create_time())
        job_path = scratch / 'job.json'
        job_path.write_text(json.dumps(job), encoding='utf-8')
        input_path = scratch / 'stdin.bin'; input_path.write_bytes(input_bytes)
        job['input_file'] = str(input_path)
        job_path.write_text(json.dumps(job), encoding='utf-8')
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise _error('FORMAL_SANDBOX_CONFIGURATION', str(error)) from error
    # This controller is a real Linux ancestor of the boundary and workload.
    # Existing RSS/output monitoring therefore observes the actual process tree.
    receipt_path = scratch / 'compute-result.json'
    stop_path = scratch / 'stop-requested'
    try:
        outer = runner([profile['controller_python'], '-I', str(Path(__file__).resolve()), '--job', str(job_path)],
            timeout_seconds=timeout_seconds, max_rss_bytes=max_rss_bytes, max_output_bytes=max_output_bytes,
            cwd=workspace, env=None, input_bytes=b'', experimental_no_timeout=experimental_no_timeout,
            cooperative_stop=lambda _owned: stop_path.touch(exist_ok=True), cleanup_grace_seconds=90)
    except BoundedSubprocessError as error:
        error.sandbox_evidence = str(scratch)
        retained = {}
        if not receipt_path.is_file():
            if profile['backend'] == 'nsjail' and error.code not in (
                    'BOUNDED_SUBPROCESS_MEMORY_UNAVAILABLE', 'BOUNDED_SUBPROCESS_START_FAILED'):
                error.sandbox_output_recovery_pending = True
        else:
            retained = _read(receipt_path)
            if (profile['backend'] == 'nsjail' and retained.get('cleanup_confirmed') is True
                    and retained.get('declared_outputs_recovered') is not True):
                try:
                    _recover_outputs(retained, write_roots,
                        allowed_roots=[row['source'] for row in job['policy']['mounts']], evidence_root=scratch)
                except (OSError, ValueError):
                    error.sandbox_output_recovery_pending = True
        (scratch / 'compute-observation.json').write_text(json.dumps({
            'status': 'bounded_failure', 'error_code': error.code,
            'wall_seconds_including_staging_and_cleanup': time.monotonic() - started,
            'memory_budget': getattr(error, 'memory_budget', None),
            'cooperative_cleanup': getattr(error, 'cooperative_cleanup', None),
            'boundary_cleanup_confirmed': retained.get('cleanup_confirmed') is True,
            'output_recovery_pending': getattr(error, 'sandbox_output_recovery_pending', False),
            'runtime_receipt': str(receipt_path)}), encoding='utf-8')
        if retained.get('cleanup_confirmed') is True and not getattr(error, 'sandbox_output_recovery_pending', False):
            _release_sdk(scratch, code_root)
        raise
    if not receipt_path.is_file():
        raise _error('FORMAL_SANDBOX_CLEANUP', 'Compute controller did not provide a terminal boundary receipt')
    receipt = _read(receipt_path)
    (scratch / 'controller.stdout.log').write_bytes(outer.stdout)
    (scratch / 'controller.stderr.log').write_bytes(outer.stderr)
    (scratch / 'compute-observation.json').write_text(json.dumps({
        'boundary_status': receipt.get('status'), 'wall_seconds_through_boundary_cleanup': time.monotonic() - started,
        'memory_budget': getattr(outer, 'memory_budget', None),
        'boundary_cleanup_confirmed': receipt.get('cleanup_confirmed') is True,
        'runtime_receipt': str(receipt_path)}), encoding='utf-8')
    result_dir = Path(job['result_dir'])
    stdout = (result_dir / 'stdout.log').read_bytes() if (result_dir / 'stdout.log').is_file() else b''
    stdout = stdout.replace((job['ready_marker'] + '\n').encode(), b'', 1)
    stderr = (result_dir / 'stderr.log').read_bytes() if (result_dir / 'stderr.log').is_file() else b''
    if receipt.get('cleanup_confirmed') is not True:
        raise _error('FORMAL_SANDBOX_CLEANUP', 'Compute boundary cleanup is unconfirmed; retain ' + str(scratch))
    if profile['backend'] == 'nsjail' and receipt.get('declared_outputs_recovered') is not True:
        try:
            _recover_outputs(receipt, write_roots,
                allowed_roots=[row['source'] for row in job['policy']['mounts']], evidence_root=scratch)
        except (OSError, ValueError) as error:
            raise _error('FORMAL_SANDBOX_OUTPUT', str(error)) from error
    # The boundary is gone and declared outputs are in place: nothing reads the staged SDK again.
    _release_sdk(scratch, code_root)
    if outer.returncode != 0:
        raise _error('FORMAL_SANDBOX_CONTROLLER', 'Compute controller failed after retaining its boundary evidence: ' + str(scratch))
    if receipt.get('status') == 'timeout':
        raise _error('BOUNDED_SUBPROCESS_TIMEOUT', 'The Harness compute deadline expired inside its file boundary')
    if receipt.get('status') == 'output_limit':
        raise _error('BOUNDED_SUBPROCESS_OUTPUT_LIMIT', 'Compute output exceeded the declared bound')
    if receipt.get('status') not in ('completed', 'command_failed'):
        raise _error('FORMAL_SANDBOX_RUNTIME', 'Compute boundary failed: ' + str(receipt.get('status')))
    if len(stdout) > max_output_bytes or len(stderr) > max_output_bytes:
        raise _error('BOUNDED_SUBPROCESS_OUTPUT_LIMIT', 'Compute output exceeded the original per-stream output limit')
    (scratch / 'compute-observation.json').write_text(json.dumps({
        'boundary_status': receipt['status'], 'wall_seconds_including_staging_and_cleanup': time.monotonic() - started,
        'memory_budget': getattr(outer, 'memory_budget', None), 'boundary_cleanup_confirmed': True,
        'declared_outputs_available': True, 'runtime_receipt': str(receipt_path)}), encoding='utf-8')
    return BoundedSubprocessResult(receipt['returncode'], stdout, stderr, getattr(outer, 'memory_budget', None))


def _driver(job_path):
    if __package__ in (None, ''):
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.policy import parse_policy
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.execution import HarnessControl, StartupGuard
    from simulation_ready_cad_workflow.validation_pipeline.mechanism.io import write_json_atomic
    job = _read(job_path)
    profile = job['profile']
    cancel = threading.Event()
    finished = threading.Event()
    def observe_stop():
        stop_path = Path(job_path).with_name('stop-requested')
        while not finished.wait(.025):
            if stop_path.exists() or job.get('parent_stop_file') and Path(job['parent_stop_file']).exists():
                cancel.set()
                return
    watcher = threading.Thread(target=observe_stop, daemon=True)
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: cancel.set())
    policy = parse_policy(job['policy'], Path(job_path).parent,
                          reserved_targets=('/proc', '/dev', '/sys') if profile['backend'] == 'srt' else
                          ('/proc', '/dev', '/sys', '/tmp', '/run', '/home/agent', '/__sandbox'))
    if profile['backend'] == 'srt':
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import srt as adapter
        run = adapter.run_srt
    else:
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import nsjail as adapter
        run = adapter.run_nsjail
    active_path = None
    active = None
    if job.get('parent_stop_file'):
        active_path = Path(job['parent_stop_file'] + '.active.json')
        active = {'workflow_pid': job['workflow_pid'], 'workflow_started_at_epoch': job['workflow_started_at_epoch'],
                  'stop_file': job['parent_stop_file'], 'controller_pid': os.getpid(),
                  'output': str(Path(job_path).parent), 'status': 'running', 'kind': 'compute'}
        write_json_atomic(active_path, active)
    watcher.start()
    receipt = None
    try:
        startup = StartupGuard(120, lambda stream, line: stream == 'stdout' and line.rstrip('\r\n') == job['ready_marker'])
        receipt = run(policy, job['bootstrap_command'], job['result_dir'], input_data=Path(job['input_file']).read_bytes(),
                      cancel_event=cancel, harness_control=HarnessControl(cancel), allowed_domains=[],
                      startup_guard=startup, capture_limit_bytes=job['capture_limit_bytes'], **profile['runtime'])
        write_json_atomic(Path(job_path).with_name('compute-result.json'), receipt)
        if profile['backend'] == 'nsjail' and receipt.get('cleanup_confirmed') is True:
            _recover_outputs(receipt, [Path(path) for path in job['outputs']],
                allowed_roots=[row['source'] for row in job['policy']['mounts']], evidence_root=Path(job_path).parent)
            receipt['declared_outputs_recovered'] = True
            write_json_atomic(Path(job_path).with_name('compute-result.json'), receipt)
    finally:
        finished.set()
        watcher.join(timeout=1)
        if active_path is not None:
            write_json_atomic(active_path, {**active, 'status': 'stopped',
                'boundary_cleanup_confirmed': receipt is not None and receipt.get('cleanup_confirmed') is True,
                'runtime_receipt': str(Path(job_path).with_name('compute-result.json'))})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    _driver(parser.parse_args().job)
