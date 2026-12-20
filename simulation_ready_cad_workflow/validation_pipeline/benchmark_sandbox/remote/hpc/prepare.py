"""Generate new public guest packages from maintained accepted sources only."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import stat

from .spec import budgets, contains, load_spec, planned_runtime as runtime_plan
from .api_route import route_settings
from ...formal_limits import (PROMPT_BYTES, WORK_BYTES, SESSION_BYTES, SESSION_METADATA_BYTES,
    PUBLIC_INPUT_BYTES, PUBLIC_REFERENCE_BYTES, PUBLIC_FILE_BYTES, validate_staged_bytes)

BASE = Path(__file__).resolve().parent
RESERVED_REFERENCE = {'collector.py', 'collect_mechanical_outputs.py', 'component.cjs', 'guard.cjs', 'tool_turn.cjs',
    'guest_preflight.py', 'guest_guardian.py', 'startup_observation.py', 'controller_checks.py', 'private_export.py',
    'launch-plan.json', 'startup-contract.json', 'review.json', 'guest_progress.py', 'guest_workspace.py', 'case.json', 'hook-policy.json', 'public.txt'}
FORMAL_REFERENCE_PROGRAMS = {'formal_guest.py', 'formal_state.py', 'formal_limits.py', 'formal_relocation.py'}


def compiled_controller_sources(payload, client, *, formal=False):
    """Factories own top-level programs and these exact reserved helper slots."""
    payload = Path(payload)
    sources = list(payload.glob('*.py'))
    if formal and client == 'codex':
        sources.append(payload / 'inputs/serial_capture.py')
    reference = payload / ('inputs/reference' if client == 'codex' else 'data/reference')
    names = {name for name in RESERVED_REFERENCE if name.endswith('.py')}
    if formal:
        names |= FORMAL_REFERENCE_PROGRAMS
    sources.extend(reference / name for name in sorted(names) if (reference / name).is_file())
    return sources


def load_file_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_files(root, *, formal=False, reference=False):
    tree_limit = PUBLIC_REFERENCE_BYTES if formal and reference else PUBLIC_INPUT_BYTES
    file_limit = WORK_BYTES if formal and reference else PUBLIC_FILE_BYTES
    return checked_source_files(root, formal=formal, tree_limit=tree_limit, file_limit=file_limit)


def checked_source_files(root, *, formal, tree_limit, file_limit):
    """Apply the same public-tree restrictions to disk-backed CPU and tmpfs guest inputs."""
    from ...formal_state import MANAGED_WORK_CONTROL_NAMES
    from ...formal_limits import PublicInputSizeError
    total = 0
    files = []
    for path in sorted(Path(root).rglob('*')):
        relative = path.relative_to(root)
        if path.is_symlink():
            raise ValueError('Only ordinary public source trees are supported')
        if not (stat.S_ISREG(path.lstat().st_mode) or stat.S_ISDIR(path.lstat().st_mode)):
            raise ValueError('Special entries are not supported in public input/reference trees')
        if not formal and any(part.startswith('.') for part in relative.parts):
            raise ValueError('Hidden client controls are not supported in declared public input trees')
        if formal and any(part in MANAGED_WORK_CONTROL_NAMES or part in
                {'.benchmark-sandbox', 'auth.json', 'credentials.json'} for part in relative.parts):
            raise ValueError('Native controls and credentials are not public reference data')
        if path.is_file():
            size = path.stat().st_size
            total += size
            if size > file_limit:
                raise PublicInputSizeError('file', size, file_limit)
            if total > tree_limit:
                raise PublicInputSizeError('tree', total, tree_limit)
            files.append(path)
    return files


def package_manifest(root):
    root = Path(root)
    entries = {}
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root).as_posix()
        if path.is_file() and '__pycache__' not in path.parts and relative not in ('package-manifest.json', 'payload/review.json'):
            entries[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {'files': entries, 'bundle_digest': hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()).hexdigest()}


def prepare_hpc(spec_path, output_directory, *, planned_runtime=None, formal_turn=None):
    if formal_turn is not None and not isinstance(formal_turn, dict):
        raise ValueError('Formal guest state requires an explicit Harness-controlled task')
    runtime = runtime_plan(planned_runtime)
    settings = route_settings(runtime['runtime_descriptor'], 'codex')
    task = load_spec(spec_path, account_source=runtime['runtime_descriptor'].get('normal_account_source'),
                     public_ca_source=settings['ssl_cert_file'],
                     max_prompt_bytes=PROMPT_BYTES if formal_turn is not None else 65536)
    route_settings(runtime['runtime_descriptor'], task['client'])
    output = Path(output_directory).resolve()
    if output.exists():
        raise FileExistsError('Prepared output must be new; existing results are never overwritten')
    if not output.parent.is_dir():
        raise ValueError('The trusted parent of the new prepared directory must already exist')
    for name in ('input_directory', 'reference_directory'):
        source = Path(task[name])
        if contains(source, output) or contains(output, source):
            raise ValueError('Prepared output and public source trees must not overlap')
    if contains(output, task['prompt_file']) or contains(output, task['source_spec']):
        raise ValueError('Prepared output cannot contain its source prompt or specification')
    input_files = source_files(task['input_directory'], formal=formal_turn is not None)
    reference_files = source_files(task['reference_directory'], formal=formal_turn is not None, reference=True)
    if formal_turn is not None:
        from .formal_generation import source_inventory
        work_files, work_bytes = source_inventory(formal_turn['work_source'], max_bytes=WORK_BYTES)
        session_bytes = 0
        if formal_turn.get('session_state_source'):
            _, session_bytes = source_inventory(formal_turn['session_state_source'],
                max_bytes=SESSION_BYTES + SESSION_METADATA_BYTES)
        validate_staged_bytes(work=work_bytes, session=session_bytes,
            reference=sum(path.stat().st_size for path in reference_files),
            task=sum(path.stat().st_size for path in input_files), prompt=Path(task['prompt_file']).stat().st_size,
            relocation=sum(path.stat().st_size for path in work_files if path.suffix=='.json'))
    if any(path.relative_to(task['reference_directory']).as_posix() in RESERVED_REFERENCE for path in reference_files):
        raise ValueError('Reference files collide with the fixed trusted helper interface')
    prompt = Path(task['prompt_file']).read_bytes()
    prompt_target = Path(task['input_directory']) / 'PROMPT.md'
    if prompt_target.exists() and prompt_target.read_bytes() != prompt:
        raise ValueError('Input PROMPT.md conflicts with the explicitly selected prompt')
    output.mkdir()
    inputs = output / 'task-input'
    references = output / 'reference-input'
    shutil.copytree(task['input_directory'], inputs)
    shutil.copytree(task['reference_directory'], references)
    (inputs / 'PROMPT.md').write_bytes(prompt)
    selected = budgets(task['timeout_seconds'])
    case_id = 'task-' + hashlib.sha256(task['newremote_run_root'].encode()).hexdigest()[:16]
    job = {'agent_id': 'agent', 'backend': task['client'], 'model': task['model'], 'reasoning_effort': 'low',
           'case_id': case_id, 'task_input': str(inputs), 'reference_directory': str(references),
           'host_work': task['newremote_run_root'] + '/outputs', 'newremote_run_root': task['newremote_run_root'],
           'peer_paths': {}, 'authoring_timeout_seconds': task['timeout_seconds'], 'budgets': selected,
           'planned_runtime': runtime}
    if formal_turn is not None:
        if task['timeout_seconds'] is not None or not isinstance(formal_turn, dict):
            raise ValueError('Formal guest state requires an explicit Harness-controlled task')
        job['formal_turn'] = formal_turn
        if task['client']=='codex':job['reasoning_effort']=formal_turn.get('reasoning_effort')
    factory = load_file_module(BASE / ('_' + task['client']) / 'factory.py', '_maintained_hpc_' + task['client'])
    generated = factory.prepare_bundle(job, output / 'payload', pair_root=BASE, phase='task')
    record = {'schema_version': 1, 'client': task['client'], 'task': task, 'planned_runtime': runtime,
        'payload_directory': 'payload', 'generated': generated, 'budgets': selected,
        'guest_paths': {'input': '/task', 'reference': '/reference', 'workspace': '/work' if task['client'] == 'codex' else '/home/agent/work'},
        'account_source_exclusion_checked': runtime['runtime_descriptor'].get('normal_account_source') is not None,
        'preparation_input_scope': 'Explicit operator-selected public sources; no implicit personal directories',
        'runtime_started': False, 'task_acceptance': 'Caller-owned; no benchmark/CAD success condition'}
    (output / 'prepared.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    # Declared task/reference/work/session trees are data, including preserved
    # failed revisions. Their syntax is not the trusted controller's syntax.
    for path in compiled_controller_sources(output / 'payload', task['client'], formal=formal_turn is not None):
        compile(path.read_text(encoding='utf-8'), str(path), 'exec')
    manifest = package_manifest(output)
    (output / 'package-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return {**record, 'output_directory': str(output), 'bundle_digest': manifest['bundle_digest']}
