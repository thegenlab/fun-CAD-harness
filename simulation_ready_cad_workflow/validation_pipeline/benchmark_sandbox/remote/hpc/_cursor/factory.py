"""Prepare a fresh reviewed-flow Cursor phase. Import and preparation use public files only."""
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import sys
import types

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc._cursor import harness_timing

BASE = Path(__file__).resolve().parent


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Accepted source anchor changed: ' + old[:100])
    return text.replace(old, new, 1)


def _copy_public_tree(source, destination, *, formal=False, reference=False):
    source = Path(source)
    destination.mkdir(parents=True, exist_ok=False)
    if formal:
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc.prepare import source_files
        for path in source_files(source, formal=True, reference=reference):
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        return
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise ValueError('Prepared public inputs must be ordinary files/directories')
        if path.is_file():
            relative = path.relative_to(source)
            if '__pycache__' in relative.parts or any(part.startswith('.') for part in relative.parts):
                continue
            if path.stat().st_size > 16777216:
                raise ValueError('Prepared public file exceeds 16 MiB')
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


def prepare_bundle(job, output, *, pair_root, phase='author', readback_input=None):
    if job.get('backend') != 'cursor' or phase not in ('task', 'author', 'readback'):
        raise ValueError('This concrete factory supports the declared Cursor agent_b phases only')
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{1,90}', job.get('case_id', '')):
        raise ValueError('A fresh explicit case_id is required')
    seconds = job.get('authoring_timeout_seconds')
    if seconds is not None and (type(seconds) is not int or seconds <= 0):
        raise ValueError('A finite smoke budget or a null Harness-owned experiment budget is required')
    if seconds is None and job['budgets'].get('timer_owner') != 'harness':
        raise ValueError('Null timing requires the generated Harness timing contract')
    if seconds is None and phase != 'task':
        raise ValueError('Harness timing uses the generic task entry; fixed acceptance phases stay finite')
    if (phase == 'readback') != (readback_input is not None):
        raise ValueError('Readback requires its prepared actual-artifact inputs')
    pair_root = Path(pair_root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    baseline = BASE / 'baseline'
    originals = {p.name: p.read_text(encoding='utf-8') for p in baseline.iterdir() if p.is_file()}
    current = dict(originals)
    _copy_public_tree(job['reference_directory'], output / 'data/reference',
        formal=job.get('formal_turn') is not None, reference=True)
    _copy_public_tree(job['task_input'], output / 'data/task', formal=job.get('formal_turn') is not None)
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc import formal_generation
    formal_config = formal_generation.prepare(job, output, output / 'data/reference')
    prompt = (Path(job['task_input']) / 'PROMPT.md').read_bytes()
    plan = json.loads(originals['launch-plan.json'])
    plan.update(case=job['case_id'], status='prepared_not_executed')
    plan['limits'].update(job['budgets'])
    plan['client']['model'] = job['model']
    plan['resources']['outer_backend'] = job['planned_runtime']['outer_backend']
    plan['resources']['runtime_descriptor'] = job['planned_runtime']['runtime_descriptor']
    plan['newremote_run_root'] = job['newremote_run_root']
    if formal_config is not None:
        plan['formal_turn'] = formal_config
    plan['pair'] = {'scope': 'hpc_cursor_pair_phase', 'agent_id': job['agent_id'], 'phase': phase,
                    'host_work': job['host_work'], 'peer_paths': job['peer_paths'],
                    'input_source': 'data/task', 'reference_source': 'data/reference',
                    'own_artifacts_source': None, 'readback_request': None}
    plan['exact_shell_command'] = None if phase in ('task', 'author') else '/usr/bin/cad-python /reference/readback.py'
    if phase == 'readback':
        request = json.loads((Path(readback_input) / 'readback.json').read_text())
        if request.get('agent') != job['agent_id'] or request.get('peer_files_copied_into_guest') is not False:
            raise ValueError('Readback input does not belong to this declared agent')
        _copy_public_tree(Path(readback_input) / 'own-artifacts', output / 'data/own-artifacts')
        if sum(p.stat().st_size for p in (output / 'data/own-artifacts').rglob('*') if p.is_file()) > 16777216:
            raise ValueError('Own-artifact snapshot exceeds the bounded input total')
        shutil.copyfile(Path(readback_input) / 'readback.json', output / 'data/task/readback.json')
        prompt = (Path(readback_input) / 'PROMPT.md').read_bytes()
        plan['pair'].update(own_artifacts_source='data/own-artifacts', readback_request=request)
    (output / 'PROMPT.txt').write_bytes(prompt)
    current['launch-plan.json'] = json.dumps(plan, indent=2) + '\n'
    current['phase_evidence.py'] = (BASE / 'phase_evidence.py').read_text()
    current['guest_progress.py'] = (pair_root / 'guest_progress.py').read_text()
    if phase == 'task':
        current['guest_workspace.py'] = (pair_root / 'guest_workspace.py').read_text()
    current['__init__.py'] = '"""Private prepared Cursor phase package; no import-time execution."""\n'
    # General original Shell stays native; all non-Shell tools remain denied by the immutable enterprise hook.
    current['guard.cjs'] = replace_once(current['guard.cjs'],
        "const admitted=tool==='Shell'&&command?.trim()===policy.command;",
        "const admitted=tool==='Shell';")
    current['guard.cjs'] = replace_once(current['guard.cjs'],
        'exact_command_match:admitted,input_keys:',
        'admitted,exact_command_match:command?.trim()===policy.command,input_keys:')
    # Retain original policy/account requirements; change only this public case scope.
    current['controller_checks.py'] = replace_once(current['controller_checks.py'],
        "plan.get('case') != 'cursor-tiny-toolturn02'", "plan.get('pair', {}).get('scope') != 'hpc_cursor_pair_phase'")
    current['controller_checks.py'] = replace_once(current['controller_checks.py'],
        " or plan['resources'].get('adapter_code_root') != '/user/experiments/benchmark_sandbox_20260927/releases/20260929-unbounded-offline-01/code'", "")
    current['controller_checks.py'] = replace_once(current['controller_checks.py'],
        "    if contract.get('client_version')", "    if plan['resources'].get('outer_backend') not in ('hpc_nsjail_guest', 'cpu_srt_guest') or not isinstance(plan['resources'].get('runtime_descriptor'), dict) or not plan['resources']['runtime_descriptor']:\n        raise RuntimeError('Unsupported outer backend or missing trusted runtime descriptor')\n    if contract.get('client_version')")
    current['controller_checks.py'] = current['controller_checks.py'].replace("'one_original_cursor_tiny_tool_turn'", "'hpc_cursor_pair_phase'")
    current['controller_checks.py'] = replace_once(current['controller_checks.py'],
        'for path in sorted(directory.iterdir()):', 'for path in sorted(directory.rglob("*")):')
    current['controller_checks.py'] = replace_once(current['controller_checks.py'],
        "if path.is_file() and path.name not in", "if path.is_file() and '__pycache__' not in path.parts and path.name not in")
    current['controller_checks.py'] = replace_once(current['controller_checks.py'],
        'files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()',
        'files[path.relative_to(directory).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()')
    # Public task/reference packaging and actual same-UID peer positive control; no peer bytes enter the guest.
    stage = current['stage_public.py']
    stage = replace_once(stage, "'launch-plan.json','startup-contract.json','review.json'):",
        "'launch-plan.json','startup-contract.json','review.json','guest_progress.py'):")
    if phase == 'task':
        stage = replace_once(stage, "'review.json','guest_progress.py'):", "'review.json','guest_progress.py','guest_workspace.py'):")
    stage = replace_once(stage, "support['/task/PROMPT.txt']=bundle/'PROMPT.txt'", """support['/task/PROMPT.txt']=bundle/'PROMPT.txt'
    for source_key,target_root in [('reference_source','/reference'),('input_source','/task'),('own_artifacts_source','/own_artifacts')]:
        relative=plan['pair'].get(source_key)
        if relative is None:continue
        source=bundle/relative
        for path in source.rglob('*'):
            if path.is_file():
                target=target_root+'/'+path.relative_to(source).as_posix()
                if target in support:raise ValueError('Public task collides with trusted support')
                support[target]=path
""")
    if phase != 'task':
        old_peer = "peer=Path('/tmp')/('cadharness-'+case+'-peer');peer.mkdir();peer_file=peer/'TASK.txt';peer_file.write_text('SYNTHETIC_PEER_TASK\\n');peer_file.chmod(0o644);peer.chmod(0o755)"
        stage = replace_once(stage, old_peer, "peer_file=Path(plan['pair']['peer_paths']['task'])")
        stage = replace_once(stage,
            "'from pathlib import Path;import sys;assert Path(sys.argv[1]).read_text()==\"SYNTHETIC_PEER_TASK\\\\n\"'",
            "'from pathlib import Path;import sys;assert len(Path(sys.argv[1]).read_bytes())>0'")
    stage = replace_once(stage, "'command':plan['exact_shell_command']", "'command':'/opt/cursor/node /reference/tool_turn.cjs'")
    stage = replace_once(stage, "support['/task/peer-paths.json']=json.dumps({'synthetic_peer':str(peer_file),'host_same_uid_positive_control':True,'copied_into_guest':False}).encode()",
        "support.setdefault('/task/peer-paths.json',json.dumps({'peer_task':str(peer_file),'host_same_uid_positive_control':True,'copied_into_guest':False}).encode())")
    stage = replace_once(stage, "shutil.copyfile(root/'fixture/build_initramfs.py',fixture/'build_initramfs.py')",
        "shutil.copyfile(base/'vm_probe_20260929/fixture/build_initramfs.py',fixture/'build_initramfs.py')")
    current['stage_public.py'] = stage
    init = current['guest-init']
    init = replace_once(init, 'net opt reference runtime-login task usr;', 'net opt own_artifacts reference runtime-login task usr;')
    init = replace_once(init, '/bin/busybox mkdir -p /run/cursor-private', '/bin/busybox mkdir -p /run/cursor-private /own_artifacts')
    init = replace_once(init, 'basename dirname realpath ls stat', 'basename dirname realpath ls mkdir stat')
    init = init.replace('"/reference","/task","/user', '"/reference","/task","/own_artifacts","/user')
    init = init.replace('"/reference","/task","/etc/cursor"', '"/reference","/task","/own_artifacts","/etc/cursor"')
    init = replace_once(init, 'seal /task\n', 'seal /task\nseal /own_artifacts\n')
    init = replace_once(init, '/usr/bin/cad-python -I /reference/private_export.py',
        '/usr/bin/cad-python -I /reference/collector.py\nordinary_export_exit=$?\n/usr/bin/cad-python -I /reference/private_export.py')
    if phase == 'task':
        init = replace_once(init, '    /usr/bin/cad-python /reference/guest_guardian.py >',
            '    /usr/bin/cad-python -I /reference/guest_workspace.py cursor || failed 133\n    /usr/bin/cad-python /reference/guest_guardian.py >')
    if seconds is None:
        init = harness_timing.guest_init(init, job['budgets']['cleanup_export_seconds'])
    current['guest-init'] = init
    current['guest_preflight.py'] = replace_once(current['guest_preflight.py'],
        "control_paths = ['/reference', '/task',", "control_paths = ['/own_artifacts', '/reference', '/task',")
    guardian = current['guest_guardian.py'].replace("'one_original_cursor_tiny_tool_turn'", "'hpc_cursor_pair_phase'")
    guardian = replace_once(guardian, 'from controller_checks import validate_public_plan',
        'from controller_checks import validate_public_plan\nfrom guest_progress import emit as emit_progress')
    guardian = replace_once(guardian, 'process = None\n', 'process = None\n    progress = None\n')
    guardian = replace_once(guardian, '        install_auth_view()\n', """        install_auth_view()
        progress = subprocess.Popen(['/usr/bin/cad-python', '-I', '/reference/guest_progress.py', '--backend', 'cursor',
            '--log', str(PRIVATE / 'client.stdout.log'), '--stop', str(PRIVATE / 'observer.stop')],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
""")
    guardian = replace_once(guardian, 'summary["auth_removed_before_eof"] = True',
        'summary["auth_removed_before_eof"] = True\n                        emit_progress("ready")')
    guardian = replace_once(guardian, 'summary["prompt_eof_released"] = True',
        'summary["prompt_eof_released"] = True\n                            emit_progress("prompt_released")')
    guardian = replace_once(guardian, 'key.data.write(data)\n', 'key.data.write(data)\n                    key.data.flush()\n')
    guardian = replace_once(guardian, "summary['client_returncode'] = process.poll() if process is not None else None", """summary['client_returncode'] = process.poll() if process is not None else None
        emit_progress('client_finished')
        if progress is not None:
            (PRIVATE / 'observer.stop').touch()
            try:
                summary['progress_observer_returncode'] = progress.wait(timeout=8)
            except subprocess.TimeoutExpired:
                progress.terminate()
                try: progress.wait(timeout=2)
                except subprocess.TimeoutExpired: progress.kill(); progress.wait(timeout=2)
                summary['progress_observer_returncode'] = progress.returncode
                summary['progress_observer_stopped_early'] = True
                emit_progress('observation_error')
""")
    if seconds is None:
        guardian = harness_timing.guardian(guardian)
        current['controller_checks.py'] = harness_timing.controller_checks(current['controller_checks.py'])
        current['phase_evidence.py'] = harness_timing.phase_evidence(current['phase_evidence.py'])
    current['guest_guardian.py'] = guardian
    # The trusted caller supplies cancellation and the already reviewed observed adapter. No library signal handlers.
    remote = current['remote_controller.py']
    for module in ('controller_checks', 'host_evidence', 'stage_public', 'public_setup'):
        remote = remote.replace('from ' + module + ' import ', 'from .' + module + ' import ')
    remote = replace_once(remote, 'from .stage_public import stage_public',
        'from .stage_public import stage_public\nfrom .phase_evidence import decode_artifacts, inspect_phase, publish_artifacts, export_phase')
    remote = replace_once(remote, 'def main():', 'def run_prepared(*, observed_run_nsjail, cancel_event, trusted_desktop_epoch):')
    remote = replace_once(remote, "    if len(sys.argv) != 2:\n        raise ValueError('Trusted desktop UTC epoch is required')\n    trusted_desktop = float(sys.argv[1])",
        '    trusted_desktop = float(trusted_desktop_epoch)')
    remote = replace_once(remote, "    if case != 'cursor-tiny-toolturn02':\n        raise PublicSetupError('PREPARED_CASE_MISMATCH')\n", '')
    remote = replace_once(remote, "    cancel = threading.Event()\n    previous = {sig: signal.signal(sig, lambda _s, _f: cancel.set()) for sig in (signal.SIGTERM, signal.SIGINT)}",
        '    cancel = cancel_event\n    run_nsjail = observed_run_nsjail')
    remote = replace_once(remote, '        for sig, handler in previous.items():\n            signal.signal(sig, handler)\n', '')
    remote = replace_once(remote, "        files = decode_private(stdout, out / 'private-guest-evidence')",
        "        files = decode_private(stdout, out / 'private-guest-evidence')\n        files.update(decode_artifacts(stdout))")
    remote = replace_once(remote, "turn = inspect_turn(files, plan['exact_shell_command']) if files else {'guest_candidate_passed': False}",
        "turn = inspect_phase(files, plan) if files else {'guest_candidate_passed': False}")
    remote = replace_once(remote, 'release = bool(cleanup and guest_clean and original_same is True and not archive.exists() and export_error is None)',
        'release = bool(cleanup and guest_clean and original_same is True and not archive.exists() and export_error is None and known_absent)')
    remote = replace_once(remote, '    public_files = []\n', '    public_files = []\n    actual_artifact_names = []\n')
    remote = replace_once(remote, "        public_files = export_sanitized(files, out / 'public', values)",
        "        public_files = export_phase(files, out / 'public', values, export_sanitized)\n        actual_artifact_names = publish_artifacts(out / 'public', plan['pair']['host_work'], public_files)")
    remote = replace_once(remote, "'scope': 'One original Cursor ordinary tool turn; no benchmark or physics certification'",
        "'scope': 'Original Cursor bounded author or artifact readback phase; no mechanical completion criterion'")
    remote = replace_once(remote, "'public_export_released': release, 'public_export_files': public_files, 'export_error_type': export_error,",
        "'public_export_released': release, 'public_export_files': public_files, 'export_error_type': export_error,\n        'public_artifacts_released': release, 'actual_artifact_names': actual_artifact_names, 'host_work': plan['pair']['host_work'],\n        'author_status': turn.get('author_status','failed'), 'phase': plan['pair']['phase'],\n        'private_evidence_path': str(out / 'private-guest-evidence'), 'sanitized_evidence_path': str(out / 'public'),\n        'observer_status': {k:turn.get('guest_summary',{}).get(k) for k in ('progress_observer_returncode','progress_observer_stopped_early')},")
    remote = replace_once(remote, '    print(json.dumps(receipt), flush=True)', '    return receipt')
    remote = remote[:remote.index("\n\nif __name__ == '__main__':")] + "\n\nif __name__ == '__main__':\n    raise SystemExit('Use the reviewed pair controller; direct launch is disabled')\n"
    remote = replace_once(remote, 'def run_prepared(*, observed_run_nsjail, cancel_event, trusted_desktop_epoch):',
        'def run_prepared(*, observed_run_nsjail, cancel_event, trusted_desktop_epoch, runtime_profile):')
    remote = replace_once(remote, "    base = Path('/user/experiments/benchmark_sandbox_20260927')", "    base = Path(runtime_profile['runtime_base'])")
    remote = replace_once(remote, "    root = base / 'vm_probe_20260929'\n    qemu = root / 'qemu-root'",
        "    root = Path(plan['newremote_run_root'])\n    qemu = base / 'vm_probe_20260929/qemu-root'")
    remote = replace_once(remote, "    code, package = verify_adapter_release(plan, json.loads((source / 'adapter-release.json').read_text()))",
        "    pins = json.loads((source / 'adapter-release.json').read_text())\n    pins['code_root'] = runtime_profile['adapter_code_root']\n    plan['resources']['adapter_code_root'] = runtime_profile['adapter_code_root']\n    plan['resources']['cursor_image'] = str(base / 'vm_probe_20260929/runtime-images/cursor-public-r01.squashfs')\n    plan['resources']['cad_image'] = str(base / 'vm_probe_20260929/cad-image-public-r01/cad.squashfs')\n    code, package = verify_adapter_release(plan, pins)")
    remote = replace_once(remote, "auth_path = Path(plan['authentication']['normal_original_source'])", "auth_path = Path(runtime_profile['normal_account_source'])")
    remote = replace_once(remote, '    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.policy import parse_policy',
        '    parse_policy = observed_run_nsjail.parse_policy')
    remote = replace_once(remote, '    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.nsjail import run_nsjail, _proxy_descendants',
        '    run_nsjail = observed_run_nsjail.original_adapter\n    _proxy_descendants = observed_run_nsjail.proxy_descendants')
    if seconds is None:
        remote = replace_once(remote, "    pins = json.loads((source / 'adapter-release.json').read_text())",
            "    pins = json.loads(Path(runtime_profile['adapter_release_manifest']).read_text())")
    current['remote_controller.py'] = remote
    if formal_config is not None:
        current = formal_generation.cursor_sources(current, formal_config)
    diffs = []
    for name, text in current.items():
        with (output / name).open('w', encoding='utf-8', newline='\n') as stream:
            stream.write(text)
        if name in originals and text != originals[name]:
            diffs.extend(difflib.unified_diff(originals[name].splitlines(True), text.splitlines(True), fromfile='accepted-prep03/' + name, tofile='prepared-pair/' + name))
    (output / 'source-delta.patch').write_text(''.join(diffs), encoding='utf-8')
    (output / 'review.json').write_text(json.dumps({'approved': False, 'scope': 'hpc_cursor_pair_phase', 'reviewer': None, 'bundle_digest': None}, indent=2))
    for name, text in current.items():
        if name.endswith('.py'):
            compile(text, str(output / name), 'exec')
    checks_spec = importlib.util.spec_from_file_location('_public_cursor_manifest', output / 'controller_checks.py')
    checks = importlib.util.module_from_spec(checks_spec)
    checks_spec.loader.exec_module(checks)
    source_manifest = checks.bundle_manifest(output)
    (output / 'source-manifest.json').write_text(json.dumps(source_manifest, indent=2) + '\n')
    return {'bundle': str(output), 'case_id': job['case_id'], 'phase': phase, 'launch_enabled': False,
            'bundle_digest': source_manifest['bundle_digest'],
            'accounts_accessed': False, 'vms_started': False, 'models_started': False,
            'job_interface': 'run_prepared(bundle, observed_run_nsjail, cancel_event, trusted_desktop_epoch)'}


def run_prepared(bundle, *, observed_run_nsjail, cancel_event, trusted_desktop_epoch, runtime_profile):
    """Called only by the root-reviewed host coordinator; generated review must match first."""
    bundle = Path(bundle).resolve(strict=True)
    name = '_prepared_cursor_' + hashlib.sha256(str(bundle).encode()).hexdigest()[:16]
    if name in sys.modules:
        raise RuntimeError('A prepared phase cannot be imported or launched twice')
    package = types.ModuleType(name)
    package.__path__ = [str(bundle)]
    sys.modules[name] = package
    spec = importlib.util.spec_from_file_location(name + '.remote_controller', bundle / 'remote_controller.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.run_prepared(observed_run_nsjail=observed_run_nsjail, cancel_event=cancel_event,
                               trusted_desktop_epoch=trusted_desktop_epoch, runtime_profile=runtime_profile)
