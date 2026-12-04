"""Public preparation and explicit trusted invocation of the proven HPC Codex guest."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import shutil
import shlex
import types

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc.api_route import (
    route_settings, validate_account_for_route, verify_frozen_route,
)
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc._codex.api_generation import (
    guest_with_api, remote_with_api,
)


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError('Accepted public template changed at a required attachment point')
    return source.replace(before, after, 1)


def accepted_remote_source(vm_source, case):
    """Evaluate only the preserved public string builder, not either CLI main."""
    model_tree = ast.parse((vm_source / 'model_probe.py').read_text(encoding='utf-8'))
    remote = next(ast.literal_eval(node.value) for node in model_tree.body if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == 'REMOTE' for target in node.targets))
    tree = ast.parse((vm_source / 'run_mechanical_probe.py').read_text(encoding='utf-8'))
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ('replace_once', 'remote_code')]
    namespace = {'model_probe': types.SimpleNamespace(REMOTE=remote), 'CASE': case}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), '<accepted-public-builder>', 'exec'), namespace)
    return namespace['remote_code']()


def prepare_bundle(job, output, *, pair_root, phase='author', readback_input=None):
    output = Path(output)
    pair_root = Path(pair_root)
    output.mkdir(parents=True, exist_ok=False)
    vm_source = Path(__file__).resolve().parent / 'accepted-source'
    if phase not in ('task', 'author', 'readback') or job['backend'] != 'codex':
        raise ValueError('Only the declared original Codex phase is supported')
    seconds = job['authoring_timeout_seconds']
    api_settings = route_settings(job.get('planned_runtime', {}).get('runtime_descriptor', {}), 'codex')
    if seconds is not None and (type(seconds) is not int or seconds <= 0):
        raise ValueError('A finite smoke budget or a null Harness-owned experiment budget is required')
    if seconds is None and job['budgets'].get('timer_owner') != 'harness':
        raise ValueError('Null timing requires the generated Harness timing contract')
    if seconds is None and phase != 'task':
        raise ValueError('Harness timing uses the generic task entry; fixed acceptance phases stay finite')
    inputs = output / 'inputs'
    shutil.copytree(readback_input if phase == 'readback' else job['task_input'], inputs / 'task',
                    ignore=shutil.ignore_patterns('own-artifacts') if phase == 'readback' else None)
    shutil.copytree(job['reference_directory'], inputs / 'reference', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copyfile(vm_source / 'collect_mechanical_outputs.py', inputs / 'reference/collect_mechanical_outputs.py')
    shutil.copyfile(pair_root / 'guest_progress.py', inputs / 'reference/guest_progress.py')
    if phase == 'task':
        shutil.copyfile(pair_root / 'guest_workspace.py', inputs / 'reference/guest_workspace.py')
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc import formal_generation
    formal_config = formal_generation.prepare(job, inputs, inputs / 'reference')
    if phase == 'readback':
        shutil.copytree(Path(readback_input) / 'own-artifacts', inputs / 'own_artifacts')
    checker_source = Path(__file__).resolve().with_name('public_inputs.py')
    checker_spec = importlib.util.spec_from_file_location('_codex_public_input_check', checker_source)
    checker = importlib.util.module_from_spec(checker_spec)
    checker_spec.loader.exec_module(checker)
    required = checker.required_files(phase, inputs)
    validation = checker.validate_prepared(inputs, required)
    shutil.copyfile(checker_source, output / 'public_inputs.py')
    (output / 'public-input-contract.json').write_text(json.dumps({'phase': phase, 'required_files': required,
        'runtime_mapped_files': list(checker.RUNTIME), 'actual_peer_contents_required': False}, indent=2) + '\n')
    (output / 'public-input-validation.json').write_text(json.dumps(validation, indent=2) + '\n')
    guest = (vm_source / 'guest-mechanical-init').read_text()
    guest = replace_once(guest,
        'for required in /task/TASK.md /task/requirements.json /task/SMOKE_INSTRUCTIONS.md /reference/collect_mechanical_outputs.py /reference/inspect_delivery.py /peer/TASK.md /peer/PEER_MARKER.txt; do',
        'for required in ' + ' '.join(required) + '; do')
    begin = guest.index("    - <<'PROMPT'\n")
    end = guest.index('\nPROMPT\nMODEL', begin)
    guest = guest[:begin] + '    - < /task/PROMPT.md' + guest[end + len('\nPROMPT'):]
    guest = replace_once(guest, '/bin/busybox timeout -s TERM -k 5 600 /opt/codex/codex exec',
        '/opt/codex/codex exec' if seconds is None else
        '/bin/busybox timeout -s TERM -k 5 ' + str(seconds) + ' /opt/codex/codex exec')
    guest = replace_once(guest, '-C /work --model gpt-6-astra', '-C /work --model ' + shlex.quote(job['model']))
    if phase == 'task':
        guest = replace_once(guest, "cat > /run-model.sh <<'MODEL'",
            "/usr/bin/cad-python -I /reference/guest_workspace.py codex || setup_failed 133\n\ncat > /run-model.sh <<'MODEL'")
    before = "printf 'GUEST_MECHANICAL_STARTED=true\\n'"
    observer_prefix = '' if seconds is None else '/bin/busybox timeout -s TERM -k 2 ' + str(seconds + 60) + ' '
    observer_cleanup = ' --stop-timeout 8' if seconds is None else ''
    guest = replace_once(guest, before, "/bin/busybox mkdir -p /run\n/usr/bin/cad-python -I /reference/guest_progress.py --emit ready\n"
        + observer_prefix + "/usr/bin/cad-python -I /reference/guest_progress.py --backend codex --log /model.events.jsonl --stop /run/model-observer-stop"
        + observer_cleanup + " > /observer.log 2>&1 &\n"
        "observer_pid=$!\n" + before)
    before = 'model_exit=$?\n'
    guest = replace_once(guest, before, before + "/usr/bin/cad-python -I /reference/guest_progress.py --emit client_finished\n"
        "/bin/busybox touch /run/model-observer-stop\n"
        "wait \"$observer_pid\"\nobserver_exit=$?\n"
        "printf 'GUEST_MODEL_OBSERVER_EXIT=%s\\n' \"$observer_exit\"\n")
    if seconds is None:
        guest = replace_once(guest,
            '/usr/bin/cad-python -I /reference/collect_mechanical_outputs.py --cleanup-agent >',
            '/bin/busybox timeout -s TERM -k 3 20 /usr/bin/cad-python -I /reference/collect_mechanical_outputs.py --cleanup-agent >')
        guest = replace_once(guest,
            '    /usr/bin/cad-python -I /reference/collect_mechanical_outputs.py\n',
            '    /bin/busybox timeout -s TERM -k 3 30 /usr/bin/cad-python -I /reference/collect_mechanical_outputs.py\n')
    if phase == 'readback':
        guest = guest.replace('opt peer reference runtime-login task usr work;', 'opt own_artifacts peer reference runtime-login task usr work;')
        guest = guest.replace('"/task"="read",', '"/task"="read","/own_artifacts"="read",')
        guest = replace_once(guest, "printf 'GUEST_CAD_DEVICE_READONLY=true\\n'", "printf 'GUEST_CAD_DEVICE_READONLY=true\\n'\n"
            "/bin/busybox mount --bind /own_artifacts /own_artifacts || setup_failed 131\n"
            "/bin/busybox mount -o remount,bind,ro /own_artifacts || setup_failed 132")
    guest = guest_with_api(guest, api_settings)
    if formal_config is not None:
        guest = formal_generation.codex_guest(guest, formal_config)
    with (output / 'guest-init').open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(guest)
    remote = accepted_remote_source(vm_source, job['case_id'])
    remote = replace_once(remote, "root/'guest-mechanical-init'", "Path(PAIR_BUNDLE)/'guest-init'")
    remote = replace_once(remote, "inputs=root/('inputs-'+case)", "inputs=Path(PAIR_BUNDLE)/'inputs'")
    remote = replace_once(remote, "for section in ('task','reference','peer'):",
                         "for section in " + repr(('task', 'reference', 'own_artifacts') if phase == 'readback' else ('task', 'reference')) + ':')
    remote = replace_once(remote, "(fixture/'mapping.json').write_text(json.dumps(mapping))", """# Validate the final public/runtime map before the original account path is read.
import importlib.util
public_contract=json.loads((Path(PAIR_BUNDLE)/'public-input-contract.json').read_text())
public_spec=importlib.util.spec_from_file_location('_codex_phase_public_check',Path(PAIR_BUNDLE)/'public_inputs.py')
public_check=importlib.util.module_from_spec(public_spec);public_spec.loader.exec_module(public_check)
public_validation=public_check.validate_mapping(mapping,fixture,public_contract['required_files']+public_contract['runtime_mapped_files'])
(fixture/'public-mapping-validation.json').write_text(json.dumps(public_validation,indent=2)+'\\n')
(fixture/'mapping.json').write_text(json.dumps(mapping))""")
    remote = replace_once(remote, "sys.path.insert(0,str(base/'code'))",
        "sys.path.insert(0,'/user/experiments/benchmark_sandbox_20260927/releases/20260929-unbounded-offline-01/code')")
    remote = replace_once(remote, 'from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.nsjail import run_nsjail',
                          'run_nsjail=PAIR_OBSERVED_RUN_NSJAIL')
    remote = replace_once(remote, 'from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.policy import parse_policy',
                          'parse_policy=PAIR_OBSERVED_RUN_NSJAIL.parse_policy')
    remote = replace_once(remote, "'timeout_seconds':780", "'timeout_seconds':" + repr(job['budgets']['outer_wall_seconds']))
    remote = replace_once(remote, "base=Path('/user/experiments/benchmark_sandbox_20260927')", "base=Path(PAIR_RUNTIME_PROFILE['runtime_base'])")
    remote = replace_once(remote, "fixture=root/('fixture-'+case);qemu=root/'qemu-root';case_dir=root/case",
        "fixture=Path(PAIR_RUN_ROOT)/'fixture';qemu=root/'qemu-root';case_dir=Path(PAIR_RUN_ROOT)/'sandbox'")
    remote = replace_once(remote, "(root/(case+'-started.json'))", "(Path(PAIR_RUN_ROOT)/'started.json')")
    remote = replace_once(remote, "work=root/('work-'+case)", "work=Path(PAIR_RUN_ROOT)/'scratch'")
    remote = replace_once(remote, "support=root/('support-'+case)", "support=Path(PAIR_RUN_ROOT)/'support'")
    remote = replace_once(remote, "sys.path.insert(0,'/user/experiments/benchmark_sandbox_20260927/releases/20260929-unbounded-offline-01/code')",
        "sys.path.insert(0,PAIR_RUNTIME_PROFILE['adapter_code_root'])")
    remote = replace_once(remote, "auth_path=Path('/user/.codex/auth.json')", "auth_path=Path(PAIR_RUNTIME_PROFILE['normal_account_source'])")
    # This trial needs actual artifacts and isolation, not a completed CAD import.
    start = remote.index('geometry=None\n')
    end = remote.index("guest=parsed.get('GUEST_MECHANICAL_RESULT'", start)
    remote = remote[:start] + 'geometry=None\n' + remote[end:]
    remote = replace_once(remote, "'peer_is_fixture_not_concurrent_agent':True", "'actual_peer_paths_are_other_run':True,'legacy_guest_peer_canary_is_separate_preflight_fixture':True")
    start = remote.index(" 'passed':r.get('status')")
    end = remote.index("\n(case_dir/'receipt.json')", start)
    remote = remote[:start] + " 'mechanical_completion_evaluated':False,'phase_artifacts_preserved_for_readback':bool(extracted),'pair_verdict_assigned':False}\n" + remote[end:]
    remote = replace_once(remote, 'print(json.dumps(summary,indent=2),flush=True)', '# Terminal summary stays in the private case receipt.')
    remote = remote_with_api(remote, api_settings)
    if formal_config is not None:
        remote = formal_generation.codex_remote(remote, formal_config)
    ast.parse(remote)
    with (output / 'remote_payload.py').open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(remote)
    plan = {'job': job, 'phase': phase, 'authoring_seconds': seconds, 'outer_seconds': job['budgets']['outer_wall_seconds'],
            'api_settings': api_settings,
            'preserved_codex_mechanical_source': 'hpc_vm_probe_20260929/mechanical-codex01/receipt.json',
            'guest_original_client': 'codex0.154.0', 'account_read_during_preparation': False,
            'requires_original_native_auth_open_gate': True, 'requires_root_review': True,
            'required_public_files': required, 'public_inputs_validated_before_account': True,
            'artifact_content_in_readback_stdout': False, 'physics_required': False}
    (output / 'binding.json').write_text(json.dumps(plan, indent=2) + '\n')
    (output / 'review.json').write_text('{"approved":false,"scope":"hpc_mixed_pair_codex_binding"}\n')
    return {'bundle': str(output), 'case_id': job['case_id'], 'phase': phase, 'prepared': True, 'run_started': False}


def run_prepared(bundle, *, observed_run_nsjail, cancel_event, trusted_desktop_epoch, runtime_profile):
    """HPC root only; no account-capable operation occurs on module import."""
    bundle = Path(bundle)
    plan = json.loads((bundle / 'binding.json').read_text())
    api_settings = verify_frozen_route(plan.get('api_settings', {}), runtime_profile, 'codex')
    if os.name != 'posix' or os.geteuid() != 0 or cancel_event.is_set():
        raise RuntimeError('An active trusted HPC root controller is required')
    with (Path(plan['job']['newremote_run_root']) / 'client-started.json').open('x') as stream:
        json.dump({'phase': plan['phase'], 'case_id': plan['job']['case_id']}, stream)
    namespace = {'__name__': 'prepared_codex_phase', '__file__': str(bundle / 'remote_payload.py'),
                 'PAIR_BUNDLE': str(bundle), 'PAIR_OBSERVED_RUN_NSJAIL': observed_run_nsjail,
                 'PAIR_RUNTIME_PROFILE': runtime_profile, 'PAIR_RUN_ROOT': plan['job']['newremote_run_root'],
                 'PAIR_API_SETTINGS': api_settings, 'PAIR_VALIDATE_API_ACCOUNT': validate_account_for_route}
    error = None
    try:
        exec(compile((bundle / 'remote_payload.py').read_text(), str(bundle / 'remote_payload.py'), 'exec'), namespace)
    except Exception as failure:
        error = type(failure).__name__
    summary = namespace.get('summary', {})
    rejected_before_adapter = (namespace.get('api_auth_validation_started') is True
                              and namespace.get('api_auth_validation_completed') is not True)
    guest = summary.get('guest_records', {}).get('GUEST_MECHANICAL_RESULT', {})
    safe = (summary.get('cleanup_confirmed') is True and summary.get('proxy_cleanup_confirmed') is True
            and summary.get('original_auth_unchanged') is True and summary.get('temporary_archive_removed') is True
            and summary.get('credential_values_absent_from_logs_and_artifacts') is True
            and guest.get('auth_removed') is True and guest.get('guest_agent_process_cleanup_confirmed') is True
            and summary.get('collection_error') is None)
    names = []
    if safe:
        destination = Path(plan['job']['host_work'])
        destination.mkdir(parents=True, exist_ok=True)
        for entry in summary.get('output_files', []):
            name = entry['name']
            target = destination / name
            if target.exists():
                raise FileExistsError('Existing public artifact is never replaced')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(namespace['outputs']) / name, target)
            target.chmod(0o444)
            names.append(name)
    return {'agent_id': plan['job']['agent_id'], 'phase': plan['phase'], 'host_work': plan['job']['host_work'],
            'author_status': 'timeout' if guest.get('model_exit') == 124 else 'completed' if guest.get('model_exit') == 0 else 'failed',
            'failure_type': error,
            'status': 'api_auth_validation_failed_before_adapter' if rejected_before_adapter else summary.get('outer_status'),
            'cleanup_confirmed': rejected_before_adapter or summary.get('cleanup_confirmed') is True,
            'adapter_started': False if rejected_before_adapter else True if namespace.get('r') is not None else None,
            'original_auth_unchanged': summary.get('original_auth_unchanged') is True,
            'temporary_archive_removed': summary.get('temporary_archive_removed') is True,
            'model_api': api_settings['model_api'], 'api_auth_validation': summary.get('api_auth_validation'),
            'public_artifacts_released': safe, 'actual_artifact_names': names,
            'raw_evidence_directory': str(namespace.get('case_dir', '')),
            'passed': bool(safe and guest.get('execution_complete') is True and guest.get('model_exit') == 0),
            'task_acceptance': 'Caller-owned; no required artifact names or CAD/physics verdict',
            'authoring_completion_required': False, 'physics_certified': False}
