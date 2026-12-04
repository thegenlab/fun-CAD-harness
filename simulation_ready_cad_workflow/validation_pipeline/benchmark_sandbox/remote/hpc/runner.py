"""Explicit trusted HPC execution of one fresh prepared original-client package."""
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time

from .prepare import BASE, load_file_module, package_manifest
from .spec import contains, exclude_account
from .api_route import route_settings, validate_public_ca_file, verify_frozen_route
from .timing import guest_startup_guard, require_harness_control

PROFILE_FIELDS = {'schema_version', 'backend', 'runtime_base', 'adapter_code_root', 'normal_account_source'}
OPTIONAL_PROFILE_FIELDS = {'model_api', 'ssl_cert_file', 'adapter_release_manifest'}


def load_runtime_profile(path):
    path = Path(path).resolve(strict=True)
    profile = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(profile, dict) or not PROFILE_FIELDS <= set(profile)
            or set(profile) - PROFILE_FIELDS - OPTIONAL_PROFILE_FIELDS
            or type(profile.get('schema_version')) is not int or profile.get('schema_version') != 1 or profile.get('backend') != 'hpc_nsjail_guest'):
        raise ValueError('Explicit version1 hpc_nsjail_guest runtime profile fields are required')
    for field in ('runtime_base', 'adapter_code_root', 'normal_account_source'):
        value = profile[field]
        if not isinstance(value, str) or not value.startswith('/') or Path(value).is_symlink():
            raise ValueError('Runtime paths must be explicit ordinary absolute Linux paths')
        profile[field] = str(Path(value).resolve(strict=True))
    if not Path(profile['runtime_base']).is_dir() or not Path(profile['adapter_code_root']).is_dir():
        raise ValueError('The installed public runtime directories are absent')
    if 'adapter_release_manifest' in profile:
        manifest = profile['adapter_release_manifest']
        if (not isinstance(manifest, str) or not manifest.startswith('/')
                or Path(manifest).is_symlink() or not Path(manifest).is_file()):
            raise ValueError('The new adapter release pin must be an explicit ordinary absolute file')
        profile['adapter_release_manifest'] = str(Path(manifest).resolve(strict=True))
        if profile['adapter_release_manifest'] == profile['normal_account_source']:
            raise ValueError('The public adapter release pin cannot be the account source')
    settings = route_settings(profile, 'codex')
    if settings['model_api'] is not None:
        profile['model_api'] = settings['model_api']
    if settings['ssl_cert_file'] is not None:
        certificate = Path(settings['ssl_cert_file'])
        if certificate.resolve() == Path(profile['normal_account_source']):
            raise ValueError('Public CA must be separate from the selected account source')
        if certificate.is_symlink():
            raise ValueError('Public CA must not be a symbolic link')
        profile['ssl_cert_file'] = str(certificate.resolve(strict=True))
        validate_public_ca_file(profile['ssl_cert_file'])
    return profile


def verified_adapter(profile, *, harness_controlled=False):
    if harness_controlled:
        if 'adapter_release_manifest' not in profile:
            raise ValueError('Harness timing requires a new explicit immutable adapter release pin')
        pins = json.loads(Path(profile['adapter_release_manifest']).read_text())
        if pins.get('code_root') != profile['adapter_code_root']:
            raise ValueError('The new adapter pin must name the selected immutable code root')
    else:
        pins = json.loads((BASE / '_cursor/baseline/adapter-release.json').read_text())
    directory = Path(profile['adapter_code_root']) / 'simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox'
    if harness_controlled:
        expected = pins.get('module_sha256', {})
        if not expected or set(expected) != {path.name for path in directory.glob('*.py')}:
            raise ValueError('The new adapter pin must cover every top-level Python module')
        if any(Path(name).name != name or not name.endswith('.py') for name in expected):
            raise ValueError('The adapter manifest contains a non-module entry')
    for name, expected in pins['module_sha256'].items():
        source = directory / name
        if source.is_symlink() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError('The explicitly selected adapter release differs from its accepted source pin')
        if harness_controlled and source.stat().st_mode & 0o222:
            raise ValueError('The new adapter release must be read-only by file mode')
    # Existing names may already refer to the maintained local package. Load the
    # immutable host release as a separate package, preserving relative imports.
    identity = '_hpc_accepted_release_' + hashlib.sha256(str(directory).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(identity, directory / '__init__.py', submodule_search_locations=[str(directory)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[identity] = package
    spec.loader.exec_module(package)
    adapter = importlib.import_module(identity + '.nsjail')
    return adapter.run_nsjail, importlib.import_module(identity + '.policy').parse_policy, adapter._proxy_descendants


def run_prepared(bundle, runtime_profile, *, cancel_event=None, trusted_now=None, harness_control=None, capture_limit_bytes=None):
    bundle = Path(bundle).resolve(strict=True)
    record = json.loads((bundle / 'prepared.json').read_text())
    expected = json.loads((bundle / 'package-manifest.json').read_text())
    if package_manifest(bundle) != expected:
        raise ValueError('Prepared public package changed after its manifest was written')
    profile = load_runtime_profile(runtime_profile)
    task = record['task']
    require_harness_control(task['timeout_seconds'], harness_control, cancel_event)
    verify_frozen_route(record['planned_runtime']['runtime_descriptor'], profile, task['client'])
    exclude_account({name: task[name] for name in ('source_spec', 'prompt_file', 'input_directory', 'reference_directory')}, profile['normal_account_source'])
    exclude_account({name: task[name] for name in ('source_spec', 'prompt_file', 'input_directory', 'reference_directory')}, str(Path(runtime_profile).resolve()))
    if profile.get('ssl_cert_file') is not None:
        exclude_account({name: task[name] for name in ('source_spec', 'prompt_file', 'input_directory', 'reference_directory')}, profile['ssl_cert_file'])
    if record['planned_runtime']['outer_backend'] != 'hpc_nsjail_guest':
        raise ValueError('CPU SRT packages require the separately maintained CPU runner')
    if sys.platform != 'linux' or os.geteuid() != 0:
        raise RuntimeError('HPC execution requires the trusted existing Linux root controller')
    target = Path(task['newremote_run_root'])
    if target.exists():
        raise FileExistsError('Run output already exists; inspect its receipt instead of restarting')
    if not target.parent.is_dir():
        raise ValueError('The trusted parent of the new runtime output must already exist')
    if contains(target.resolve(), bundle) or contains(bundle, target.resolve()):
        raise ValueError('Prepared source package and new runtime output must be disjoint')
    exclude_account({'input_directory': target}, profile['normal_account_source'])
    adapter, parse_policy, descendants = verified_adapter(profile, harness_controlled=task['timeout_seconds'] is None)
    cancel = cancel_event if cancel_event is not None else threading.Event()
    if cancel.is_set():
        return {'status': 'cancelled_before_start', 'account_accessed': False, 'passed': False}
    target.mkdir(mode=0o700)
    (target / 'outputs').mkdir(mode=0o700)
    (target / 'launch-started.json').write_text(json.dumps({'client': task['client'], 'bundle_digest': expected['bundle_digest']}))
    def execute(*args, **kwargs):
        kwargs['cancel_event'] = cancel
        if capture_limit_bytes is not None:kwargs['capture_limit_bytes']=capture_limit_bytes
        if task['timeout_seconds'] is None:
            kwargs['harness_control'] = harness_control
            kwargs['startup_guard'] = guest_startup_guard(task['client'], record['budgets'])
        return adapter(*args, **kwargs)
    execute.original_adapter = adapter
    execute.parse_policy = parse_policy
    execute.proxy_descendants = descendants
    payload = bundle / record['payload_directory']
    factory = load_file_module(BASE / ('_' + task['client']) / 'factory.py', '_hpc_runtime_' + task['client'])
    started = time.monotonic()
    result = None
    try:
        if task['client'] == 'cursor':
            review = json.loads((payload / 'review.json').read_text())
            review.update(approved=True, reviewer='Explicit trusted HPC run entry',
                          bundle_digest=json.loads((payload / 'source-manifest.json').read_text())['bundle_digest'])
            (payload / 'review.json').write_text(json.dumps(review))
        result = factory.run_prepared(payload, observed_run_nsjail=execute, cancel_event=cancel,
            trusted_desktop_epoch=time.time() if trusted_now is None else trusted_now, runtime_profile=profile)
        if task['client'] == 'cursor':
            result['passed'] = result.get('ordinary_tool_turn_candidate_passed') is True
        result['task_acceptance'] = 'Caller-owned; no CAD, physics or peer-read completion criterion'
        return result
    except BaseException as error:
        cancel.set()
        result = {'passed': False, 'status': 'controller_failed', 'failure_type': type(error).__name__,
                  'cleanup_confirmed': False, 'cleanup_confirmation_pending': True}
        raise
    finally:
        if result is not None:
            result['controller_wall_seconds_including_cleanup'] = time.monotonic() - started
            (target / 'run-receipt.json').write_text(json.dumps(result, indent=2) + '\n')
