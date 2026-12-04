"""Public adapter pin checks and fixed, nonsecret controller diagnostics."""
import hashlib
from pathlib import Path
import traceback


MESSAGES = {
    'ADAPTER_RELEASE_PATH_MISMATCH': 'The prepared plan and reviewed adapter release path differ.',
    'ADAPTER_RELEASE_CONTENT_MISMATCH': 'The existing public adapter files differ from the reviewed release.',
    'ADAPTER_RELEASE_WRITABLE': 'The selected public adapter release is not read-only by file mode.',
    'ADAPTER_MODULE_PATH_MISMATCH': 'Python imported a different adapter module than the selected release.',
    'ADAPTER_CANCEL_EVENT_UNAVAILABLE': 'The selected adapter lacks the required cooperative cancellation interface.',
    'PREPARED_CASE_MISMATCH': 'This source bundle does not name its reviewed fresh case.',
    'PREPARED_CONTROLLER_ERROR': 'The controller stopped; the phase and source location identify the failed gate.',
}


class PublicSetupError(RuntimeError):
    def __init__(self, code):
        if code not in MESSAGES:
            raise ValueError('Unknown public setup code')
        self.code = code
        super().__init__(MESSAGES[code])


def verify_adapter_release(plan, pins):
    code = Path(plan['resources']['adapter_code_root'])
    if str(code) != pins.get('code_root') or code.resolve(strict=True) != code:
        raise PublicSetupError('ADAPTER_RELEASE_PATH_MISMATCH')
    package = code / 'simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox'
    expected = pins['module_sha256']
    if not expected or set(expected) != {p.name for p in package.glob('*.py')}:
        raise PublicSetupError('ADAPTER_RELEASE_CONTENT_MISMATCH')
    for name, digest in expected.items():
        if Path(name).name != name or not name.endswith('.py'):
            raise PublicSetupError('ADAPTER_RELEASE_CONTENT_MISMATCH')
        path = package / name
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise PublicSetupError('ADAPTER_RELEASE_CONTENT_MISMATCH')
        if path.stat().st_mode & 0o222:
            raise PublicSetupError('ADAPTER_RELEASE_WRITABLE')
    return code, package


def failure_record(error, progress):
    code = error.code if isinstance(error, PublicSetupError) else 'PREPARED_CONTROLLER_ERROR'
    frames = traceback.extract_tb(error.__traceback__)
    site = None if not frames else {'file': Path(frames[-1].filename).name, 'line': frames[-1].lineno, 'function': frames[-1].name}
    return {'status': 'preparation_failed' if not progress.get('account_read_attempted') else 'controller_failed',
            'prepared_controller_failure_type': type(error).__name__, 'public_error_code': code,
            'public_message': MESSAGES[code], 'phase': progress.get('phase'), 'source_location': site,
            'account_read_attempted': progress.get('account_read_attempted', False),
            'outer_run_requested': progress.get('outer_run_requested', False),
            'model_called': False if not progress.get('outer_run_requested') else None,
            'account_values_printed': False}
