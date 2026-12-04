"""Pure preparation, source integrity, and bounded normal-account expiry checks."""
import base64
import hashlib
import json
import math
from pathlib import Path


def bundle_manifest(directory):
    directory = Path(directory)
    files = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.name not in {'review.json', 'source-manifest.json', 'preparation-checks.json', 'package-manifest.json'}:
            files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return {'files': files, 'bundle_digest': digest}


def validate_public_plan(plan, contract):
    if plan.get('case') != 'cursor-tiny-toolturn02' or plan['resources'].get('adapter_code_root') != '/user/experiments/benchmark_sandbox_20260927/releases/20260929-unbounded-offline-01/code':
        raise RuntimeError('This prepared correction requires fresh case02 and the explicit reviewed cancellable release')
    if contract.get('client_version') != '2026.09.18-9a7762b':
        raise RuntimeError('Unexpected pinned original client')
    if contract.get('mode') != 'original_print_no_positional_prompt' or contract.get('source_order_reviewed') is not True:
        raise RuntimeError('Original EOF ordering has not been reviewed')
    if contract.get('stdin_delivery') != 'harmless_newline_queued_before_spawn; hold_EOF; append_prompt_only_after_known_gates':
        raise RuntimeError('Unexpected stdin handoff contract')
    if contract.get('process_memory_boundary') != 'unverified' or contract.get('overall_credential_isolation_accepted') is not False:
        raise RuntimeError('Preserve the unverified process-memory limitation')
    if plan['client']['arguments'] != ['--print', '--output-format', 'stream-json', '--sandbox', 'enabled', '--trust', '--disable-project-configs', '--disable-auto-update', '--workspace', '/home/agent/work']:
        raise RuntimeError('Stock CLI arguments differ from the reviewed supported flow')
    model = plan['client']['model']
    if model is not None and (not isinstance(model, str) or not model or model.startswith('-')):
        raise RuntimeError('Model must be the original default or an explicit nonempty identifier')
    if plan['client']['force'] is not False or plan['client']['shell_allowlist'] != [] or plan['resources']['inner_srt'] is not False:
        raise RuntimeError('Original sandbox and empty allowlist are required')
    if plan['inputs']['peer_files_copied'] is not False or plan['inputs']['prior_runs_or_history_copied'] is not False:
        raise RuntimeError('Other tasks and history must remain outside the image')
    if plan['transport']['allowed_domains'] != ['*.cursor.sh', 'cursor.com', '*.cursor.com']:
        raise RuntimeError('Reviewed opaque transport domains changed')
    limits = plan['limits']
    for key in ('public_boot_preflight_seconds', 'startup_seconds', 'handoff_seconds', 'model_seconds', 'cleanup_export_seconds', 'outer_wall_seconds', 'ssh_observation_seconds'):
        if type(limits[key]) is not int or limits[key] <= 0:
            raise RuntimeError('Every lifecycle phase needs a positive finite bound')
    total = sum(limits[key] for key in ('public_boot_preflight_seconds', 'startup_seconds', 'handoff_seconds', 'model_seconds', 'cleanup_export_seconds'))
    if limits['outer_wall_seconds'] < total or limits['ssh_observation_seconds'] < limits['outer_wall_seconds'] + 60:
        raise RuntimeError('Parent observation does not enclose the child budgets')


def require_review(directory):
    directory = Path(directory)
    plan = json.loads((directory / 'launch-plan.json').read_text())
    contract = json.loads((directory / 'startup-contract.json').read_text())
    validate_public_plan(plan, contract)
    review = json.loads((directory / 'review.json').read_text())
    manifest = bundle_manifest(directory)
    if review.get('approved') is not True or review.get('scope') != 'one_original_cursor_tiny_tool_turn' or not review.get('reviewer'):
        raise RuntimeError('Root review has not authorized a separate HPC account turn')
    if review.get('bundle_digest') != manifest['bundle_digest']:
        raise RuntimeError('Root review does not match these exact prepared sources')
    return plan, contract, review


def minimum_account_expiry(payload, contract, limits, *, trusted_now):
    """Called only at the later authorized launch, never during preparation."""
    if not isinstance(trusted_now, (int, float)) or isinstance(trusted_now, bool) or not math.isfinite(trusted_now):
        raise ValueError('Trusted wall time is required')
    data = json.loads(payload)
    if not isinstance(data, dict) or not all(isinstance(data.get(k), str) and data[k] for k in ('accessToken', 'refreshToken')):
        raise ValueError('The existing normal account schema is unavailable')
    try:
        pieces = data['accessToken'].split('.')
        if len(pieces) != 3:
            raise ValueError()
        claims = json.loads(base64.urlsafe_b64decode(pieces[1] + '=' * (-len(pieces[1]) % 4)))
        if not isinstance(claims, dict):
            raise ValueError()
        expiry = claims.get('exp')
        if type(expiry) not in (int, float) or not math.isfinite(expiry):
            raise ValueError()
    except (ValueError, TypeError, KeyError, UnicodeError):
        raise ValueError('Normal account expiry cannot be checked; no forced refresh') from None
    required = limits['outer_wall_seconds'] + limits['refresh_avoidance_margin_seconds']
    if expiry <= trusted_now + required:
        raise ValueError('Normal account does not cover this bounded no-refresh run')
    return {'expires_at': expiry, 'checked_at': trusted_now, 'required_remaining_seconds': required,
            'refresh_requested': False, 'original_document_changed': False}
