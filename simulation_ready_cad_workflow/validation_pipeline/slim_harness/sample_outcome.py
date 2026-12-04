"""How a finished construction project is classified by a batch supervisor: decided, or a runtime fault.

Shared by the cluster campaign supervisor (tools/run_ce_dsh_benchmark.py) and `bench run`.
"""
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else {}


def classify(project, exit_code, log_path=None):
    result = read(project / 'construction_result.json')
    summary = read(project / 'completion_summary.json')
    workflow = read(project / 'workflow.json')
    # The normal supervisor returns only its durable completion summary when
    # resume starts inside the summary reserve. A prior quota interruption can
    # have left no construction_result.json to accompany that terminal result.
    if (not result and exit_code == 2
            and workflow.get('phase') == 'budget_exhausted'
            and summary.get('status') == 'BUDGET_EXHAUSTED_PARTIAL'
            and summary.get('stop_reason') == 'budget_exhausted'
            and summary.get('budget', {}).get('work_remaining_seconds') == 0):
        result = {'status': 'BUDGET_EXHAUSTED'}
    provider = result.get('provider_error')
    detail = json.dumps(result, ensure_ascii=False)
    if exit_code != 0 and log_path and Path(log_path).is_file():
        with Path(log_path).open('rb') as stream:
            stream.seek(max(0, Path(log_path).stat().st_size - 16000))
            detail += stream.read().decode('utf-8', errors='replace')
    if (exit_code in (0, 2) and result.get('status') == 'BUDGET_EXHAUSTED'
            and result.get('stop_reason') == 'budget_exhausted'
            and workflow.get('phase') == 'budget_exhausted'
            and summary.get('status') == 'BUDGET_EXHAUSTED_PARTIAL'
            and summary.get('stop_reason') == 'budget_exhausted'
            and summary.get('budget', {}).get('work_remaining_seconds') == 0):
        supervisor = read(project / 'construction_supervisor.json')
        stop = supervisor.get('cooperative_sandbox_stop', {})
        if (supervisor.get('status') == 'budget_exhausted'
                and supervisor.get('shutdown_errors') == []
                and stop.get('owned_workflow_exit_confirmed') is True
                and stop.get('fallback_used') is False):
            # The trusted supervisor's cooperative budget stop cancels compute.
            # Ignore that exact retained cancellation, while still detecting any
            # actual provider, storage, configuration or cleanup failure.
            detail = detail.replace(json.dumps(
                'BoundedSubprocessError: FORMAL_SANDBOX_RUNTIME: Compute boundary failed: cancelled'),
                json.dumps('Confirmed budget-owned compute cancellation'))
    shared_marker = next((marker for marker in (
        'FORMAL_SANDBOX_', 'FORMAL_CLIENT_', 'REVIEW_PROVIDER_ERROR',
        'Disk quota exceeded', 'No space left on device',
        'Source/template or Harness implementation changed during independent filling',
        'Source, filled template or implementation changed during validation') if marker in detail), None)
    shared_failure = bool(provider) or result.get('status') == 'provider_error' or shared_marker is not None
    if shared_failure:
        return {'state': 'runtime_error', 'harness_status': 'provider_error' if provider else 'HARNESS_ERROR',
                'error': provider or shared_marker or 'Provider execution failed',
                'exit_code': exit_code, 'dispatch_blocking': True}
    if result.get('status') == 'EVIDENCE_REQUIRED':
        return {'state': 'needs_attention', 'harness_status': 'EVIDENCE_REQUIRED',
                'error': result.get('issues'), 'exit_code': exit_code, 'dispatch_blocking': shared_failure}
    if (provider or result.get('status') in {'HARNESS_ERROR', 'INTERRUPTED', 'provider_error'}
            or not summary or not result):
        return {'state': 'runtime_error', 'harness_status': result.get('status'),
                'error': provider or workflow.get('stop_reason') or 'missing final Harness evidence',
                'exit_code': exit_code, 'dispatch_blocking': shared_failure}
    return {'state': 'terminal', 'harness_status': result.get('status'),
            'completion_status': summary.get('status'), 'exit_code': exit_code,
            'publication_eligible_pass': summary.get('publication_eligible_pass') is True,
            'complete_instance_pass': summary.get('complete_instance_pass') is True,
            'budget': summary.get('budget'), 'model_usage': summary.get('model_usage'),
            'completion_summary': str(project / 'completion_summary.json'),
            'error': None, 'dispatch_blocking': False}
