"""Public draft commands executed inside one benchmark agent's file boundary."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time


def draft_project(work, context_path, context):
    local = Path(work) / '.cadharness-draft'
    project = local / '.runtime_runs/projects' / context['project_id']
    project.mkdir(parents=True, exist_ok=True)
    workflow = project / 'workflow.json'
    if not workflow.exists():
        workflow.write_text(json.dumps({'request': {'construction': bool(context['construction']),
            'frozen_experiment_sha256': context.get('frozen_experiment_sha256')},
            'schema_version': 'slim_sandbox_draft_v1'}))
        for name in ('task.md', 'criteria.json', 'criteria.lock.json', 'frozen_experiment.json', 'mode.json'):
            original = Path(context_path).parent / 'project' / name
            if original.is_file():
                shutil.copyfile(original, project / name)
    return local, project


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--context', required=True)
    parser.add_argument('command', choices=('build', 'preview', 'check', 'simulate', 'probe', 'audit', 'budget'))
    parser.add_argument('source', nargs='?')
    parser.add_argument('--output')
    parser.add_argument('--test')
    parser.add_argument('--trace')
    parser.add_argument('--chrono-python')
    parser.add_argument('--project')
    args = parser.parse_args()
    context_path = Path(args.context).resolve(strict=True)
    context = json.loads(context_path.read_text())
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.visual_policy import WORKER_NO_VISUALS, deny, effective_policy
    context['author_visual_policy'] = effective_policy(context.get('author_visual_policy'))
    if args.project is not None and args.project not in context.get('project_aliases', [context['project_id']]):
        raise ValueError('Only the selected benchmark project is available')
    if args.command == 'budget':
        if args.source != 'status':
            raise ValueError('Pause and resume belong to the trusted outer Harness')
        print(json.dumps({'scope': 'Harness snapshot at turn start; the outer Harness owns the live clock',
                          'snapshot': context.get('budget_snapshot'), 'as_of_utc': context['created_utc']}))
        return
    if not args.source:
        raise ValueError('A draft source is required')
    if context.get('author_visual_policy') == WORKER_NO_VISUALS and args.command == 'preview':
        deny('preview', context.get('visual_policy_log'))
    work = Path(context['work']).resolve()
    source = Path(args.source).resolve(strict=True)
    if not source.is_relative_to(work):
        raise ValueError('Draft commands accept only the current writable design')
    output = Path(args.output).resolve() if args.output else None
    if output is not None and not output.is_relative_to(work):
        raise ValueError('Draft outputs must remain inside the current workspace')
    local, project = draft_project(work, context_path, context)
    if args.command == 'audit':
        trace = Path(args.trace).resolve(strict=True) if args.trace else None
        if trace is not None and not trace.is_relative_to(work):
            raise ValueError('Saved draft traces must belong to the current workspace')
        output = output or local / ('audit-%d.json' % time.time_ns())
        from simulation_ready_cad_workflow.validation_pipeline.slim_harness.audit import audit_saved_request
        result = audit_saved_request(source, output, trace_path=trace)
        print(json.dumps({'geometry_passed': result['passed'], 'audit': str(output), 'certified': False,
            'available_solver_samples': result['available_solver_samples'],
            'checked_solver_samples': result['checked_solver_samples'],
            'sampling_policy': result['sampling_policy'], 'violations': result['violations']}))
        return 0 if result['passed'] else 2
    if context['construction'] and not (project / 'construction_budget.json').exists():
        from simulation_ready_cad_workflow.validation_pipeline.slim_harness.construction_budget import BudgetConfig, initialize_budget
        initialize_budget(project, BudgetConfig(**context['construction_config']))
    from simulation_ready_cad_workflow.validation_pipeline.slim_harness.author_tools import run_tool
    kwargs = {'workspace': local, 'project': project, 'output': output, 'test_id': args.test,
              'cad_python': context['cad_python'], 'visual_policy': context.get('author_visual_policy', 'full'),
              'visual_policy_log': context.get('visual_policy_log')}
    if context.get('chrono_python'):
        if args.chrono_python and args.chrono_python != context['chrono_python']:
            raise ValueError('Use the declared sandbox Chrono interpreter')
        kwargs['chrono_python'] = context['chrono_python']
    elif args.command in ('simulate', 'probe'):
        raise ValueError('The declared sandbox runtime has no Chrono interpreter')
    prior_python = os.environ.get('SIMREADY_CAD_PYTHON')
    os.environ['SIMREADY_CAD_PYTHON'] = context['cad_python']
    try:
        result = run_tool(args.command, source, **kwargs)
    finally:
        if prior_python is None:
            os.environ.pop('SIMREADY_CAD_PYTHON', None)
        else:
            os.environ['SIMREADY_CAD_PYTHON'] = prior_python
    result['sandbox_draft_scope'] = 'Development evidence inside the sandbox; no host budget or formal verdict mutation'
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    raise SystemExit(main())
