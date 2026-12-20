"""Run existing Harness worker turns through the installed sandbox transport."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
import re
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import sys
import tempfile
import time

from ..mechanism.io import write_json_atomic
from .formal_limits import FORMAL_CONTROLLER_STOP_SECONDS
from .formal_state import MANAGED_WORK_CONTROL_NAMES, exclude_work_path
from .visual_policy import FULL, WORKER_NO_VISUALS, is_visual_artifact, redact_history, validate


CODE_ROOT = Path(__file__).resolve().parents[3]
_OMIT = {*MANAGED_WORK_CONTROL_NAMES, '.venv', '.benchmark-sandbox', '__pycache__', 'node_modules'}
_SDK_CODE_PACKAGES = frozenset({
    'capability', 'cold_start', 'contracts', 'dashboard', 'design_compiler', 'harness',
    'hf_sync', 'intake', 'mechanism', 'planning_templates', 'react_loop', 'replay',
    'runtime', 'slim_harness', 'trajectory',
})
_SDK_PUBLIC_DOCUMENTS = frozenset({
    'slim_harness/AUTHOR_TOOLS.md', 'slim_harness/EQUIVALENT_ELASTICITY.md',
    'slim_harness/EQUIVALENT_ELASTICITY_LAWS.md', 'slim_harness/SHAFT_SUPPORTS.md',
    'slim_harness/SPUR_GEARS.md',
})
_SDK_CODE_FILES = frozenset({
    '__init__.py', 'design_quality.py', 'harness_change_proposals.py',
    'project_resource_review.py', 'project_usage.py', 'run_layout.py', 'snapshot_paths.py',
    'visual_review_renderer.py', 'tools/__init__.py', 'tools/render_static_visual_packet.py',
})
_CONTEXT_FILES = ('task.md', 'criteria.json', 'criteria.lock.json', 'modeling_policy.json', 'frozen_experiment.json', 'mode.json')


def _public_sdk_path(relative, *, directory=False):
    """Public runtime code is not permission to copy its examples or old data."""
    parts = relative.parts
    if any(part.startswith('.') or part in {'examples', 'tests', 'docs', 'audits',
            'provenance', 'reviews', '__pycache__'} for part in parts):
        return False
    if directory:
        return parts[0] in _SDK_CODE_PACKAGES or parts == ('tools',)
    name = relative.as_posix()
    return (name in _SDK_CODE_FILES or name in _SDK_PUBLIC_DOCUMENTS
            or len(parts) > 1 and parts[0] in _SDK_CODE_PACKAGES and relative.suffix == '.py'
            or parts[0] == 'contracts' and relative.name.endswith('.schema.json'))


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _visual_policy(context):
    return validate(context.get('author_visual_policy', FULL) if context.get('role') == 'author' else FULL)


def _copy_public_file(source, target, *, exclude_visual=False, immutable=False, original_copy=None,
                      allow_console_text=False):
    if exclude_visual:
        if is_visual_artifact(source):
            return
        if source.suffix.lower() == '.json':
            try:
                original = _json(source)
            except json.JSONDecodeError:
                # Author console captures are not JSON contracts. Still redact
                # them as text; malformed task/history documents remain errors.
                if not allow_console_text or not source.name.endswith('_console.json'):
                    raise
                original = source.read_text(encoding='utf-8')
                filtered = redact_history(original)
                if filtered != original:
                    if immutable:
                        raise ValueError('The no-visual policy cannot change a frozen task input: ' + source.name)
                    if original_copy is not None:
                        original_copy.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(source, original_copy)
                    target.write_text(filtered, encoding='utf-8')
                    return
                shutil.copyfile(source, target)
                return
            filtered = redact_history(original)
            if filtered != original:
                if immutable:
                    raise ValueError('The no-visual policy cannot change a frozen task input: ' + source.name)
                if original_copy is not None:
                    original_copy.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, original_copy)
                target.write_text(json.dumps(filtered, indent=2) + '\n', encoding='utf-8')
                return
        elif source.suffix.lower() in {'.txt', '.md', '.jsonl', '.log'}:
            original = source.read_text(encoding='utf-8')
            filtered = redact_history(original)
            if filtered != original:
                if immutable:
                    raise ValueError('The no-visual policy cannot change a frozen task input: ' + source.name)
                if original_copy is not None:
                    original_copy.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, original_copy)
                target.write_text(filtered, encoding='utf-8')
                return
    shutil.copyfile(source, target)


def _copy_tree(source, target, *, source_code=False, exclude_visual=False, original_copies=None,
               allow_console_text=False, review_omissions=None):
    source, target = Path(source).resolve(), Path(target)
    declared_sources = set()
    if review_omissions is not None and (source / 'scene.json').is_file():
        scene = _json(source / 'scene.json')
        paths = [body['source'] for body in scene.get('bodies', []) if isinstance(body.get('source'), str)]
        paths += scene.get('authoring_sources', [])
        def source_refs(value):
            if isinstance(value, dict):
                refs = value.get('source_refs')
                for ref in refs if isinstance(refs, list) else []:
                    if isinstance(ref, dict) and isinstance(ref.get('path'), str):
                        paths.append(ref['path'])
                for child in value.values():
                    source_refs(child)
            elif isinstance(value, list):
                for child in value:
                    source_refs(child)
        source_refs(scene)
        declared_sources = {(source / path).resolve() for path in paths}
    target.mkdir(parents=True, exist_ok=False)
    for current, directories, filenames in os.walk(source, followlinks=False):
        current = Path(current)
        selected = []
        for name in sorted(directories):
            path = current / name
            relative = path.relative_to(source)
            if (name in _OMIT or exclude_work_path(relative)
                    or source_code and not _public_sdk_path(relative, directory=True)):
                continue
            if path.is_symlink():
                raise ValueError('A sandbox input contains a symbolic link: ' + relative.as_posix())
            if (review_omissions is not None
                    and relative.parts[:3] == ('.cadharness-draft', '.runtime_runs', 'author_tools')
                    and name.endswith('.trace.data')):
                # TraceWriter's bulk samples/offsets/signals remain host evidence.
                # A binding reviewer needs current source and summaries, not a
                # second copy of every development integration's dense arrays.
                review_omissions.append(relative.as_posix())
                continue
            selected.append(name)
        directories[:] = selected
        for name in sorted(filenames):
            path = current / name
            relative = path.relative_to(source)
            if exclude_visual and is_visual_artifact(path):
                continue
            if (name in _OMIT or exclude_work_path(relative)
                    or source_code and not _public_sdk_path(relative)):
                continue
            if name in {'auth.json', 'credentials.json'}:
                raise ValueError('Credential files are not public sandbox inputs: ' + relative.as_posix())
            if path.is_symlink() or not path.is_file():
                raise ValueError('Sandbox inputs must be ordinary files: ' + relative.as_posix())
            if (review_omissions is not None
                    and relative.parts[:3] == ('.cadharness-draft', '.runtime_runs', 'author_tools')
                    and len(relative.parts) > 5 and relative.parts[4] == 'design'
                    and path.suffix.lower() in {'.step', '.stp'}
                    and path.resolve() not in declared_sources):
                # Draft commands retain copies of earlier STEP inputs. The
                # reviewer gets current source CAD; original draft evidence
                # stays on the host and its summaries remain in this view.
                review_omissions.append(relative.as_posix())
                continue
            if (review_omissions is not None
                    and relative.parts[:3] == ('.cadharness-draft', '.runtime_runs', 'author_tools')
                    and 'geometry' in relative.parts[3:-1] and path.suffix.lower() in {'.obj', '.glb'}
                    and path.resolve() not in declared_sources):
                review_omissions.append(relative.as_posix())
                continue
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            _copy_public_file(path, destination, exclude_visual=exclude_visual,
                              allow_console_text=allow_console_text,
                              original_copy=original_copies / relative if original_copies is not None else None)


def _runtime(context, client):
    config_path = Path(context['config_path']).resolve(strict=True)
    config = _json(config_path)
    if config.get('schema_version') != 1 or not isinstance(config.get('clients'), dict):
        raise ValueError('The installed benchmark sandbox configuration is invalid')
    selected = config['clients'].get(client)
    if not isinstance(selected, dict) or not isinstance(selected.get('runtime_profile'), str):
        raise ValueError('No installed benchmark sandbox runtime for ' + client)
    path = Path(selected['runtime_profile']).expanduser()
    path = (path if path.is_absolute() else config_path.parent / path).resolve(strict=True)
    return path


def _native_visual_capability(context, client):
    if client != 'codex':
        raise ValueError('The no-visual author policy requires original Codex')
    config = _json(Path(context['config_path']).resolve(strict=True))
    selected = config['clients'][client]
    configured = selected.get('native_visual_capability')
    if not isinstance(configured, str) or not Path(configured).is_absolute():
        raise ValueError('Install an absolute native visual capability proof path before a no-visual turn')
    proof = _json(Path(configured).resolve(strict=True))
    digests = ('binary_sha256', 'policy_sha256', 'hook_sha256')
    verified = ('native_denial_verified', 'ordinary_command_succeeded', 'view_image_absent')
    if (not isinstance(proof, dict) or proof.get('schema_version') != 1
            or any(proof.get(key) is not True for key in verified)
            or any(not isinstance(proof.get(key), str) or not re.fullmatch('[0-9a-f]{64}', proof[key])
                   for key in digests)):
        raise ValueError('A successful original-Codex visual-denial preflight is required')
    # The transport rechecks these digests against its actual installed client.
    return proof


def stage_public_sdk(repository, destination, project=None):
    """Copy runtime source and only this project's selected public template."""
    repository, destination = Path(repository).resolve(), Path(destination)
    package = destination / 'simulation_ready_cad_workflow'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('', encoding='utf-8')
    _copy_tree(repository / 'simulation_ready_cad_workflow/validation_pipeline',
               package / 'validation_pipeline', source_code=True)
    compute = Path(__file__).with_name('formal_compute.py')
    if compute.is_file():
        helper = package / 'validation_pipeline/benchmark_sandbox'
        helper.mkdir()
        (helper / '__init__.py').write_text('', encoding='utf-8')
        shutil.copyfile(compute, helper / 'formal_compute.py')
        visual_policy = Path(__file__).with_name('visual_policy.py')
        if visual_policy.is_file():
            shutil.copyfile(visual_policy, helper / 'visual_policy.py')
    source = repository / 'benchmark_templates'
    target = destination / 'benchmark_templates'
    selected = None
    if source.is_dir():
        target.mkdir()
        for path in source.iterdir():
            if path.is_file() and not path.is_symlink() and (path.suffix == '.py' or path.name == 'AUTHORING_API.md'):
                shutil.copyfile(path, target / path.name)
        shutil.copyfile(Path(__file__).with_name('PUBLIC_SDK.md'), target / 'README.md')
        if project is not None:
            from ..slim_harness.modes import settings
            mode = settings(project)
            if mode and mode.get('template_file'):
                original = Path(mode['template_file']).resolve(strict=True)
                selected = target / 'selected' / original.name
                installed = (Path(project) / 'template_source').resolve()
                if original.parent == installed:
                    _copy_tree(installed, selected.parent)
                else:
                    selected.parent.mkdir()
                    shutil.copyfile(original, selected)
                initializer = selected.parent / '__init__.py'
                if not initializer.exists():
                    initializer.write_text('', encoding='utf-8')
                # AUTHORING_API's quick audit imports benchmark_templates.families.<ID>; expose only this
                # project's template there so the documented self-check runs without other families.
                families = target / 'families'
                families.mkdir()
                (families / '__init__.py').write_text('', encoding='utf-8')
                shutil.copyfile(selected, families / selected.name)
                meta = selected.with_suffix('.meta.json')
                if meta.is_file():
                    shutil.copyfile(meta, families / meta.name)
    return selected


def _current_run(project):
    state = _json(project / 'workflow.json')
    return project / 'runs' / ('r%02d' % int(state.get('revision', 1)))


def _shell_note(client, writable):
    """Shell facts that agents otherwise discover by failing commands.

    `writable` is the turn's writable folder (layout['cwd']: the workspace, or response-work on a
    read-only turn). Original Codex grants writes only to its write mounts, so neither /tmp nor
    $TMPDIR is writable there. Kimi kills any shell command after 300 s, and Claude Code keeps the
    previous command's working directory.
    """
    if client == 'codex':
        note = ('Write scratch files inside ' + writable + ' (for example ' + writable + '/.cadharness-draft/scratch); '
                '/tmp and $TMPDIR are not writable in this sandbox. ')
    else:
        note = 'Write scratch files inside ' + writable + ' or $TMPDIR. '
    note += ('Use absolute paths in commands; git is not available. ')
    from . import agent_adapter
    if agent_adapter.get(client) is not None:
        note += agent_adapter.get(client).shell_note
    if client == 'kimi':
        note += ('Every shell command is killed after 300 s, so do not run full template trials or long '
                 'simulations yourself. ')
    return note + '\n'


def _reviewer_sandbox_note(layout, selected_template, client=None):
    """Exact self-check commands for a binding reviewer inside the sandbox.

    The author draft CLI does not validate a binding, the plain CAD Python has no PyChrono, and /tmp
    is not usable in the sandbox; without this a reviewer spends many turns discovering all three.
    """
    sdk, reference, work = layout['reference'] + '/sdk', layout['reference'], layout['work']
    chrono = layout.get('chrono_python')
    family = selected_template.stem if selected_template is not None else '<ID>'
    note = ('\n\nSANDBOX EXECUTION (binding review): Your writable binding workspace is ' + work +
            '. Public Harness source is ' + sdk + ' (set PYTHONPATH=' + sdk + '). '
            'The outer Harness runs the formal plan, precheck and physics trials after you return; your own '
            'checks are optional development evidence. The draft CLI (build/preview/check/simulate/probe) is '
            'for authors and does not validate a binding. ')
    if chrono:
        note += ('Anything that builds the native model (cad_native.build_native, the template, the audit) needs '
                 'PyChrono: run it with `' + chrono + '`. `' + layout['cad_python'] + '` has no PyChrono. '
                 'Quick self-check (the documented audit, short native probes; give --output a NEW directory '
                 'name each run, it refuses an existing one): `PYTHONPATH=' + sdk + ' ' + chrono +
                 ' -m benchmark_templates.audit_interfaces --family ' + family + ' --binding ' + work +
                 '/binding.py --source ' + reference + '/review/prepared/prepared.json --output ' + work +
                 '/audit-1 --notes ' + work + '/parameter_sources.json --native --step 0.0001 '
                 '--probe-seconds 0.0001 --prefix-seconds 0.0002` (exit 2 = interface/execution error to fix; '
                 'exit 0 = interfaces run, read audit_summary.json). '
                 'The Harness runs binding.py with this PyChrono interpreter, which may provide only PyChrono and '
                 'numpy: import only those, the standard library and benchmark_templates / '
                 'simulation_ready_cad_workflow modules in the binding (no trimesh, scipy or OCP); read geometry '
                 'from the prepared model instead. ')
    note += ('The native model exposes model.signals and model.actuators (a template Action port names an '
             'actuator); there is no model.ports. ')
    return note + _shell_note(client, layout.get('cwd', work))


def _sandbox_draft_prefix(text, sdk, public_cli):
    """Every draft command prefix in the prompt uses only the public SDK on PYTHONPATH.

    Earlier prompt text (the construction policy) may carry a host PYTHONPATH list whose
    colon-joined entries the path mapping cannot rewrite; none of them exist in the sandbox.
    """
    return re.sub(r'PYTHONPATH=\S+ ' + re.escape(public_cli), lambda _: 'PYTHONPATH=' + sdk + ' ' + public_cli, text)


def _author_sandbox_note(layout, public_cli, visual_policy, client, readonly):
    """Where a non-review turn writes, which interpreter runs what, and the exact draft prefix."""
    sdk = layout['reference'] + '/sdk'
    chrono = layout.get('chrono_python')
    return (
        '\n\nSANDBOX EXECUTION: Your selected workspace is ' + layout['work'] + '. '
        + ('' if readonly else 'It is the design folder of the revision you are delivering: write model, '
           'source and scene.json files there. ')
        + 'Everything under ' + layout['reference'] + ' (project history, earlier runs and '
        'feedback paths) is read-only. Public Harness source is ' + sdk + '. '
        'Use PYTHONPATH=' + sdk + ' with ' + layout['cad_python'] +
        ' for draft CAD tools and when you run your own Python files (for example `PYTHONPATH=' + sdk + ' '
        + layout['cad_python'] + ' ' + layout['work'] + '/model.py`); a plain `python` lacks the CAD '
        'libraries and the Harness package. '
        + ('PyChrono is only in `' + chrono + '`, which may lack trimesh, OCP and the other CAD libraries. ' if chrono else '') +
        'Draft checks are development evidence only; '
        'the outer Harness owns the formal budget, evaluation and certificates. '
        'Never write a Harness verdict or change a task/budget record. '
        # The prefix sits in backticks: a bare trailing period was being run as an argument ('.').
        'Use this exact draft command prefix: `PYTHONPATH=' + sdk + ' ' + public_cli + '`, then '
        + ('append build/check/simulate/probe and a source path, or budget status. ' if visual_policy == WORKER_NO_VISUALS
           else 'append build/preview/check/simulate/probe and a source path, or budget status. ') +
        'Budget status is a recorded turn-start snapshot; live pause/resume belongs to the outer Harness. '
        + _shell_note(client, layout['cwd']))


def _binding_review_inputs(project, supplied, role):
    current = _current_run(project).resolve()
    if role != 'reviewer' or supplied.name != 'reviewer_binding':
        return []
    attempt = supplied.parent
    if attempt.parent != current / 'template_runs' or not re.fullmatch(r'a[0-9]{3,}', attempt.name):
        return []
    return [(current / 'design', 'design'), (attempt / 'prepared', 'prepared'),
            (attempt / 'template', 'template')]


def _view_source(repository, project, supplied, readonly, role='author'):
    supplied = Path(supplied).resolve()
    current = _current_run(project)
    if supplied in (repository, project) and not readonly:
        raise ValueError('A formal author cannot receive the repository as its writable workspace')
    if supplied in (repository, project):
        return current if current.is_dir() else None
    if not readonly and _binding_review_inputs(project, supplied, role):
        return supplied
    isolated = repository / '.runtime_runs/experiment_workspaces' / project.name
    roots = (current.resolve(), isolated.resolve()) if readonly else ((current / 'design').resolve(), isolated.resolve())
    if not any(supplied.is_relative_to(root) for root in roots) or '.benchmark-sandbox' in supplied.parts:
        raise ValueError('Formal worker input must belong to the selected current project and role')
    return supplied


def _replace_paths(text, mappings):
    replacements = {}
    for source, destination in mappings:
        for spelling in {str(source), Path(source).as_posix()}:
            replacements[spelling] = str(destination)
    if not replacements:
        return text
    choices = '|'.join(re.escape(value) for value in sorted(replacements, key=len, reverse=True))
    pattern = re.compile(r'(?<![\w:/\\])(?P<root>' + choices
        + r')(?=$|[/\\\s`\"\'()\[\]<>,;]|\.(?:\s|$))'
        + r'(?P<suffix>(?:[/\\][^\s`\"\'()\[\]<>,;]*)?)')
    def replace(match):
        source, suffix = match.group('root'), match.group('suffix')
        if PureWindowsPath(source).is_absolute():
            suffix = suffix.replace('\\', '/')
        return replacements[source] + suffix
    return pattern.sub(replace, text)


def _public_history(project, destination, *, visual_policy='full'):
    """Expose this author's instructions and published results, not reviewer prompts."""
    paths = list((project / 'runs').glob('r*/result.json'))
    paths.extend((project / 'runs').glob('r*/decision-context-*.json'))
    for turn in (project / 'worker_turns').glob('t*_author'):
        paths.extend(turn / name for name in ('prompt.txt', 'response.json'))
    for source in paths:
        if source.is_file() and not source.is_symlink() and source.resolve().is_relative_to(project):
            relative = source.relative_to(project)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            _copy_public_file(source, target, exclude_visual=(visual_policy == WORKER_NO_VISUALS))


def prepare_turn(worker, workspace, prompt, output, *, images=(), readonly=False,
                 fresh=False, response_schema=None, retain_independent_session=False,
                 independent_session_id=None):
    from .formal_transport import describe_layout
    from ..cold_start.worker import RESPONSE_SCHEMA
    context = worker.benchmark_sandbox_context
    repository = Path(context['workspace']).resolve()
    code_root = Path(context.get('code_root', CODE_ROOT)).resolve()
    project = Path(context['project']).resolve()
    client = context['client']
    visual_policy = _visual_policy(context)
    if visual_policy == WORKER_NO_VISUALS and images:
        raise ValueError('No author visual policy may not receive evidence images')
    if client == 'cursor' and images:
        raise ValueError('The installed Cursor sandbox has no verified image-input interface; select the Codex reviewer for image evidence')
    runtime = _runtime(context, client)
    adapter_spec = _adapter(context, client)
    native_visual_capability = (_native_visual_capability(context, client)
                                if visual_policy == WORKER_NO_VISUALS else None)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    private = output / '.benchmark-sandbox'
    private.mkdir(mode=0o700, exist_ok=True)
    stage = private / 'sandbox-input'
    stage.mkdir(exist_ok=False)
    transport_output = private / 'sandbox-run'
    layout = describe_layout(runtime, transport_output, client, readonly=readonly)
    source = _view_source(repository, project, workspace, readonly, context['role'])
    work = stage / 'work'
    original_copies = private / 'redacted-work-originals'
    if source is None:
        work.mkdir()
    else:
        _copy_tree(source, work, exclude_visual=(visual_policy == WORKER_NO_VISUALS),
                   original_copies=original_copies, allow_console_text=True)
    reference = stage / 'reference'
    reference.mkdir()
    sdk = reference / 'sdk'
    from ..slim_harness.modes import settings as _mode_settings, arm_of as _arm_of
    # An experiment-arm (A/B/C) author is the no-Harness baseline: it receives only its task workspace,
    # never the Harness SDK, draft tools, frozen criteria or project records.
    arm_author = context['role'] == 'author' and _arm_of(_mode_settings(project)) is not None
    selected_template = None if arm_author else stage_public_sdk(code_root, sdk, project)
    if visual_policy == WORKER_NO_VISUALS:
        write_json_atomic(sdk / 'simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox/author-visual-policy.json',
                          {'schema_version': 1, 'author_visual_policy': visual_policy})
    selected_context = reference / 'project'
    if not arm_author:
        selected_context.mkdir()
        for name in _CONTEXT_FILES:
            path = project / name
            if path.is_file():
                _copy_public_file(path, selected_context / name,
                                  exclude_visual=(visual_policy == WORKER_NO_VISUALS), immutable=True)
        _public_history(project, selected_context, visual_policy=visual_policy)
    from ..slim_harness.construction import budget_for, construction_requested
    state = _json(project / 'workflow.json')
    template_mapping = None
    if selected_template is not None:
        from ..slim_harness.modes import settings
        original_template = Path(settings(project)['template_file']).resolve()
        mode = _json(project / 'mode.json')
        mode['template_file'] = layout['reference'] + '/sdk/' + selected_template.relative_to(sdk).as_posix()
        template_mapping = (original_template, mode['template_file'])
        write_json_atomic(selected_context / 'mode.json', mode)
    budget = budget_for(project)
    snapshot = budget.snapshot() if budget is not None else None
    from . import formal_draft
    if not arm_author:
        shutil.copyfile(formal_draft.__file__, reference / 'harness-cli.py')
        write_json_atomic(reference / 'harness-context.json', {
            'project_id': project.name, 'work': layout['work'],
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'construction': construction_requested(project),
            'construction_config': snapshot.get('config') if snapshot else None,
            'budget_snapshot': snapshot, 'cad_python': layout['cad_python'],
            'chrono_python': layout.get('chrono_python'),
            'project_aliases': [project.name, layout['reference'] + '/project'],
            'frozen_experiment_sha256': state.get('request', {}).get('frozen_experiment_sha256'),
            'author_visual_policy': visual_policy,
            'visual_policy_log': layout['work'] + '/.cadharness-control/visual-policy-events.jsonl',
        })
        (sdk / 'CAD_TOOLCHAIN.md').write_text(
            '# Sandbox CAD runtime\n\nUse `' + layout['cad_python'] +
            '` for Python CAD commands. Run draft tools inside this sandbox.\n'
            'Host paths and other projects are not available. Formal results and\n'
            'budget decisions belong to the outer Harness.\n', encoding='utf-8')
    mappings = [(repository, layout['reference'] + '/sdk'),
                (code_root, layout['reference'] + '/sdk'),
                (project, layout['reference'] + '/project')]
    if source is not None:
        mappings.append((source, layout['work']))
        from .formal_relocation import relocate_draft_inputs
        relocate_draft_inputs(work, mappings=[(source, layout['work'])],
            originals=original_copies, report_path=private / 'draft-input-relocation.json')
    if template_mapping is not None:
        mappings.append(template_mapping)
    review_inputs = _binding_review_inputs(project, source, context['role']) if source is not None else []
    review_omissions = []
    if review_inputs:
        from .formal_relocation import map_review_document
        for original, name in review_inputs:
            if not original.is_dir() or original.is_symlink():
                raise ValueError('The current binding review requires its complete source, prepared model and template')
            target = reference / 'review' / name
            _copy_tree(original, target, review_omissions=review_omissions if name == 'design' else None)
            mappings.append((original, layout['reference'] + '/review/' + name))
        if (state.get('request') or {}).get('binder_identity') == 'constructor':
            # Constructor self-binding: the constructor's own work record, read-only beside the review inputs.
            record = project / 'constructor_record'
            if record.is_symlink() or not (record / 'WORK_RECORD.md').is_file() or (record / 'WORK_RECORD.md').is_symlink():
                raise ValueError('Constructor self-binding requires constructor_record/WORK_RECORD.md in the project')
            target = reference / 'review' / 'constructor_record'
            target.mkdir()
            shutil.copyfile(record / 'WORK_RECORD.md', target / 'WORK_RECORD.md')
            mappings.append((record, layout['reference'] + '/review/constructor_record'))
        json_mappings = [(str(before), str(after)) for before, after in mappings]
        relocated = []
        for path in (reference / 'review/prepared').rglob('*.json'):
            original = _json(path)
            mapped = map_review_document(original, json_mappings)
            if mapped != original:
                retained = private / 'review-originals' / path.relative_to(reference)
                retained.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, retained)
                write_json_atomic(path, mapped)
                relocated.append(path.relative_to(reference).as_posix())
        write_json_atomic(private / 'review-input-relocation.json', {
            'documents': relocated, 'mappings': json_mappings,
            'scope': 'Read-only copies; original source bytes and source SHA values are unchanged',
        })
        if review_omissions:
            write_json_atomic(reference / 'review/omitted-draft-payloads.json', {
                'paths_relative_to_design': review_omissions,
                'scope': 'Intermediate trace arrays, derived cache meshes and duplicate draft STEP snapshots omitted from the reviewer copy only; original host evidence and declared source files are retained',
            })
    staged_images = []
    for index, original in enumerate(images):
        original = Path(original).resolve(strict=True)
        if not original.is_relative_to(project) and (source is None or not original.is_relative_to(source)):
            raise ValueError('Review images must belong to the current project or selected input')
        target = reference / 'images' / ('%03d-' % index + original.name)
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(original, target)
        destination = layout['reference'] + '/images/' + target.name
        mappings.append((original, destination))
        staged_images.append(str(target))
    mapped = _replace_paths(prompt, mappings)
    if visual_policy == WORKER_NO_VISUALS:
        mapped = redact_history(mapped)
    mapped = mapped.replace(sys.executable, layout['cad_python'])
    public_cli = layout['cad_python'] + ' ' + layout['reference'] + '/harness-cli.py --context ' + layout['reference'] + '/harness-context.json'
    mapped = mapped.replace(layout['cad_python'] + ' -m simulation_ready_cad_workflow.validation_pipeline.slim_harness --workspace ' + layout['reference'] + '/sdk', public_cli)
    if arm_author:
        # Environment facts only: where to work and which Python has the CAD libraries. No Harness tools.
        mapped += ('\n\nSANDBOX EXECUTION: Your selected workspace is ' + layout['work'] + '. '
                   'Python with the CAD libraries: ' + layout['cad_python'] + '.\n')
    else:
        mapped = _sandbox_draft_prefix(mapped, layout['reference'] + '/sdk', public_cli)
        if review_inputs:
            mapped += _reviewer_sandbox_note(layout, selected_template, client)
        else:
            mapped += _author_sandbox_note(layout, public_cli, visual_policy, client, readonly)
    if visual_policy == WORKER_NO_VISUALS:
        mapped += ('VISUAL FEEDBACK POLICY: rendering, preview, replay/export, image viewing, and reading '
                   'visual artifacts are disabled for this author arm. Do not attempt them. '
                   'The reviewer and outer Harness retain their normal evidence access.\n')
    if readonly:
        mapped += 'This review input is read-only; return the requested response without modifying the input.\n'
    if review_inputs:
        mapped += ('Only the binding workspace is writable. The current design, prepared model and template '
                   'are read-only under ' + layout['reference'] + '/review. '
                   'The build_model/build_model_for_trial source_dir argument is the prepared.json FILE supplied '
                   'by Harness. Pass that argument directly to cad_native.build_native(source_dir); '
                   'do not hardcode a sandbox path in the delivered binding.\n')
        if review_omissions:
            mapped += ('Raw development trace arrays, cached derived meshes and duplicate draft STEP snapshots listed in ' + layout['reference']
                       + '/review/omitted-draft-payloads.json remain in the original host evidence. '
                       'Current source CAD, prepared geometry, scene, parameter provenance and trace summaries are present; '
                       'the outer Harness evaluates formal trials separately.\n')
    mapped += ('\nFINAL RESPONSE CONTRACT: Your final message must contain ONLY a JSON object matching '
               + layout['reference'] + '/formal-response-schema.json. Do not wrap it in Markdown. '
               'The trusted controller collects this original final message; do not write a private response file.\n')
    if staged_images:
        mapped += '\nEvidence images:\n' + '\n'.join(destination for original, destination in mappings
                                                      if Path(original).is_file() and str(original) in {str(Path(p).resolve()) for p in images}) + '\n'
    prompt_path = stage / 'prompt.txt'
    prompt_path.write_text(mapped, encoding='utf-8')
    schema_path = stage / 'response-schema.json'
    write_json_atomic(schema_path, response_schema or RESPONSE_SCHEMA)
    independent = bool(fresh or readonly)
    session = (independent_session_id if retain_independent_session else None) if independent else worker.session_id
    state_key = context['role'] + ('-independent' if independent else '-persistent')
    session_directory = project / '.benchmark-sandbox/sessions' / client / state_key
    session_record = session_directory / 'current.json'
    session_source = None
    if session is not None:
        from .formal_state import session_id as validate_session_id
        session = validate_session_id(session)
        session_record = session_directory / (session + '.json')
        if not session_record.is_file():
            raise ValueError('The native session has no saved sandbox state; it cannot be silently restarted')
        saved = _json(session_record)
        if saved.get('session_id') != session:
            raise ValueError('The requested native session does not match this project and role')
        if saved.get('author_visual_policy', FULL) != visual_policy:
            raise ValueError('The native session visual policy differs from this turn; use a fresh session')
        source_path = Path(saved['session_state_path']).resolve(strict=True)
        if not source_path.is_relative_to(project):
            raise ValueError('Native session state must belong to this experiment; cross-project resume is forbidden')
        session_source = str(source_path)
    request = {
        'client': client, 'runtime_profile': str(runtime), 'prompt_file': str(prompt_path),
        'work_source': str(work), 'reference_source': str(reference),
        'readonly': bool(readonly), 'response_schema_file': str(schema_path),
        'images': staged_images, 'session_state_source': session_source, 'session_id': session,
        # Kimi's CLI worker keeps the requested effort aside; the sandbox enforces it in the turn config.
        'reasoning_effort': (getattr(worker, 'requested_reasoning_effort', None)
                             if client in ('kimi', 'claude') or adapter_spec is not None
                             else worker.reasoning_effort), 'model': worker.model,
        'context_window': getattr(worker, 'context_window', None),
        'output_dir': str(transport_output), 'role': context['role'],
        'public_events_path': str(output / 'events.jsonl'),
        'parent_stop_file': context.get('stop_file') or os.environ.get('CADHARNESS_SANDBOX_STOP_FILE'),
        'author_visual_policy': visual_policy,
    }
    if native_visual_capability is not None:
        request['native_visual_capability'] = native_visual_capability
    if adapter_spec is not None:
        request['adapter'] = adapter_spec
    request_path = stage / 'request.json'
    write_json_atomic(request_path, request)
    write_json_atomic(private / 'sandbox-grants.json', {
        'client': client, 'role': context['role'], 'work_source': str(source) if source else None,
        'readonly': bool(readonly), 'runtime_profile': str(runtime), 'guest_layout': layout,
        'other_projects_granted': False, 'session_source': session_source,
    })
    return {'request': request_path, 'output': transport_output, 'source': source,
            'project': project, 'session_record': session_record, 'independent': independent,
            'session_directory': session_directory,
            'mappings': mappings, 'readonly': readonly, 'author_visual_policy': visual_policy,
            'original_copies': original_copies, 'guest_work': layout['work'],
            'guest_reference': layout['reference']}


def _same_content(left, right):
    if left.stat().st_size != right.stat().st_size:
        return False
    with left.open('rb') as a, right.open('rb') as b:
        while block := a.read(1024 * 1024):
            if block != b.read(len(block)):
                return False
        return not b.read(1)


def _publish_work(source, destination, *, seed=None, complete=False, original_copies=None,
                  guest_work=None, relocation_private=None):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    seed = Path(seed).resolve() if seed is not None else None
    selected = []
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise ValueError('A sandbox export contains a symbolic link')
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        if any(part in _OMIT for part in relative.parts) or exclude_work_path(relative):
            continue
        target = destination / relative
        if target.is_symlink() or any(parent.is_symlink() for parent in target.parents if parent != destination and parent.is_relative_to(destination)):
            raise ValueError('The host output changed to a symbolic link')
        if seed is not None:
            original = seed / relative
            unfiltered = original_copies / relative if original_copies is not None else original
            comparison = unfiltered if unfiltered.is_file() else original
            if original.is_file():
                if not target.is_file() or not _same_content(target, comparison):
                    raise ValueError('The host design changed during the sandbox turn')
                # Unchanged by the agent: the host already holds these bytes (its own
                # unfiltered original when the staged copy was filtered or relocated).
                # Not rewriting it also keeps a cached mesh shared with earlier revisions.
                if _same_content(path, original):
                    continue
            elif target.exists():
                raise ValueError('A host file appeared during the sandbox turn')
        selected.append((path, target))
    deletions = []
    if complete and seed is not None:
        for original in seed.rglob('*'):
            if not original.is_file():
                continue
            relative = original.relative_to(seed)
            if (any(part in _OMIT for part in relative.parts) or exclude_work_path(relative)
                    or (source / relative).is_file()):
                continue
            target = destination / relative
            if target.is_symlink() or any(parent.is_symlink() for parent in target.parents if parent != destination and parent.is_relative_to(destination)):
                raise ValueError('The host output changed to a symbolic link')
            if target.exists():
                unfiltered = original_copies / relative if original_copies is not None else original
                comparison = unfiltered if unfiltered.is_file() else original
                if not target.is_file() or not _same_content(target, comparison):
                    raise ValueError('The host design changed during the sandbox turn')
                deletions.append(target)
    if guest_work is not None and relocation_private is None:
        raise ValueError('Draft publication requires a private relocation record')
    destination.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix='.sandbox-publish-', dir=destination.parent))
    backups = {}
    created = []
    keep_backups = False

    def remember(target):
        if target in backups:
            return
        if target.exists():
            backup = scratch / f'old-{len(backups)}'
            os.link(target, backup, follow_symlinks=False)
            backups[target] = backup
        else:
            backups[target] = None

    def install_document(path, data):
        # Relocation may also update a previously unchanged draft. Never
        # truncate a file shared with a previous revision or our rollback link.
        temporary = scratch / 'document'
        temporary.write_bytes(data)
        shutil.copymode(path, temporary)
        remember(path)
        temporary.replace(path)

    try:
        # Finish all bulk writes before changing any host file.
        for index, (path, target) in enumerate(selected):
            with path.open('rb') as incoming, (scratch / str(index)).open('xb') as stream:
                shutil.copyfileobj(incoming, stream, length=1024 * 1024)
        for index, (_, target) in enumerate(selected):
            missing = []
            parent = target.parent
            while not parent.exists():
                missing.append(parent)
                parent = parent.parent
            for folder in reversed(missing):
                folder.mkdir()
                created.append(folder)
            remember(target)
            (scratch / str(index)).replace(target)
        for target in deletions:
            remember(target)
            target.unlink()
        if guest_work is not None:
            from .formal_relocation import relocate_draft_inputs
            private = Path(relocation_private)
            relocate_draft_inputs(destination, mappings=[(guest_work, destination)],
                originals=private / 'draft-publish-originals', install=install_document,
                report_path=private / 'draft-publish-relocation.json', rebind=True)
    except BaseException:
        try:
            for target, backup in reversed(backups.items()):
                if backup is None:
                    target.unlink(missing_ok=True)
                else:
                    backup.replace(target)
            for folder in reversed(created):
                folder.rmdir()
        except OSError as error:
            keep_backups = True
            raise RuntimeError(f'Publication rollback incomplete; preserve {scratch}') from error
        raise
    finally:
        if not keep_backups:
            shutil.rmtree(scratch, ignore_errors=True)


def _adapter(context, client):
    """The adapter spec the installed configuration names for a client that is not built in, else None."""
    from . import agent_adapter
    if client in agent_adapter.BUILT_IN:
        return None
    spec = agent_adapter.configured(Path(context['config_path']).resolve(strict=True)).get(client)
    if spec is None:
        raise ValueError('No installed agent adapter for ' + client)
    agent_adapter.register(client, spec)
    return spec


def _events(path, client):
    session, usage, completed = None, {}, False
    if not path.is_file():
        return session, usage, completed
    from . import agent_adapter
    if client not in agent_adapter.BUILT_IN:
        return agent_adapter.turn_outcome(path)
    if client == 'dsh':
        from .dsh_events import session as dsh_session, outcome
        from .formal_state import original_events
        events = original_events(path, allow_incomplete=True)
        if not events:
            return session, usage, completed
        result = outcome(events)
        return dsh_session(events), result['usage'], result['completed']
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if client == 'codex':
            if event.get('type') == 'thread.started':
                session = event.get('thread_id')
            elif event.get('type') == 'turn.completed':
                completed = True
                usage = event.get('usage') or {}
            elif event.get('type') == 'turn.failed':
                completed = False
        elif client == 'kimi':
            if event.get('type') == 'session.resume_hint':
                session, completed = event.get('session_id'), True
            elif event.get('type') in ('error', 'turn.failed') or event.get('is_error') is True:
                completed = False
        else:
            from ..cold_start.cursor_worker import session_id_from_event
            session = session_id_from_event(event) or session
            if event.get('type') == 'result':
                completed = not event.get('is_error', False) and event.get('subtype') not in ('error', 'failed')
                usage = event.get('usage') or usage
    return session, usage, completed


def _host_paths(value, mappings):
    if isinstance(value, str):
        return _replace_paths(value, [(guest, Path(host).as_posix()) for host, guest in mappings])
    if isinstance(value, list):
        return [_host_paths(item, mappings) for item in value]
    if isinstance(value, dict):
        return {key: _host_paths(item, mappings) for key, item in value.items()}
    return value


def _provider_error(receipt):
    error = receipt.get('provider_error')
    if not isinstance(error, dict) or not isinstance(error.get('kind'), str) or not isinstance(error.get('message'), str):
        return None
    return {key: error[key] for key in ('kind', 'message', 'needs_external_action', 'recoverable') if key in error}


def _visual_output_audit(directory):
    """Inspect returned work only; this does not classify native tool attempts."""
    directory = Path(directory)
    findings = []
    inspected = 0
    if not directory.is_dir():
        findings.append({'path': '.', 'reason': 'export_missing'})
    for path in sorted(directory.rglob('*')):
        if not path.is_file() and not path.is_symlink():
            continue
        relative = path.relative_to(directory).as_posix()
        if path.is_symlink():
            findings.append({'path': relative, 'reason': 'uninspectable_link'})
            continue
        inspected += 1
        if is_visual_artifact(path):
            findings.append({'path': relative, 'reason': 'visual_artifact'})
        elif path.suffix.lower() in {'.json', '.txt', '.md', '.log', '.jsonl'}:
            try:
                text = path.read_text(encoding='utf-8')
                value = text
                if path.suffix.lower() == '.json':
                    try:
                        value = json.loads(text)
                    except ValueError:
                        # Redirected console output can be empty or partial JSON.
                        # Canonical contracts are validated separately; this audit
                        # only checks for retained visual payloads.
                        pass
                # A text reference is not evidence that a render/view happened.
                # Only retained visual payloads block publication here.
                serialized = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
                if re.search(r'data:(?:image|video)/|<(?:svg|canvas|img|video)\b', serialized, re.I):
                    findings.append({'path': relative, 'reason': 'visual_payload'})
            except (ValueError, OSError, UnicodeError):
                findings.append({'path': relative, 'reason': 'uninspectable_payload'})
    return {'scope': 'returned_workspace_artifacts_only', 'files_inspected': inspected,
            'findings': findings, 'publication_blocked': bool(findings)}


def _public_receipt(receipt):
    keys = ('schema_version', 'backend', 'client', 'status', 'passed', 'cleanup_confirmed',
            'response_valid', 'client_completed', 'artifacts_released', 'work_export_complete',
            'session_id', 'session_state_preserved', 'interruption_recovery', 'timer_owner',
            'requested_model', 'requested_context_window', 'requested_reasoning_effort', 'model_binding_error',
            'author_visual_policy')
    value = {key: receipt[key] for key in keys if key in receipt}
    binding = receipt.get('observed_model_binding')
    if isinstance(binding, dict):
        value['observed_model_binding'] = {key: binding[key] for key in
            ('verified', 'model', 'context_window', 'effective_input_window', 'reasoning_effort', 'reason', 'session_id', 'turn_id') if key in binding}
    provider_error = _provider_error(receipt)
    if provider_error is not None:
        value['provider_error'] = provider_error
    native_visual = receipt.get('native_visual_guard')
    if isinstance(native_visual, dict):
        value['native_visual_guard'] = {key: native_visual[key] for key in
            ('schema_version','policy','scope','native_hook_calls_observed','blocked_calls',
             'native_capability_verified','universal_program_analysis_claimed') if key in native_visual}
    if isinstance(receipt.get('visual_output_audit'), dict):
        value['visual_output_audit'] = receipt['visual_output_audit']
    value['private_evidence_retained'] = bool(receipt)
    return value


def run_turn(worker, workspace, prompt, output_dir, timeout_seconds, *, images=(), readonly=False,
             fresh=False, response_schema=None, retain_independent_session=False,
             independent_session_id=None):
    from .formal_transport import start_turn, request_stop
    from ..cold_start.worker import RESPONSE_SCHEMA
    from ..slim_harness.construction import construction_requested
    from ..slim_harness.construction_worker import communicate_budgeted
    from ..slim_harness.construction_budget import BudgetExhausted
    from ..slim_harness.budget import ActiveBudgetExhausted, ObservedWaitRecoveryRequired
    from ..cold_start.cursor_worker import _schema_valid
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / 'prompt.txt').write_text(prompt, encoding='utf-8')
    started = time.monotonic()
    process = plan = None
    active_path = None
    active = None
    error = None
    pending_budget_error = None
    receipt = {}
    context = worker.benchmark_sandbox_context
    effective_visual_policy = FULL
    controller = getattr(worker, 'budget_controller', None)
    try:
        effective_visual_policy = _visual_policy(context)
        plan = prepare_turn(worker, workspace, prompt, output, images=images, readonly=readonly,
                            fresh=fresh, response_schema=response_schema,
                            retain_independent_session=retain_independent_session,
                            independent_session_id=independent_session_id)
        process = start_turn(plan['request'], plan['output'])
        stop_file = context.get('stop_file') or os.environ.get('CADHARNESS_SANDBOX_STOP_FILE')
        if stop_file:
            import psutil
            active_path = Path(str(stop_file) + '.active.json')
            active = {'workflow_pid': os.getpid(), 'workflow_started_at_epoch': psutil.Process().create_time(),
                      'stop_file': str(Path(stop_file).resolve()), 'controller_pid': process.pid,
                      'output': str(plan['output']), 'status': 'running'}
            write_json_atomic(active_path, active)
        events = output / 'events.jsonl'
        if construction_requested(plan['project']):
            communicate_budgeted(process, None, timeout_seconds, plan['project'], events)
        elif controller is not None:
            controller.worker_observer_pid = process.pid
            controller.save()
            while process.poll() is None:
                remaining = controller.worker_remaining(timeout_seconds, started)
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(process.args, timeout_seconds)
                try:
                    process.communicate(timeout=min(.5, remaining))
                except subprocess.TimeoutExpired:
                    pass
            controller.refresh_worker_observations()
        else:
            process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        error = {'kind': 'timeout', 'message': 'The Harness stopped this sandbox turn at its time limit.'}
    except (BudgetExhausted, ActiveBudgetExhausted) as exc:
        pending_budget_error = exc
        error = {'kind': 'timeout', 'message': 'The Harness project budget ended this sandbox turn.'}
    except ObservedWaitRecoveryRequired as exc:
        error = {'kind': 'resource_observation', 'message': str(exc), 'needs_external_action': True}
    except Exception as exc:
        error = {'kind': 'sandbox', 'message': 'Formal sandbox launch failed: ' + type(exc).__name__,
                 'needs_external_action': True}
    finally:
        if process is not None and process.poll() is None:
            request_stop(process)
            try:
                process.communicate(timeout=FORMAL_CONTROLLER_STOP_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
                error = {'kind': 'cleanup', 'message': 'The sandbox controller did not confirm cleanup.',
                         'needs_external_action': True}
        if plan is not None:
            result_path = plan['output'] / 'formal-receipt.json'
            if result_path.is_file():
                receipt = _json(result_path)
            for name in ('events.jsonl', 'stderr.log', 'response.json'):
                path = plan['output'] / name
                if path.is_file() and not (name == 'events.jsonl' and (output / name).is_file()):
                    shutil.copyfile(path, output / name)
        if active_path is not None:
            write_json_atomic(active_path, {**active, 'status': 'stopped' if process.poll() is not None else 'cleanup_unconfirmed',
                                           'controller_returncode': process.returncode})
    if controller is not None:
        controller.refresh_worker_observations()
    if (plan is not None and effective_visual_policy == WORKER_NO_VISUALS
            and receipt.get('cleanup_confirmed') is True and receipt.get('artifacts_released') is True):
        audit = _visual_output_audit(receipt.get('exported_work_path') or plan['output'] / 'exported-work')
        receipt['visual_output_audit'] = audit
        if audit['publication_blocked']:
            receipt['artifacts_released'] = False
            receipt['status'] = 'no_visual_violation'
            receipt['passed'] = False
            error = {'kind': 'no_visual_violation', 'needs_external_action': True,
                     'message': 'Returned work contains visual or uninspectable output; host publication was refused.'}
    published = False
    if plan is not None and receipt.get('cleanup_confirmed') is True and receipt.get('artifacts_released') is True:
        if not readonly and plan['source'] is not None:
            _publish_work(receipt.get('exported_work_path') or plan['output'] / 'exported-work', plan['source'],
                          seed=plan['request'].parent / 'work', complete=receipt.get('work_export_complete') is True,
                          original_copies=plan.get('original_copies'), guest_work=plan['guest_work'],
                          relocation_private=plan['request'].parent.parent)
            published = True
    if plan is not None and receipt.get('cleanup_confirmed') is True:
        # The sandbox has stopped and publication is final: the staged input, the
        # sandbox's own directory and the export no longer need three full copies.
        from .formal_storage import release_turn_copies
        release_turn_copies(plan['request'].parent.parent, transport_output=plan['output'],
            stage=plan['request'].parent, design=plan.get('source'),
            exported=receipt.get('exported_work_path') or plan['output'] / 'exported-work',
            guest_work=plan.get('guest_work'), guest_reference=plan.get('guest_reference'),
            published=published, readonly=readonly)
    session, usage, completed = _events(output / 'events.jsonl', context['client'])
    retained = None
    if (session and plan is not None and receipt.get('session_state_path')
            and receipt.get('cleanup_confirmed') is True and receipt.get('status') != 'configuration_error'
            and not receipt.get('visual_output_audit', {}).get('publication_blocked')):
        state_path = Path(receipt['session_state_path']).resolve(strict=True)
        if not state_path.is_relative_to(plan['output']):
            raise ValueError('Session export is outside this owned turn')
        if receipt.get('session_id') != session:
            raise ValueError('Saved native session does not match the actual original-client event')
        if not plan['independent'] or retain_independent_session:
            plan['session_record'].parent.mkdir(parents=True, exist_ok=True)
            record = {'session_id': session, 'session_state_path': str(state_path),
                      'author_visual_policy': plan['author_visual_policy']}
            write_json_atomic(plan['session_directory'] / (session + '.json'), record)
            write_json_atomic(plan['session_directory'] / 'current.json', record)
            retained = session
    if retained and not (fresh or readonly):
        worker.session_id = retained
    response = {}
    if error is None and _provider_error(receipt) is not None:
        error = _provider_error(receipt)
    elif error is None and (receipt.get('status') == 'controller_failed' or receipt.get('cleanup_confirmed') is not True):
        backend = receipt.get('backend_receipt') or {}
        refused = backend.get('adapter_error')
        error = {'kind': 'sandbox', 'needs_external_action': True,
                 'message': ('The agent adapter refused the turn: ' + refused) if isinstance(refused, str) else
                            backend.get('input_size_error') or
                            'Sandbox execution or cleanup failed; preserve the turn for runtime repair.'}
    elif error is None and (receipt.get('configuration_error') or {}).get('code') == 'NATIVE_VISUAL_AUDIT_UNVERIFIED':
        error = {'kind': 'visual_policy_configuration', 'needs_external_action': True,
                 'message': 'The native author visual guard did not provide a valid audit; this turn is withheld.'}
    elif error is None and receipt.get('status') == 'configuration_error':
        error = {'kind': 'model_configuration',
                 'message': receipt.get('model_binding_error') or 'The original client model or reasoning setting could not be verified against this formal task.',
                 'needs_external_action': True}
    if error is None:
        try:
            if process is None or process.returncode != 0 or receipt.get('client_completed') is not True or receipt.get('cleanup_confirmed') is not True:
                raise ValueError('Original client completion and cleanup are required')
            response = _json(output / 'response.json')
            if not _schema_valid(response, response_schema or RESPONSE_SCHEMA, completed=completed):
                raise ValueError('The original client did not produce the required response')
            write_json_atomic(output / 'response.native.json', response)
            response = _host_paths(response, plan['mappings'])
        except (OSError, ValueError, TypeError) as exc:
            error = {'kind': 'response', 'message': str(exc)}
    if error is not None:
        error['cleanup_confirmed'] = receipt.get('cleanup_confirmed') is True
        error['cleanup_confirmation_pending'] = receipt.get('cleanup_confirmed') is not True
        if receipt.get('cleanup_confirmed') is True:
            error['survivor_pids'] = []
        response = {'status': 'provider_error', 'summary': error['message'],
                    'evidence_paths': [], 'issues': [error['message']], 'provider_error': error}
    write_json_atomic(output / 'response.json', response)
    elapsed = time.monotonic() - started
    receipt['author_visual_policy'] = effective_visual_policy
    public_receipt = _public_receipt(receipt)
    write_json_atomic(output / 'sandbox-receipt.json', public_receipt)
    write_json_atomic(output / 'timing.segments.json', {
        'schema_version': 'slim_timing_segments_v1', 'wall_seconds': elapsed,
        'observed_work_seconds': getattr(controller, '_worker_work_total', 0.0),
        'observed_wait_seconds': getattr(controller, '_worker_wait_total', 0.0),
        'unclassified_provider_seconds': elapsed, 'timer_owner': 'harness',
        'sandbox_receipt': str(output / 'sandbox-receipt.json'),
    })
    result = {**response, 'session_id': retained or independent_session_id or worker.session_id,
              'usage': usage, 'exit_code': process.returncode if process else None,
              'elapsed_seconds': elapsed, 'sandbox': public_receipt}
    if retain_independent_session:
        result.update(observed_session_id=session, requested_independent_session_id=independent_session_id,
                      process_pid=process.pid if process else None, partial_response_path=None)
    if pending_budget_error is not None:
        raise pending_budget_error
    return result
