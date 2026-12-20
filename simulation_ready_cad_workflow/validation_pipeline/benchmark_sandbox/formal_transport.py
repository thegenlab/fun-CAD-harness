"""Harness-owned turns through the existing isolated original-client backends."""
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import subprocess
import sys
import threading
import uuid

from .execution import HarnessControl
from .formal_state import load_seed, observed_session, original_events


def _profile(value):
    return dict(value) if isinstance(value, dict) else json.loads(Path(value).read_text(encoding='utf-8'))


def backend_profile(profile):
    """Remove only transport path labels; sandbox grants remain backend-owned."""
    return {key: value for key, value in profile.items()
            if key not in {'cad_python', 'chrono_python', 'chrono_image', 'chrono_image_sha256'}}


def adapter_of(client, spec=None):
    """The agent adapter of a client that is not built in (registered here from its spec), else None."""
    from . import agent_adapter
    if spec is not None and client not in agent_adapter.BUILT_IN:
        return agent_adapter.register(client, spec)
    return agent_adapter.get(client)


def normalize_request(request, profile=None):
    value = dict(request)
    adapter = adapter_of(value.get('client'), value.get('adapter') or (profile or {}).get('adapter'))
    if value.get('client') not in {'codex', 'cursor', 'dsh', 'kimi', 'claude'} and adapter is None:
        raise ValueError('A supported original client is required')
    role = value.get('role') or ('reviewer' if value.get('readonly') else 'author')
    from .native_visual_hook import requested
    if requested(value) and (value['client'] != 'codex' or role != 'author'):
        raise ValueError('The no-visual author profile requires original Codex')
    if value['client'] in {'codex', 'dsh', 'kimi', 'claude'} or adapter is not None and adapter.reasoning_effort_supported:
        if value.get('reasoning_effort') is None:
            value['reasoning_effort'] = 'medium' if role == 'reviewer' else 'high'
            value['reasoning_effort_source'] = 'role_default'
        else:
            value['reasoning_effort_source'] = 'explicit'
        if value.get('model') is None and profile is not None and profile.get('codex_default_model'):
            value['model'] = profile['codex_default_model']
    else:
        value['reasoning_effort'] = None
        value['reasoning_effort_source'] = 'encoded_in_selected_model; no_independent_flag'
    return value


def describe_layout(runtime_profile, output_dir, client, readonly=False):
    """Describe exact guest paths without reading accounts or starting a runtime."""
    profile = _profile(runtime_profile)
    backend = profile['backend']
    from .policy import _posix_path
    for key in ('cad_python', 'chrono_python'):
        if profile.get(key) is not None:
            _posix_path(profile[key], key)
    output = Path(output_dir).resolve()
    from .agent_adapter import BACKEND as ADAPTER_BACKEND
    if backend == ADAPTER_BACKEND:
        if adapter_of(client, profile.get('adapter')) is None:
            raise ValueError('The agent adapter profile names no adapter for this client')
        root = str(output / 'backend-run')
        return {'root': root, 'work': root + '/work', 'reference': root + '/reference',
                'task': root + '/input', 'cwd': root + ('/response-work' if readonly else '/work'),
                'cad_python': profile['cad_python'], 'chrono_python': profile['chrono_python']}
    if client not in {'codex', 'cursor', 'dsh', 'kimi', 'claude'}:
        raise ValueError('A supported original client is required')
    if backend == 'local_wsl':
        identity = uuid.uuid5(uuid.NAMESPACE_URL, str(output)).hex
        root = str(PurePosixPath(profile['staging_root']).parent / ('formal-' + identity))
        return {'root': root, 'work': root + '/work', 'reference': root + '/reference',
            'task': root + '/task', 'cwd': root + ('/response-work' if readonly else '/work'),
            'cad_python': profile.get('cad_python', '/cadharness-benchmark-sandbox/cad-runtime-20260929/bin/cad-python'),
            'chrono_python': profile.get('chrono_python')}
    root = str(output / 'backend-run')
    if backend in {'cpu_native_dsh', 'cpu_native_cursor', 'cpu_native_kimi', 'cpu_native_claude'}:
        if client != {'cpu_native_dsh': 'dsh', 'cpu_native_cursor': 'cursor', 'cpu_native_kimi': 'kimi',
                      'cpu_native_claude': 'claude'}[backend]:
            raise ValueError('The native CPU runtime does not support this original client')
        return {'root': root, 'work': root + '/work', 'reference': root + '/reference',
                'task': root + '/input', 'cwd': root + ('/response-work' if readonly else '/work'),
                'cad_python': profile['cad_python'], 'chrono_python': profile['chrono_python']}
    if backend == 'cpu_native_codex':
        if client != 'codex':
            raise ValueError('The native CPU composition supports original Codex')
        return {'root': root, 'work': root + '/work', 'reference': root + '/reference',
            'task': root + '/input', 'cwd': root + ('/response-work' if readonly else '/work'),
            'cad_python': profile.get('cad_python', '/home/user/harness-runtime/bin/cad-python'),
            'chrono_python': profile.get('chrono_python', '/home/user/harness-runtime/bin/chrono-python')}
    if backend not in {'hpc_nsjail_guest', 'cpu_srt_guest'} or backend == 'cpu_srt_guest' and client != 'cursor':
        raise ValueError('Unsupported formal runtime profile')
    work = '/work' if client == 'codex' else '/home/agent/work'
    return {'root': root, 'work': work, 'reference': '/reference', 'task': '/task',
        'cwd': '/response-work' if readonly else work, 'cad_python': profile.get('cad_python', '/usr/bin/cad-python'),
        'chrono_python': profile.get('chrono_python')}


class TurnProcess(subprocess.Popen):
    """Popen ownership with graceful cross-platform cancellation of its backend."""
    def __init__(self, args, *, cancel_file, **kwargs):
        self.cancel_file = Path(cancel_file)
        self.sandbox_stop_path = str(self.cancel_file)
        super().__init__(args, **kwargs)

    def terminate(self):
        if self.poll() is None:
            self.cancel_file.touch(exist_ok=True)

    def send_signal(self, sig):
        if sig in (signal.SIGTERM, signal.SIGINT):
            self.terminate()
        else:
            super().send_signal(sig)


def request_stop(process):
    """Ask only this owned transport to set its Harness cancellation Event."""
    marker = getattr(process, 'sandbox_stop_path', None)
    if marker is None:
        raise ValueError('This process has no registered sandbox stop endpoint')
    if process.poll() is None:
        Path(marker).touch(exist_ok=True)


def start_turn(request_path, output_dir):
    """Start one owned controller on the already selected Harness host."""
    request_path = Path(request_path).resolve(strict=True)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'transport-started.json').exists():
        raise FileExistsError('Formal transport output is already reserved')
    with (output / 'transport-started.json').open('x', encoding='utf-8') as stream:
        json.dump({'request_path': str(request_path), 'timer_owner': 'harness'}, stream)
    with (output / 'stderr.log').open('xb') as errors:
        return TurnProcess([sys.executable, '-u', '-m', __name__, '--request', str(request_path),
            '--output', str(output)], cancel_file=output / 'cancel-requested', stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=errors, text=True, encoding='utf-8',
            cwd=str(Path(__file__).resolve().parents[3]),
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def _copy_tree(source, destination):
    source, destination = Path(source).resolve(strict=True), Path(destination)
    if destination.exists():
        raise FileExistsError('Formal output is exclusive')
    if any(path.is_symlink() for path in source.rglob('*')):
        raise ValueError('Formal handoffs accept ordinary source trees')
    shutil.copytree(source, destination)


def _formal_config(request, layout, session_seed, home):
    reference = Path(request['reference_source']).resolve(strict=True)
    images = []
    for value in request.get('images', []):
        relative = Path(value).resolve(strict=True).relative_to(reference)
        images.append(layout['reference'] + '/' + relative.as_posix())
    return {'session_id': request.get('session_id'), 'session_seed': session_seed,
        'response_schema': layout['reference'] + '/formal-response-schema.json',
        'response_file': home + '/response.json', 'images': images,
        'readonly': bool(request.get('readonly')),
        'context_window': request.get('context_window'),
        'author_visual_policy': request.get('author_visual_policy', 'full'),
        'native_visual_capability': request.get('native_visual_capability')}


def _local(request, profile, output, cancel, report):
    from .agent import _entry
    from .agent_spec import load_agent_spec
    from .agents.runtime import compile_job, load_runtime_profile
    from .agents.staging import stage_task
    layout = describe_layout(profile, output, request['client'], request.get('readonly', False))
    profile = {**backend_profile(profile), 'staging_root': layout['root']}
    profile_path = output / 'runtime.json'
    _save(profile_path, profile)
    runtime = load_runtime_profile(profile_path, request['client'])
    source = output / 'sources'
    source.mkdir()
    _copy_tree(request['reference_source'], source / 'reference')
    shutil.copyfile(request['response_schema_file'], source / 'reference/formal-response-schema.json')
    (source / 'task').mkdir()
    shutil.copyfile(request['prompt_file'], source / 'task/PROMPT.md')
    mounts = [
        {'source': request['work_source'], 'target': layout['work'], 'access': 'read' if request.get('readonly') else 'write'},
        {'source': str(source / 'reference'), 'target': layout['reference'], 'access': 'read'},
        {'source': str(source / 'task'), 'target': layout['task'], 'access': 'read'}]
    if request.get('readonly'):
        (source / 'response-work').mkdir()
        mounts.append({'source': str(source / 'response-work'), 'target': layout['cwd'], 'access': 'write'})
    spec_path = source / 'task.json'
    task = {'schema_version': 1, 'client': request['client'], 'mounts': mounts,
        'cwd': layout['cwd'], 'prompt_file': str(source / 'task/PROMPT.md'), 'timeout_seconds': None,
        'model': request['model']}
    if request['client'] == 'codex':
        task['reasoning_effort'] = request['reasoning_effort']
    _save(spec_path, task)
    job = compile_job(load_agent_spec(spec_path), runtime, output / 'backend',
        harness_control=HarnessControl(cancel), cancel_event=cancel)
    config = job['config']
    session_seed = config['controller_parent'] + '/session-seed'
    config['formal_turn'] = _formal_config(request, layout, session_seed, config['srt_output'] + '/private-home')
    job['session_state_source'] = request.get('session_state_source')
    job['run_root'] = str(output / 'backend')
    Path(job['run_root']).mkdir()
    _save(Path(job['run_root']) / 'launch-started.json', {'timer_owner': 'harness', 'formal': True})
    stage_task(job)
    release = threading.Event()
    def observe(event):
        if event.get('type') == 'ready' and event.get('pre_model_ready') is True:
            release.set()
        report(event)
    receipt = _entry(request['client'])(job, input_release_event=release, cancel_event=cancel, report=observe)
    _save(output / 'backend/receipt.json', receipt)
    return {'receipt': receipt, 'events': output / 'backend/evidence' / request['client'] / 'events.jsonl',
        'work': output / 'backend/outputs/mount-0', 'session': output / 'backend/session-state',
        'response': output / 'backend/evidence' / request['client'] / 'response.json',
        'native_visual_audit': output / 'backend/evidence' / request['client'] / 'client-result.json'}


def _native_cpu(request, profile, output, cancel, report):
    from .remote.cpu.native_codex import prepare_cpu_codex, run_prepared
    layout = describe_layout(profile, output, request['client'], request.get('readonly', False))
    source = output / 'sources'
    source.mkdir()
    _copy_tree(request['reference_source'], source / 'reference')
    shutil.copyfile(request['response_schema_file'], source / 'reference/formal-response-schema.json')
    (source / 'input').mkdir()
    shutil.copyfile(request['prompt_file'], source / 'PROMPT.md')
    task = {'schema_version': 1, 'client': 'codex', 'input_directory': str(source / 'input'),
        'reference_directory': str(source / 'reference'), 'prompt_file': str(source / 'PROMPT.md'),
        'newremote_run_root': layout['root'], 'timeout_seconds': None, 'model': request['model']}
    _save(source / 'task.json', task)
    profile = backend_profile(profile)
    prepare_cpu_codex(source / 'task.json', output / 'bundle', planned_runtime=profile, formal=True)
    formal = _formal_config(request, layout, layout['root'] + '/controller/session-seed',
        layout['root'] + '/controller/srt/private-home')
    formal.update(work_source=request['work_source'], session_state_source=request.get('session_state_source'),
        reasoning_effort=request['reasoning_effort'])
    receipt = run_prepared(output / 'bundle', profile, cancel_event=cancel,
        harness_control=HarnessControl(cancel), formal_turn=formal, report=report)
    root = Path(layout['root'])
    return {'receipt': receipt, 'events': root / 'public/evidence/events.jsonl',
        'work': root / 'public/work', 'session': root / 'session-state', 'response': root / 'public/evidence/response.json',
        'native_visual_audit': root / 'public/evidence/client-result.json'}


def _codex_provider_error(events):
    """Keep native terminal failures distinct from a malformed final response."""
    message = None
    for event in events:
        if event.get('type') == 'turn.completed':
            message = None
        elif event.get('type') in {'error', 'turn.failed'}:
            error = event.get('error') if event.get('type') == 'turn.failed' else event.get('message')
            if isinstance(error, dict):
                error = error.get('message') or json.dumps(error, ensure_ascii=False)
            if isinstance(error, str) and error:
                message = error
    if message is None:
        return None
    lowered = message.lower()
    if any(term in lowered for term in ('unauthorized', 'authentication', 'token_revoked',
                                        'refresh token', 'sign in again', 'invalid_api_key', '401')):
        return {'kind': 'auth', 'message': message, 'needs_external_action': True}
    return {'kind': 'provider', 'message': message}


def terminal_json(text):
    """The final message's JSON object.

    Some clients (Kimi) end with a sentence such as 'Returning the required JSON.' before the
    object, or wrap it in a ```json fence. Accept exactly one trailing object that runs to the
    end of the message; the caller still validates it against the response schema.
    """
    try:
        return json.loads(text)
    except ValueError:
        pass
    body = text.rstrip()
    if body.endswith('```'):
        body = body[:-3].rstrip()
    decoder = json.JSONDecoder()
    for index, char in enumerate(body):
        if char != '{':
            continue
        try:
            value, end = decoder.raw_decode(body, index)
        except ValueError:
            continue
        if isinstance(value, dict) and not body[end:].strip():
            return value
    # Cursor appends a late reply (e.g. to a background task's completion notice) to the
    # same final message after the object, sometimes with a summary sentence before it
    # (A2 BM03). Accept the last complete object carrying the response's 'status' field;
    # the caller's schema check still decides whether it is a valid response.
    found = None
    for index, char in enumerate(text):
        if char != '{':
            continue
        try:
            value, _ = decoder.raw_decode(text, index)
        except ValueError:
            continue
        if isinstance(value, dict) and 'status' in value:
            found = value
    if found is not None:
        return found
    raise ValueError('The final message holds no trailing JSON object')


def _terminal_response(client, events):
    if adapter_of(client) is not None:
        from .agent_adapter import terminal_response
        return terminal_response(events)
    if client == 'dsh':
        from .dsh_events import outcome
        result = outcome(events)
        return result['text'] if result['completed'] else None
    if client == 'kimi':
        if not any(event.get('type') == 'session.resume_hint' for event in events):
            return None
        final = None
        for event in events:
            if event.get('role') == 'assistant':
                content = event.get('content')
                if isinstance(content, list):
                    content = ''.join(part.get('text', '') for part in content
                                      if isinstance(part, dict) and part.get('type') == 'text')
                final = None if event.get('tool_calls') or not isinstance(content, str) or not content else content
            elif event.get('role') == 'tool':
                final = None
        return final
    if client == 'codex':
        if not any(event.get('type') == 'turn.completed' for event in events):
            return None
        messages = [event['item'].get('text') for event in events if event.get('type') == 'item.completed'
            and event.get('item', {}).get('type') == 'agent_message']
    else:
        results = [event.get('result') for event in events if event.get('type') == 'result'
            and event.get('subtype') == 'success' and event.get('is_error') is False]
        if not results:
            return None
        messages = []
        for event in events:
            if event.get('type') != 'assistant':
                continue
            content = event.get('message', {}).get('content')
            if isinstance(content, str):
                messages.append(content)
            elif isinstance(content, list):
                text = ''.join(part.get('text', '') for part in content if isinstance(part, dict) and part.get('type') == 'text')
                if text:
                    messages.append(text)
        if not messages:
            messages = results
    return messages[-1] if messages else None


def cursor_gateway_binding(request, label, gateway):
    """Cursor gateway mode: the CLI reports the gateway model id, not a Cursor catalogue label.

    The adapter's request record shows what was sent; SRT's strict-ccpool policy is the
    enforcement (it refuses any other model or effort for the gateway host)."""
    summary = (gateway or {}).get('requests') or {}
    adapter = (gateway or {}).get('adapter') or {}
    model = request.get('model')
    effort = adapter.get('effort')
    verified = (bool(label) and label == model and summary.get('messages_requests', 0) > 0
                and set(summary.get('model') or {}) == {model}
                and set(summary.get('effort') or {}) == {effort} and effort is not None
                and set(summary.get('thinking') or {}) == {'adaptive'})
    return {'verified': verified, 'source': 'cursor_gateway_adapter_and_srt_policy', 'model': label,
            'resolved_model_id': label if verified else None, 'reasoning_effort': effort if verified else None,
            'gateway_base_url': (gateway or {}).get('base_url'), 'gateway_requests': summary,
            'requested_model_match': label == model if label and model else None,
            'reason': ('gateway_model_and_effort_applied_on_every_request; SRT strict-ccpool admits only this model and effort'
                       if verified else 'gateway_model_or_effort_unverified')}


def _cursor_label(text):
    """A Cursor model label without its context size ("300K", "1M") and the zero-width marks of some labels."""
    text = re.sub(r'(?<!\S)\d+(?:\.\d+)?[KM](?!\S)', ' ', text.replace('\u200b', ''))
    return ' '.join(text.split())


LOCAL_CURSOR_CATALOGUE = Path(__file__).with_name('cursor_model_catalogue.local.json')   # untracked, per machine


def cursor_model_catalogue(installed=None):
    """(model id -> {display_name, runtime_labels}, sources): the catalogue recorded with this code, then the
    list of the installation's own Cursor CLI (`cursor-agent models`, written by `bench setup -a cursor`), which
    names models released since, then a machine-local, untracked file that may rename or add models
    ({"display_names": {id: label}, "runtime_labels": {id: [label, ...]}})."""
    catalogue = json.loads(Path(__file__).with_name('cursor_model_catalogue.json').read_text(encoding='utf-8'))
    models, sources = catalogue['models'], [catalogue['source']]
    if installed is not None and Path(installed).is_file():
        listed = json.loads(Path(installed).read_text(encoding='utf-8'))
        for key, row in listed['models'].items():
            models[key] = {**models.get(key, {}), 'display_name': row['display_name']}
        sources.append(listed['source'])
    local = LOCAL_CURSOR_CATALOGUE
    if local.is_file():
        overrides = json.loads(local.read_text(encoding='utf-8'))
        for key, name in overrides.get('display_names', {}).items():
            models[key] = {**models.get(key, {}), 'display_name': name}
        for key, extra in overrides.get('runtime_labels', {}).items():
            row = models.setdefault(key, {'display_name': key})
            row['runtime_labels'] = [*row.get('runtime_labels', ()), *extra]
        sources.append(local.name)
    return models, sources


def observed_model_binding(request, state, events, gateway=None, cursor_models=None):
    """Read only this turn's original events and preserved single-session state. `cursor_models` is the
    installation's list of its Cursor CLI's models (cursor_cpu.installed_models)."""
    result = {'verified': False, 'source': None, 'session_id': None, 'turn_id': None,
              'model': None, 'reasoning_effort': None, 'reason': 'native_model_metadata_absent'}
    try:
        if request['client'] == 'dsh':
            from .dsh_events import model_binding
            return model_binding(events, state)
        sid = observed_session(request['client'], events)
        result['session_id'] = sid
        if adapter_of(request['client']) is not None:
            from .agent_adapter import model_binding as adapter_binding
            return {**result, **adapter_binding(adapter_of(request['client']), events, request)}
        if request['client'] == 'kimi':
            from .kimi_cpu import model_binding
            return {**result, **model_binding(state, request)} if state is not None else result
        if request['client'] == 'claude':
            from .claude_cpu import model_binding as claude_binding
            return {**result, **claude_binding(state, events, request)} if state is not None else result
        if request['client'] == 'cursor':
            labels = [event['model'] for event in events if event.get('type') == 'system'
                and event.get('subtype') == 'init' and event.get('session_id') == sid
                and isinstance(event.get('model'), str) and event['model']]
            if gateway is not None:
                return {**result, 'session_id': sid,
                        **cursor_gateway_binding(request, labels[-1] if labels else None, gateway)}
            if labels:
                label = labels[-1]
                models, sources = cursor_model_catalogue(cursor_models)
                matches = [key for key, row in models.items() if row['display_name'] == label or label in row.get('runtime_labels', ())]
                loose = False
                if len(matches) != 1 and label not in models:
                    # The CLI's list and its turns write the context size differently ("Gemini 4 Neon  High"
                    # listed, "Gemini 4 Neon 300K High" reported); compared without it, the match must be unique.
                    matches = [key for key, row in models.items() if _cursor_label(label) in
                               {_cursor_label(name) for name in (row['display_name'], *row.get('runtime_labels', ()))}]
                    loose = True
                resolved = label if label in models else matches[0] if len(matches) == 1 else None
                result.update(verified=resolved is not None, source='native_cursor_system_init', model=label,
                    resolved_model_id=resolved, catalogue_source='; '.join(sources),
                    requested_model_match=resolved == request.get('model') if resolved and request.get('model') else None,
                    reason=('selected_model_resolved_by_recorded_cli_catalogue' if resolved else 'selected_label_id_unverified')
                           + ('; context_size_not_compared' if resolved and loose else '')
                           + '; independent_reasoning_effort_not_reported')
            return result
        if state is None:
            return result
        state = Path(state)
        load_seed(state, 'codex', sid)
        files = list((state / 'codex/sessions').rglob('*.jsonl'))
        if len(files) != 1:
            return result
        data = files[0].read_bytes()
        first = json.loads(data.splitlines()[0])
        if first.get('type') != 'session_meta' or first.get('payload', {}).get('id') != sid:
            result['reason'] = 'native_session_identity_mismatch'
            return result
        current = data
        if request.get('session_id'):
            seed = Path(request['session_state_source'])
            load_seed(seed, 'codex', sid)
            prior = list((seed / 'codex/sessions').rglob('*.jsonl'))
            if len(prior) != 1:
                result['reason'] = 'resumed_turn_boundary_unverified'
                return result
            prefix = prior[0].read_bytes()
            if not data.startswith(prefix):
                result['reason'] = 'resumed_turn_boundary_unverified'
                return result
            current = data[len(prefix):]
        records = []
        lines = current.splitlines()
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                if index == len(lines) - 1 and not current.endswith(b'\n'):
                    break
                raise
        starts = [record['payload'].get('turn_id') for record in records
            if record.get('type') == 'event_msg' and isinstance(record.get('payload'), dict)
            and record['payload'].get('type') == 'task_started']
        contexts = [record['payload'] for record in records if record.get('type') == 'turn_context'
            and isinstance(record.get('payload'), dict)]
        if len(starts) != 1 or not isinstance(starts[0], str) or not starts[0] or not contexts:
            result['reason'] = 'current_turn_context_unverified'
            return result
        native_starts = [record['payload'] for record in records if record.get('type') == 'event_msg'
                         and isinstance(record.get('payload'), dict) and record['payload'].get('type') == 'task_started']
        result['effective_input_window'] = native_starts[-1].get('model_context_window') if native_starts else None
        context = contexts[-1]
        if context.get('turn_id') is not None and context['turn_id'] != starts[0]:
            result['reason'] = 'native_turn_identity_mismatch'
            return result
        model, effort = context.get('model'), context.get('effort')
        result.update(source='native_codex_rollout_turn_context', turn_id=starts[0],
            rollout_relative_path=files[0].relative_to(state).as_posix(),
            model=model if isinstance(model, str) and model else None,
            reasoning_effort=effort if isinstance(effort, str) and effort else None)
        result['verified'] = result['model'] is not None and result['reasoning_effort'] is not None
        result['reason'] = 'same_native_session_and_current_turn' if result['verified'] else 'model_or_effort_not_reported'
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        result.update(verified=False, model=None, reasoning_effort=None, reason='native_model_metadata_unreadable')
    return result


def model_binding_error(request, binding):
    if binding.get('verified') is not True:
        return {'code': 'FORMAL_MODEL_EVIDENCE_UNAVAILABLE',
            'message': 'The original client did not provide verified model settings for this turn.',
            'reason': binding.get('reason'), 'requested_model': request.get('model'),
            'requested_reasoning_effort': request['reasoning_effort']}
    adapter = adapter_of(request['client'])
    named = request['client'] in {'codex', 'dsh', 'kimi', 'claude'} or adapter is not None
    actual = binding.get('model') if named else binding.get('resolved_model_id')
    model_mismatch = request.get('model') is not None and actual != request['model']
    effort_mismatch = named and binding.get('reasoning_effort') != request['reasoning_effort']
    context_mismatch = (request['client'] == 'dsh' and request.get('context_window') is not None
                        and binding.get('context_window') != request['context_window'])
    if model_mismatch or effort_mismatch or context_mismatch:
        return {'code': 'FORMAL_MODEL_BINDING_MISMATCH', 'requested_model': request.get('model'),
            'observed_model': actual, 'requested_reasoning_effort': request['reasoning_effort'],
            'observed_reasoning_effort': binding.get('reasoning_effort'),
            'message': 'The original client model or reasoning setting differs from the requested formal configuration.'}
    return None


def run_turn(request, output, cancel):
    output = Path(output).resolve()
    profile = _profile(request['runtime_profile'])
    request = normalize_request(request, profile)
    _save(output / 'effective-request.json', request)
    public_events = request.get('public_events_path')
    if public_events is not None:
        public_events = Path(public_events).resolve()
        public_parent = output.parent.parent if output.parent.name == '.benchmark-sandbox' else output.parent
        if public_events != public_parent / 'events.jsonl':
            raise ValueError('The public event mirror must be this owned turn\'s outer events.jsonl')
    if request.get('session_id'):
        load_seed(request['session_state_source'], request['client'], request['session_id'])
    elif request.get('session_state_source'):
        raise ValueError('A private session source requires its original native session ID')
    events_path = output / 'events.jsonl'
    events_path.touch(exist_ok=False)
    if public_events is not None:
        public_events.touch(exist_ok=True)
    streamed = []
    def report(row):
        if row.get('type') != 'original_event':
            return
        event = row['event']
        streamed.append(event)
        line = json.dumps(event, ensure_ascii=False)
        with events_path.open('a', encoding='utf-8') as stream:
            stream.write(line + '\n')
        if public_events is not None:
            with public_events.open('a', encoding='utf-8') as stream:
                stream.write(line + '\n')
    backend = profile['backend']
    from .agent_adapter import BACKEND as ADAPTER_BACKEND
    if backend == 'local_wsl':
        result = _local(request, profile, output, cancel, report)
    elif backend == 'cpu_native_dsh':
        from .dsh_cpu import run as run_dsh
        result = run_dsh(request, profile, output, cancel, report)
    elif backend == 'cpu_native_codex':
        result = _native_cpu(request, profile, output, cancel, report)
    elif backend == 'cpu_native_cursor':
        from .cursor_cpu import run as run_cursor
        result = run_cursor(request, profile, output, cancel, report)
    elif backend == 'cpu_native_kimi':
        from .kimi_cpu import run as run_kimi
        result = run_kimi(request, profile, output, cancel, report)
    elif backend == 'cpu_native_claude':
        from .claude_cpu import run as run_claude
        result = run_claude(request, profile, output, cancel, report)
    elif backend == ADAPTER_BACKEND:
        result = adapter_of(request['client']).run(request, profile, output, cancel, report)
    else:
        from .formal_guest_transport import run_guest_turn
        result = run_guest_turn(request, profile, output, cancel, report)
    receipt = result['receipt']
    events = original_events(result['events'], allow_incomplete=cancel.is_set())
    if streamed != events[:len(streamed)]:
        raise ValueError('Live native events differ from the checked final capture')
    for event in events[len(streamed):]:
        report({'type': 'original_event', 'event': event})
    clean = receipt.get('cleanup_confirmed') is True
    export_error = receipt.get('work_export_error')
    if not isinstance(export_error, dict):
        export_error = None
    visual_audit = visual_error = None
    from .native_visual_hook import requested, checked_audit
    if requested(request):
        try:
            path = Path(result['native_visual_audit'])
            if path.stat().st_size > 4 * 1024 * 1024:
                raise ValueError('Native visual audit exceeds its bound')
            raw_audit = json.loads(path.read_text(encoding='utf-8'))
            visual_audit = checked_audit(raw_audit.get('native_visual_guard', raw_audit), request.get('native_visual_capability'), events)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            visual_error = {'code': 'NATIVE_VISUAL_AUDIT_UNVERIFIED', 'message': 'Mandatory native visual guard audit is absent or invalid',
                            'error_type': type(error).__name__}
    work_complete = export_error is None and (bool(request.get('readonly')) or receipt.get('work_export_complete') is True)
    exported = False
    if clean and export_error is None and visual_error is None and Path(result['work']).is_dir() and not request.get('readonly'):
        _copy_tree(result['work'], output / 'exported-work')
        exported = True
    state_directory = output / ('diagnostic-session-state' if export_error else 'session-state')
    if clean and visual_error is None and Path(result['session']).is_dir():
        _copy_tree(result['session'], state_directory)
    diagnostic_state_preserved = export_error is not None and (state_directory / 'session.json').is_file()
    state_preserved = export_error is None and (state_directory / 'session.json').is_file()
    native_session = observed_session(request['client'], events) if events and state_preserved else None
    if state_preserved or diagnostic_state_preserved:
        load_seed(state_directory, request['client'], observed_session(request['client'], events))
    cursor_models = None
    if request['client'] == 'cursor':
        from .cursor_cpu import installed_models
        cursor_models = installed_models(profile)
    model_binding = observed_model_binding(request, state_directory if state_preserved or diagnostic_state_preserved else None, events,
                                           gateway=receipt.get('gateway') if request['client'] == 'cursor' else None,
                                           cursor_models=cursor_models)
    binding_error = model_binding_error(request, model_binding)
    provider_error = receipt.get('provider_error')
    if not isinstance(provider_error,dict):
        provider_error = None
    if provider_error is None and request['client'] == 'codex':
        provider_error = _codex_provider_error(events)
    if export_error is not None:
        provider_error = {'kind': 'work_export', 'code': export_error['code'],
            'message': 'The workspace exceeded the sandbox handoff limit; no work was published. Native session evidence is diagnostic only.',
            'needs_external_action': True, 'details': export_error}
    text = _terminal_response(request['client'], events)
    response_valid = False
    response_error = None
    if clean and receipt.get('passed') is True and text is not None and work_complete and state_preserved and binding_error is None and provider_error is None and visual_error is None:
        try:
            value = terminal_json(text)
            import jsonschema
            jsonschema.validate(value, json.loads(Path(request['response_schema_file']).read_text(encoding='utf-8')))
            _save(output / 'response.json', value)
            response_valid = True
        except Exception as error:
            response_error = type(error).__name__
    result = {'schema_version': 1, 'backend': backend, 'client': request['client'],
        'status': 'cancelled' if cancel.is_set() else 'provider_error' if provider_error else 'configuration_error' if binding_error or visual_error else 'completed' if response_valid else 'failed',
        'passed': response_valid and not cancel.is_set(), 'cleanup_confirmed': clean,
        'response_valid': response_valid, 'work_exported': exported,
        'response_error_type': response_error,
        'work_export_complete': work_complete,
        'client_completed': text is not None,
        'artifacts_released': binding_error is None and provider_error is None and visual_error is None and (exported or bool(request.get('readonly')) and response_valid),
        'session_id': native_session,
        'session_state_path': str(output / 'session-state') if state_preserved else None,
        'exported_work_path': str(output / 'exported-work') if exported else None,
        'session_state_preserved': state_preserved,
        'diagnostic_session_state_preserved': diagnostic_state_preserved,
        'diagnostic_session_state_path': str(state_directory) if diagnostic_state_preserved else None,
        'work_export_error': export_error,
        'requested_model': request.get('model'),
        'requested_context_window': request.get('context_window'),
        'requested_reasoning_effort': request['reasoning_effort'],
        'reasoning_effort_source': request['reasoning_effort_source'],
        'configuration_error': None if export_error else binding_error or visual_error,
        'native_visual_guard': visual_audit,
        'provider_error': provider_error,
        'model_binding_error': binding_error['message'] if binding_error and export_error is None else None,
        'observed_model_binding': model_binding,
        'interruption_recovery': 'last_completed_export_only; interrupted_turn_export_is_not_lossless',
        'timer_owner': 'harness', 'backend_receipt': receipt}
    _save(output / 'transport-receipt.json', result)
    _save(output / 'formal-receipt.json', result)
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    request = json.loads(Path(args.request).read_text(encoding='utf-8'))
    cancel, stop = threading.Event(), threading.Event()
    def watch():
        while not stop.wait(.05):
            if ((output / 'cancel-requested').exists() or
                    request.get('parent_stop_file') and Path(request['parent_stop_file']).exists()):
                cancel.set()
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    previous = {sig: signal.signal(sig, lambda *_: cancel.set()) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        result = run_turn(request, output, cancel)
        return 0 if result['passed'] else 125 if result['status'] == 'cancelled' else 1
    except Exception as error:
        from .agent_adapter import AdapterError
        from .formal_limits import PublicInputSizeError
        # Keep other failures type-only. Capacity diagnostics contain counts, never source paths.
        shown = {'adapter_error': str(error)} if isinstance(error, AdapterError) else {}
        if isinstance(error, PublicInputSizeError):
            shown['input_size_error'] = str(error)
        _save(output / 'transport-error.json', {'error_type': type(error).__name__, 'timer_owner': 'harness', **shown})
        if not (output / 'formal-receipt.json').is_file():
            _save(output / 'formal-receipt.json', {'schema_version': 1, 'client': request.get('client'),
                'requested_model': request.get('model'), 'status': 'controller_failed', 'cleanup_confirmed': False,
                'client_completed': False, 'artifacts_released': False, 'session_id': None,
                'session_state_path': None, 'exported_work_path': None,
                'backend_receipt': {'error_type': type(error).__name__, **shown}})
        print('Formal transport failed: ' + type(error).__name__ + (': ' + next(iter(shown.values())) if shown else ''),
              file=sys.stderr, flush=True)
        return 1
    finally:
        stop.set()
        watcher.join(timeout=1)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
