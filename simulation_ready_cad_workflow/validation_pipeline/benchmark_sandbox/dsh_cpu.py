"""Original DSH SDK execution in the existing strict native CPU SRT boundary."""
import json
import os
from pathlib import Path
import shutil
import threading

from .execution import HarnessControl
from .formal_state import load_seed, original_events, session_id
from .policy import parse_policy
from .srt import run_srt
from . import dsh_events


def load_profile(value):
    required = {'schema_version', 'backend', 'allocation_id', 'node', 'uid',
                'python_executable', 'node_executable', 'dsh_entrypoint',
                'srt_node', 'srt_entrypoint', 'tini', 'controller_path',
                'runtime_read_paths', 'credential_source', 'cad_python', 'chrono_python'}
    if set(value) != required or value['schema_version'] != 1 or value['backend'] != 'cpu_native_dsh':
        raise ValueError('Use the documented native DSH CPU profile fields')
    if (str(os.environ.get('SLURM_JOB_ID')) != str(value['allocation_id'])
            or os.uname().nodename.split('.')[0] != value['node']
            or os.geteuid() != value['uid'] or value['uid'] == 0):
        raise ValueError('DSH runtime requires its selected non-root CPU allocation')
    for name in ('python_executable', 'node_executable', 'dsh_entrypoint', 'credential_source'):
        if not Path(value[name]).is_absolute() or not Path(value[name]).is_file():
            raise ValueError('Missing absolute DSH runtime path: ' + name)
    package = Path(value['dsh_entrypoint']).parent.parent
    if json.loads((package / 'package.json').read_text()).get('version') != '0.2.1-rc.2':
        raise ValueError('DSH runtime must be the pinned original 0.2.1-rc.2')
    transport = Path(value['srt_entrypoint']).parent / 'sandbox/tls-terminate-proxy.js'
    if 'strict-tls-parent-proxy-v1' not in transport.read_text():
        raise ValueError('Install the reviewed SRT TLS parent-proxy patch before a CE DSH turn')
    sandbox = transport.parent
    guard = sandbox / 'deepseek-inference-policy.mjs'
    if (not guard.is_file() or 'strict-deepseek-inference-only-v1' not in guard.read_text()
            or 'modelInferenceDecision(request.clone())' not in (sandbox / 'sandbox-manager.js').read_text()):
        raise ValueError('Install the DeepSeek inference-only network policy before launching; account Files access is forbidden')
    credential = Path(value['credential_source']).resolve()
    for path in value['runtime_read_paths']:
        if not Path(path).is_absolute() or credential.is_relative_to(Path(path).resolve()):
            raise ValueError('Public runtime grants cannot expose the credential source')
    return value


def profile_patch(model, context_window, reasoning_effort):
    return [
        {'id': 'llm-deepseek', 'config': {'reasoningEffort': reasoning_effort, 'models': [
            {'id': model, 'contextWindow': context_window, 'inputModalities': ['text', 'image'],
             'systemPromptUpdate': 'in-history', 'toolUpdate': 'addition-only'}]}},
        *[{'id': name, 'disabled': True} for name in
          ('tool-web', 'web-search-deepseek', 'web-fetch-http', 'llm-deepseek-account')],
        {'id': 'session-persistence-jsonl', 'config':
            {'root': {'$eval': "dshHomePath('sessions')"}, 'compression': 'none'}},
    ]


def run(request, profile, output, cancel, report):
    from .formal_transport import describe_layout
    profile = load_profile(profile)
    layout = describe_layout(profile, output, 'dsh', request.get('readonly', False))
    root = Path(layout['root'])
    root.mkdir(parents=True)
    work, reference = Path(layout['work']), Path(layout['reference'])
    shutil.copytree(request['work_source'], work)
    shutil.copytree(request['reference_source'], reference)
    shutil.copyfile(request['response_schema_file'], reference / 'formal-response-schema.json')
    shutil.copyfile(request['prompt_file'], reference / 'prompt.txt')
    shutil.copyfile(Path(__file__).with_name('dsh_sdk_driver.py'), reference / 'dsh-driver.py')
    window = request.get('context_window') or 1000000
    if type(window) is not int or window <= 0:
        raise ValueError('DSH context window must be a positive integer')
    patches = profile_patch(request['model'], window, request['reasoning_effort'])
    # Supply an explicit fresh home location, not a YAML executable expression.
    patches[-1]['config']['root'] = str(root / 'srt/private-home/.dsh/sessions')
    (reference / 'profile.json').write_text(json.dumps(patches))
    seed = None
    if request.get('session_id'):
        load_seed(request['session_state_source'], 'dsh', request['session_id'])
        seed = reference / 'session-seed'
        shutil.copytree(request['session_state_source'], seed)
    cwd = Path(layout['cwd'])
    if cwd != work:
        cwd.mkdir()
    images = [str(reference / Path(path).relative_to(request['reference_source']))
              for path in request.get('images', [])]
    config = dict(node=profile['node_executable'], dsh=profile['dsh_entrypoint'],
                  cwd=str(cwd), model=request['model'], reasoning_effort=request['reasoning_effort'],
                  prompt=str(reference / 'prompt.txt'), profile_patch=str(reference / 'profile.json'),
                  images=images, session_seed=str(seed) if seed else None, session_id=request.get('session_id'))
    (reference / 'driver.json').write_text(json.dumps(config))
    mounts = [{'source': str(work), 'target': str(work), 'access': 'read' if request.get('readonly') else 'write'},
              {'source': str(reference), 'target': str(reference), 'access': 'read'}]
    if cwd != work:
        mounts.append({'source': str(cwd), 'target': str(cwd), 'access': 'write'})
    mounts.extend({'source': path, 'target': path, 'access': 'read'} for path in profile['runtime_read_paths'])
    policy = parse_policy({'schema_version': 1, 'mounts': mounts, 'cwd': str(cwd), 'timeout_seconds': None,
        'env': {'PATH': ':'.join(profile['controller_path']), 'PYTHONDONTWRITEBYTECODE': '1',
                'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}}, root,
        reserved_targets=('/proc', '/dev', '/sys'))
    credentials = json.loads(Path(profile['credential_source']).read_text())
    key = credentials.get('DEEPSEEK_API_KEY') if isinstance(credentials, dict) else None
    if not isinstance(key, str) or not key.strip():
        raise ValueError('Configured DeepSeek credential is absent')
    runtime, errors = {}, []
    def execute():
        try:
            runtime.update(run_srt(policy, [profile['python_executable'], '-I', str(reference / 'dsh-driver.py'),
                str(reference / 'driver.json')], root / 'srt', node_executable=profile['srt_node'],
                srt_entrypoint=profile['srt_entrypoint'], tini_executable=profile['tini'],
                controller_path=tuple(profile['controller_path']),
                allowed_domains=['api.deepseek.com'], credential_rules={'envVars': [
                    {'name': 'DEEPSEEK_API_KEY', 'mode': 'mask', 'injectHosts': ['api.deepseek.com']}]},
                credential_environment={'DEEPSEEK_API_KEY': key},
                parent_proxy_environment={name: os.environ[name] for name in ('HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY') if name in os.environ},
                cancel_event=cancel, harness_control=HarnessControl(cancel), capture_limit_bytes=256 * 1024 * 1024))
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=execute)
    thread.start()
    events_path = root / 'events.jsonl'
    pending, offset = b'', 0
    try:
        with events_path.open('x') as events:
            while thread.is_alive() or (root / 'srt/stdout.log').is_file() and (root / 'srt/stdout.log').stat().st_size > offset:
                log = root / 'srt/stdout.log'
                if log.is_file():
                    with log.open('rb') as stream:
                        stream.seek(offset); pending += stream.read(); offset = stream.tell()
                    lines = pending.split(b'\n'); pending = lines.pop()
                    for line in lines:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        text = json.dumps(row, ensure_ascii=False)
                        if key in text:
                            cancel.set()
                            raise ValueError('Credential appeared in DSH public output')
                        events.write(text + '\n'); events.flush()
                        report({'type': 'original_event', 'event': row})
                thread.join(timeout=.05)
    finally:
        if thread.is_alive():
            cancel.set()
        thread.join(timeout=30)
        if thread.is_alive():
            raise RuntimeError('DSH SRT cleanup did not finish')
    if errors:
        raise errors[0]
    captured = original_events(events_path, allow_incomplete=cancel.is_set())
    result = dsh_events.outcome(captured)
    state = root / 'session-state'
    if runtime.get('cleanup_confirmed'):
        home = root / 'srt/private-home/.dsh'
        sid = session_id(dsh_events.session(captured))
        if any((home / 'sessions').rglob('*' + sid + '*')):
            state.mkdir()
            for name in ('sessions', 'storages', 'attachments'):
                if (home / name).is_dir():
                    shutil.copytree(home / name, state / 'dsh' / name)
            (state / 'session.json').write_text(json.dumps({'schema_version': 1, 'client': 'dsh',
                'session_id': sid, 'native_workspace': str(work), 'credential_files_included': False}))
            load_seed(state, 'dsh', sid)
    receipt = {**runtime, 'passed': runtime.get('cleanup_confirmed') is True and result['completed'],
               'work_export_complete': runtime.get('cleanup_confirmed') is True,
               'provider_error': result['provider_error']}
    return {'receipt': receipt, 'events': events_path, 'work': work, 'session': state,
            'response': root / 'response.json'}
