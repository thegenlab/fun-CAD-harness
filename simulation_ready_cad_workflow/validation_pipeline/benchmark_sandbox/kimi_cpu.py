"""Original Kimi Code CLI in the strict native CPU SRT boundary (CE).

SRT is the filesystem/network boundary: the turn sees only its own work copy,
its own reference copy, the Kimi/CAD runtime and a fresh private Kimi home.
Kimi's OAuth login must renew itself (15-minute access tokens), so each turn
receives a fresh copy of the trusted login. The network allows only Kimi's
hosts, and the inspected SRT proxy (strict-kimi-inference-only-v1) lets that
login reach only chat inference and its own token renewal: web search, fetch,
files and server-side tools are denied even if a tool reads the login file.
Web tools are also absent from the turn's agent profile and Kimi config.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import threading

from .cursor_cpu import read_private, symlink_free
from .execution import HarnessControl
from .formal_state import load_seed, original_events, session_id
from .host_identity import selected_host
from .login_values import values_of, withhold
from .policy import parse_policy
from .srt import run_srt

# Kimi Code subscription (OAuth), the Moonshot open platform (API key, China site), or the API relay's
# OpenAI-compatible route (API key). The relay is reachable only from a runtime whose installed policy has
# UU_RELAY_ROLE = 'kimi-chat' (kimi-k3 chat completions only, no Messages route); load_profile checks this.
ALLOWED_DOMAINS = ['api.kimi.com', 'auth.kimi.com', 'api.moonshot.cn', 'relay.example.com']
RELAY_ROLE = "export const UU_RELAY_ROLE = 'kimi-chat';"
PROFILE_FIELDS = {'schema_version', 'backend', 'allocation_id', 'node', 'uid', 'kimi_root', 'srt_node',
                  'srt_entrypoint', 'tini', 'controller_path', 'runtime_read_paths', 'normal_account_source',
                  'cad_python', 'chrono_python'}
WEB_TOOLS = {'WebSearch', 'FetchURL'}
# Kimi Code 2.1.1 default tools without web access, subagents (own tool sets) or human prompts.
WRITE_TOOLS = ['Bash', 'Edit', 'Glob', 'Grep', 'Read', 'ReadMediaFile', 'TodoList', 'Write']
# Reviewers keep visual access: Kimi's Read is text-only, images need ReadMediaFile.
READ_TOOLS = ['Read', 'ReadMediaFile', 'Grep', 'Glob']
QUOTA_TERMS = ('quota', 'rate limit', 'rate_limit', '429', 'insufficient', 'exceeded', 'usage limit')
AUTH_TERMS = ('401', 'unauthorized', 'authentication', 'login', 'invalid_grant', 'refresh token')
PROMPT_ARG_LIMIT = 6000  # same switch to a file pointer as the existing Kimi transport


def load_profile(value):
    if set(value) != PROFILE_FIELDS or value['schema_version'] != 1 or value['backend'] != 'cpu_native_kimi':
        raise ValueError('Use the documented native Kimi CPU profile fields')
    if not selected_host(value):
        raise ValueError('Kimi runtime requires its selected non-root CPU allocation or local host')
    account = Path(value['normal_account_source'])
    # A platform API account has only config.toml (provider api_key); a Kimi Code login also has credentials.
    if not (account / 'config.toml').is_file():
        raise ValueError('normal_account_source must hold a Kimi Code config.toml (and credentials/ for a login)')
    if not (Path(value['kimi_root']) / 'kimi').is_file():
        raise ValueError('kimi_root must hold the original Kimi Code CLI')
    policy = Path(value['srt_entrypoint']).parent / 'sandbox/deepseek-inference-policy.mjs'
    if not policy.is_file() or 'strict-kimi-inference-only-v1' not in policy.read_text():
        raise ValueError('Install the Kimi inference-only SRT policy before launching Kimi')
    if 'relay.example.com' in (account / 'config.toml').read_text() and RELAY_ROLE not in policy.read_text():
        raise ValueError('A Kimi account on the API relay needs the runtime whose policy sets the kimi-chat relay role')
    resolved = account.resolve()
    for path in [*value['runtime_read_paths'], value['kimi_root']]:
        if not Path(path).is_absolute() or resolved.is_relative_to(Path(path).resolve()):
            raise ValueError('Public runtime grants cannot expose the Kimi login')
    return value


def turn_config(source, model, effort):
    """The account config without web services, with this turn's model and effort."""
    sections, current = [], ['', []]
    for line in Path(source).read_text().splitlines():
        if re.match(r'^\s*\[', line):
            sections.append(current)
            current = [line.strip(), []]
        current[1].append(line)
    sections.append(current)
    lines = []
    for header, body in sections:
        if header.startswith('[services.'):
            continue
        if header == '[models."%s"]' % model and effort is not None:
            body = [line for line in body if not line.strip().startswith('default_effort')] + [
                'default_effort = "%s"' % effort]
        if header == '':
            body = [line for line in body if not line.strip().startswith('default_model')] + [
                'default_model = "%s"' % model]
        lines.extend(body)
    text = '\n'.join(lines) + '\n'
    if '[models."%s"]' % model not in text:
        raise ValueError('The Kimi account config does not define model ' + model)
    return text


def agent_file(readonly, role='reviewer'):
    tools = READ_TOOLS if readonly else WRITE_TOOLS
    note = ('Review evidence without changing files. Return the requested JSON in your final message.'
            if readonly else 'Return the requested JSON in your final message.')
    # An author must not be told it is a reviewer; the agent name and description are part of its context.
    name, description = (('cad-author', 'Mechanical CAD author') if role == 'author'
                         else ('harness-reviewer', 'Independent mechanical evidence reviewer'))
    return ('---\nname: ' + name + '\ndescription: ' + description + '\ntools:\n'
            + ''.join('  - %s\n' % tool for tool in tools) + 'subagents: []\n---\n${base_prompt}\n\n' + note + '\n')


def provider_error(events, stderr_text, returncode):
    if returncode == 0 and any(event.get('role') == 'assistant' for event in events):
        return None
    message = '\n'.join([json.dumps(event, ensure_ascii=False) for event in events
                         if event.get('type') in {'error', 'turn.failed'} or event.get('is_error')]
                        + [stderr_text.strip()]).strip() or 'Kimi CLI exited %s' % returncode
    if returncode is None and not events:
        # The sandbox never started the client (e.g. a missing runtime tool). Retrying cannot help and a
        # same-session continue would loop instantly; stop for runtime repair.
        return {'kind': 'sandbox', 'message': message[-4000:], 'needs_external_action': True}

    lowered = message.lower()
    if 'safety policy' in lowered or 'content_filter' in lowered or 'content filter' in lowered:
        # The provider refused this one response; it is not a login or quota problem. A same-session continue may pass.
        return {'kind': 'refusal', 'message': message[-4000:]}
    if any(term in lowered for term in QUOTA_TERMS):
        return {'kind': 'quota', 'message': message[-4000:], 'needs_external_action': True}
    if any(term in lowered for term in AUTH_TERMS):
        return {'kind': 'auth', 'message': message[-4000:], 'needs_external_action': True}
    return {'kind': 'provider', 'message': message[-4000:]}


def violation(event):
    for call in event.get('tool_calls') or []:
        name = (call.get('function') or {}).get('name')
        if name in WEB_TOOLS:
            return {'kind': 'policy_violation', 'tool': name,
                    'message': 'Forbidden %s requested inside a formal Kimi turn' % name}
    return None


def _index_entry(home, sid):
    data = read_private(home / 'session_index.jsonl') or b''
    found = None
    for line in data.decode('utf-8', 'replace').splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and entry.get('sessionId') == sid:
            found = entry
    return found


def workspace_id(cwd):
    """Kimi Code 2.1.1 keys a session by 'wd_<basename>_<sha256(cwd)[:12]>'."""
    cwd = str(cwd)
    return 'wd_%s_%s' % (os.path.basename(cwd), hashlib.sha256(cwd.encode()).hexdigest()[:12])


def stored_session(home, cwd):
    """The one session this turn's workspace has in the private Kimi home.

    The client prints its resume hint only on a normal exit; a turn ended by a provider error (the plan's
    usage limit, an exhausted balance) leaves the session on disk without one. The folder exists from the
    start of every turn, so the caller decides whether the turn got far enough to be worth continuing."""
    folder = home / 'sessions' / workspace_id(cwd)
    if not folder.is_dir() or not symlink_free(home / 'sessions'):
        return None
    found = [path for path in folder.iterdir() if path.is_dir() and (path / 'agents/main/wire.jsonl').is_file()]
    if len(found) != 1:
        return None
    sid = session_id(found[0].name)
    if _index_entry(home, sid) is None:
        with (home / 'session_index.jsonl').open('a') as stream:
            stream.write(json.dumps({'sessionId': sid, 'sessionDir': str(found[0]), 'workDir': str(cwd)}) + '\n')
    return sid


def restore(seed, sid, home, cwd):
    """Each turn has a fresh workspace path; rebind the session's own workspace record to it."""
    load_seed(seed, 'kimi', sid)
    target = home / 'sessions' / workspace_id(cwd) / sid
    shutil.copytree(Path(seed) / 'kimi/session', target)
    state = json.loads((target / 'state.json').read_text())
    old = workspace_id(state['cwd'])
    state['cwd'] = str(cwd)
    (target / 'state.json').write_text(json.dumps(state))
    wire = target / 'agents/main/wire.jsonl'
    lines = []
    for line in wire.read_text().splitlines(keepends=True):
        event = json.loads(line)
        if event.get('type') == 'runtime.set_binding' and event.get('workspaceId') == old:
            event['workspaceId'] = workspace_id(cwd)
            line = json.dumps(event, ensure_ascii=False) + '\n'
        lines.append(line)
    wire.write_text(''.join(lines))
    with (home / 'session_index.jsonl').open('a') as stream:
        stream.write(json.dumps({'sessionId': sid, 'sessionDir': str(target), 'workDir': str(cwd)}) + '\n')


def capture(home, sid, destination, work):
    """Copy only this session's own folder; the sandbox could write anywhere in home."""
    entry = _index_entry(home, sid)
    sessions = (home / 'sessions').resolve()
    if not entry or not symlink_free(home / 'sessions'):
        raise ValueError('Kimi session store is missing or contains a link')
    folder = Path(entry['sessionDir'])
    if folder.resolve() != folder or not folder.is_relative_to(sessions) or not folder.is_dir():
        raise ValueError('Kimi session folder leaves its private store')
    shutil.copytree(folder, destination / 'kimi/session', ignore=shutil.ignore_patterns('logs'))
    (destination / 'session.json').write_text(json.dumps({
        'schema_version': 1, 'client': 'kimi', 'session_id': sid, 'native_workspace': str(work),
        'scope': 'one_original_client_session', 'resumption': 'native', 'credential_files_included': False}))
    load_seed(destination, 'kimi', sid)


def model_binding(state, request):
    """Model alias and effort of every inference request in this session's own wire log."""
    wire = Path(state) / 'kimi/session/agents/main/wire.jsonl'
    rows = []
    for line in (wire.read_text().splitlines() if wire.is_file() else []):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get('type') == 'llm.request':
            rows.append((event.get('modelAlias'), event.get('thinkingEffort'), event.get('maxTokens')))
    if not rows:
        return {'verified': False, 'reason': 'kimi_wire_llm_request_absent'}
    aliases = {row[0] for row in rows}
    efforts = {row[1] for row in rows}
    return {'verified': len(aliases) == 1 and len(efforts) == 1, 'source': 'kimi_wire_llm_request',
            'model': rows[-1][0], 'reasoning_effort': rows[-1][1], 'context_tokens': rows[-1][2],
            'requests': len(rows), 'reason': None if len(aliases) == 1 and len(efforts) == 1 else 'mixed_settings'}


def run(request, profile, output, cancel, report):
    from .formal_transport import describe_layout
    profile = load_profile(profile)
    layout = describe_layout(profile, output, 'kimi', request.get('readonly', False))
    root = Path(layout['root'])
    root.mkdir(parents=True)
    work, reference, cwd = Path(layout['work']), Path(layout['reference']), Path(layout['cwd'])
    shutil.copytree(request['work_source'], work)
    shutil.copytree(request['reference_source'], reference)
    shutil.copyfile(request['response_schema_file'], reference / 'formal-response-schema.json')
    if cwd != work:
        cwd.mkdir()
    readonly = bool(request.get('readonly'))
    launcher, home = root / 'launcher', root / 'kimi-home'
    for path in (launcher, home, home / 'credentials'):
        path.mkdir(mode=0o700)
    account = Path(profile['normal_account_source'])
    (home / 'config.toml').write_text(turn_config(account / 'config.toml', request['model'], request.get('reasoning_effort')))
    if (account / 'credentials/kimi-code.json').is_file():
        shutil.copyfile(account / 'credentials/kimi-code.json', home / 'credentials/kimi-code.json')
    sid = request.get('session_id')
    if sid:
        restore(request['session_state_source'], sid, home, cwd)
    prompt = Path(request['prompt_file']).read_text()
    images = [str(reference / Path(path).relative_to(request['reference_source'])) for path in request.get('images', [])]
    if images:
        prompt += '\n\nRead these local evidence images:\n' + '\n'.join(images)
    (launcher / 'prompt.txt').write_text(prompt)
    (launcher / 'kimi-agent.md').write_text(agent_file(readonly, request.get('role') or ('reviewer' if readonly else 'author')))
    if len(prompt.encode()) > PROMPT_ARG_LIMIT:
        prompt = ('Follow all instructions in ' + str(launcher / 'prompt.txt')
                  + '. Return its required JSON object as your final message.')
    command = [str(Path(profile['kimi_root']) / 'kimi'), '-m', request['model'], '-p', prompt,
               '--output-format', 'stream-json']
    command += ['-S', sid] if sid else ['--agent-file', str(launcher / 'kimi-agent.md')]
    mounts = [{'source': str(work), 'target': str(work), 'access': 'read' if readonly else 'write'},
              {'source': str(reference), 'target': str(reference), 'access': 'read'},
              {'source': str(launcher), 'target': str(launcher), 'access': 'read'},
              {'source': str(home), 'target': str(home), 'access': 'write'},
              {'source': profile['kimi_root'], 'target': profile['kimi_root'], 'access': 'read'}]
    if cwd != work:
        mounts.append({'source': str(cwd), 'target': str(cwd), 'access': 'write'})
    mounts.extend({'source': path, 'target': path, 'access': 'read'} for path in profile['runtime_read_paths'])
    policy = parse_policy({'schema_version': 1, 'mounts': mounts, 'cwd': str(cwd), 'timeout_seconds': None,
        'env': {'PATH': ':'.join(profile['controller_path']), 'KIMI_CODE_HOME': str(home),
                'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                'MKL_NUM_THREADS': '1'}}, root, reserved_targets=('/proc', '/dev', '/sys'))
    runtime, errors, violations = {}, [], []
    stop, finished = threading.Event(), threading.Event()

    def bridge():
        while not finished.is_set():
            if cancel.wait(.2):
                stop.set()
                return
    threading.Thread(target=bridge, daemon=True).start()

    def execute():
        try:
            runtime.update(run_srt(policy, command, root / 'srt', node_executable=profile['srt_node'],
                srt_entrypoint=profile['srt_entrypoint'], tini_executable=profile['tini'],
                controller_path=tuple(profile['controller_path']), allowed_domains=ALLOWED_DOMAINS,
                parent_proxy_environment={name: os.environ[name] for name in ('HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY')
                                          if name in os.environ},
                cancel_event=stop, harness_control=HarnessControl(stop), capture_limit_bytes=256 * 1024 * 1024))
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=execute)
    thread.start()
    events_path = root / 'events.jsonl'
    pending, offset = b'', 0
    login_files, known = (home / 'config.toml', home / 'credentials/kimi-code.json'), {}

    def login():
        """The secret values of the login this turn was given, and of any the CLI renewed during the turn."""
        for path in login_files:
            try:
                stamp = path.stat().st_mtime_ns
            except OSError:
                continue
            if known.get(path, (None,))[0] != stamp:
                known[path] = (stamp, set(values_of([path])) | known.get(path, (None, set()))[1])
        return sorted(set().union(*(values for _, values in known.values())), key=len, reverse=True) if known else []
    try:
        with events_path.open('x') as events:
            log = root / 'srt/stdout.log'
            while thread.is_alive() or log.is_file() and log.stat().st_size > offset:
                if log.is_file():
                    with log.open('rb') as stream:
                        stream.seek(offset); pending += stream.read(); offset = stream.tell()
                    lines = pending.split(b'\n'); pending = lines.pop()
                    for line in lines:
                        if not line.strip():
                            continue
                        try:
                            row = json.loads(line)
                        except ValueError:
                            row = {'type': 'non_json_stdout', 'text': line.decode('utf-8', 'replace')}
                        # The CLI holds its login in its home; what the model made it print must not be kept.
                        text, leaked = withhold(json.dumps(row, ensure_ascii=False), login())
                        if leaked:
                            row = json.loads(text)
                            violations.append({'kind': 'policy_violation',
                                               'message': 'A value of the Kimi login appeared in the turn output'})
                            stop.set()
                        events.write(text + '\n'); events.flush()
                        report({'type': 'original_event', 'event': row})
                        found = violation(row)
                        if found:
                            violations.append(found)
                            stop.set()
                thread.join(timeout=.05)
    finally:
        if thread.is_alive():
            stop.set()
        thread.join(timeout=60)
        finished.set()
        if thread.is_alive():
            raise RuntimeError('Kimi SRT cleanup did not finish')
    if errors:
        raise errors[0]
    captured = original_events(events_path, allow_incomplete=stop.is_set())
    stderr_text = ((root / 'srt/stderr.log').read_bytes()[-16000:]).decode('utf-8', 'replace') \
        if (root / 'srt/stderr.log').is_file() else ''
    stderr_text = withhold(stderr_text, login())[0]    # it becomes part of the turn's response
    hints = [event.get('session_id') for event in captured if event.get('type') == 'session.resume_hint']
    recovered = None
    # A turn that failed before any tool result has not read its instructions (a long prompt is passed as a
    # file it must read first): it holds nothing to continue and is started again on the next credential.
    if runtime.get('cleanup_confirmed') and not hints and any(event.get('role') == 'tool' for event in captured):
        recovered = stored_session(home, cwd)
        if recovered:
            # Recorded as a Harness line, so the turn's session can be continued (on another credential if needed).
            row = {'type': 'session.resume_hint', 'session_id': recovered, 'recovered_by': 'harness',
                   'reason': 'the client exited on an error before printing its resume hint; id read from its session store'}
            with events_path.open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            captured.append(row)
            hints = [recovered]
    session = root / 'session-state'
    capture_error = None
    if runtime.get('cleanup_confirmed') and hints:
        try:
            session.mkdir()
            capture(home, session_id(hints[-1]), session, work)
        except (OSError, ValueError) as error:
            capture_error = str(error)
            shutil.rmtree(session, ignore_errors=True)
            violations.append({'kind': 'policy_violation', 'message': 'Kimi session capture refused: ' + capture_error})
    error = provider_error(captured, stderr_text, runtime.get('returncode'))
    receipt = {**runtime, 'policy_violations': violations, 'session_capture_error': capture_error,
               'session_recovered_from_store': recovered,
               'kimi_model_binding': model_binding(session, request) if session.is_dir() else None,
               'passed': runtime.get('cleanup_confirmed') is True and error is None and not violations and bool(hints),
               'work_export_complete': runtime.get('cleanup_confirmed') is True,
               'provider_error': dict(violations[0], needs_external_action=True) if violations else error}
    return {'receipt': receipt, 'events': events_path, 'work': work, 'session': session,
            'response': root / 'response.json'}
