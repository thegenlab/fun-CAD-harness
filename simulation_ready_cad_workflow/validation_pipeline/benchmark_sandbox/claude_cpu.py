"""Original Claude Code CLI in the strict native CPU SRT boundary (CE), via a model gateway.

SRT is the filesystem/network boundary: the turn sees only its own work copy,
its own reference copy, the Claude Code/CAD runtime and a fresh private
Claude home. The only reachable host is the selected gateway, and the SRT
request policy (strict-ccpool-inference-only-v1) admits only Messages
inference for the experiment model and effort, without server-side tools.

- api_credential 'static_key' (HTTPS relay such as relay.example.com): the key file stays
  on the host; SRT masks it and injects it only into requests to that host,
  whose TLS SRT terminates so every request passes the policy.

- api_credential 'claude_oauth' (allocation_id 'local', the operator's own machine): the
  normal_account_source is the host's Claude Code login (~/.claude/.credentials.json). Each
  turn reads only its current access token into SRT's injector (never a file, never the
  sandbox); the CLI inside gets a masked CLAUDE_CODE_OAUTH_TOKEN and no refresh token, so it
  cannot rotate or move the host login. The host's own Claude Code keeps the login fresh.

A plain-HTTP gateway (gateway) is refused: SRT would pass an opaque CONNECT to it
without the request policy, and its token would be visible inside the sandbox.

WebSearch/WebFetch are denied in the CLI settings as well.
"""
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
from .model_endpoints import declare
from .policy import parse_policy
from .srt import run_srt

PROFILE_FIELDS = {'schema_version', 'backend', 'allocation_id', 'node', 'uid', 'claude_executable', 'srt_node',
                  'srt_entrypoint', 'tini', 'controller_path', 'runtime_read_paths', 'api_base_url',
                  'api_credential', 'normal_account_source', 'cad_python', 'chrono_python'}
WEB_TOOLS = ('WebSearch', 'WebFetch')
QUOTA_TERMS = ('quota', 'rate limit', 'rate_limit', '429', 'insufficient', 'quota', 'balance')
# Temporary gateway/model unavailability. Checked first: Cloudflare's 524 body says "an overloaded origin",
# and Anthropic's overloaded_error (529) is transient too; both continue the same session, not stop as quota.
TRANSIENT_TERMS = ('error 524', '"status":524', 'a timeout occurred', 'origin_response_timeout', 'overloaded')
AUTH_TERMS = ('401', '403', 'unauthorized', 'authentication', 'invalid api key', 'invalid token')


def load_profile(value):
    if set(value) != PROFILE_FIELDS or value['schema_version'] != 1 or value['backend'] != 'cpu_native_claude':
        raise ValueError('Use the documented native Claude Code CPU profile fields')
    if value['api_credential'] == 'static_key':
        if not re.fullmatch(r'https://[0-9a-z.-]+', value['api_base_url']):
            raise ValueError('A static-key gateway must be an exact https://host base URL')
    elif value['api_credential'] == 'claude_oauth':
        if value['api_base_url'] != 'https://api.anthropic.com' or value['allocation_id'] != 'local':
            raise ValueError("A claude_oauth profile is local and uses https://api.anthropic.com")
    else:
        raise ValueError("api_credential must be 'static_key' or 'claude_oauth' (HTTPS the SRT policy can inspect)")
    if not selected_host(value):
        raise ValueError('Claude Code runtime requires its selected non-root CPU allocation or local host')
    if not Path(value['claude_executable']).is_file():
        raise ValueError('claude_executable must name the original Claude Code CLI')
    policy = Path(value['srt_entrypoint']).parent / 'sandbox/deepseek-inference-policy.mjs'
    if not policy.is_file() or 'strict-ccpool-inference-only-v1' not in policy.read_text():
        raise ValueError('Install the gateway inference-only SRT policy before launching Claude Code')
    account = Path(value['normal_account_source']).resolve()
    if not account.is_file():
        raise ValueError('normal_account_source must name the gateway key file')
    for path in [*value['runtime_read_paths'], str(Path(value['claude_executable']).parent)]:
        if not Path(path).is_absolute() or account.is_relative_to(Path(path).resolve()):
            raise ValueError('Public runtime grants cannot expose the gateway credential')
    return value


def gateway_host(profile):
    return profile['api_base_url'].split('://', 1)[1].split(':')[0]


OAUTH_MIN_REMAINING_SECONDS = 50 * 60  # a reviewer turn may run 40 min


def gateway_credentials(profile):
    """The gateway base URL and its host-held credential (static key, or the login's current access token)."""
    source = Path(profile['normal_account_source'])
    if profile['api_credential'] != 'claude_oauth':
        return profile['api_base_url'], source.read_text().strip()
    import time
    login = json.loads(source.read_text()).get('claudeAiOauth') or {}
    token, expires = login.get('accessToken'), login.get('expiresAt')
    if not token or not expires or expires / 1000 - time.time() < OAUTH_MIN_REMAINING_SECONDS:
        raise ValueError('The host Claude Code login access token is missing or expires too soon; '
                         'let the host Claude Code refresh it before the next turn')
    return profile['api_base_url'], token


def credential_variable(profile):
    return 'CLAUDE_CODE_OAUTH_TOKEN' if profile['api_credential'] == 'claude_oauth' else 'ANTHROPIC_AUTH_TOKEN'


def project_slug(cwd):
    """Claude Code keeps a session under projects/<cwd with non-alphanumerics replaced by '-'>."""
    return re.sub(r'[^A-Za-z0-9]', '-', str(cwd))


def settings(readonly):
    deny = list(WEB_TOOLS) + (['Edit', 'Write', 'NotebookEdit'] if readonly else [])
    return {'permissions': {'deny': deny, 'defaultMode': 'bypassPermissions'},
            'includeCoAuthoredBy': False, 'cleanupPeriodDays': 3650}


def provider_error(events, stderr_text, returncode):
    if returncode == 0 and any(event.get('type') == 'result' and event.get('subtype') == 'success'
                               and event.get('is_error') is False for event in events):
        return None
    results = [event for event in events if event.get('type') == 'result']
    # Report the CLI's own error text, not the whole usage record (its field names match keywords).
    message = '\n'.join([str(event.get('result') or '') for event in results]
                        + [stderr_text.strip()]).strip() or 'Claude Code exited %s' % returncode
    if any(event.get('stop_reason') == 'refusal' for event in results):
        return {'kind': 'refusal', 'message': message[-4000:] or 'The model refused this turn'}
    if returncode is None and not events:
        # The sandbox never started the client (e.g. a missing runtime tool). Retrying cannot help and a
        # same-session continue would loop instantly; stop for runtime repair.
        return {'kind': 'sandbox', 'message': message[-4000:], 'needs_external_action': True}

    lowered = message.lower()
    if any(term in lowered for term in TRANSIENT_TERMS):
        return {'kind': 'provider', 'message': message[-4000:], 'transient': True}
    if any(term in lowered for term in QUOTA_TERMS):
        return {'kind': 'quota', 'message': message[-4000:], 'needs_external_action': True}
    if any(term in lowered for term in AUTH_TERMS):
        return {'kind': 'auth', 'message': message[-4000:], 'needs_external_action': True}
    return {'kind': 'provider', 'message': message[-4000:]}


def violation(event):
    if event.get('type') != 'assistant':
        return None
    for part in (event.get('message') or {}).get('content') or []:
        if isinstance(part, dict) and part.get('type') in ('tool_use', 'server_tool_use') and (
                part.get('name') in WEB_TOOLS or part.get('type') == 'server_tool_use'):
            return {'kind': 'policy_violation', 'tool': part.get('name'),
                    'message': 'Forbidden %s requested inside a formal Claude Code turn' % part.get('name')}
    return None


def restore(seed, sid, home, cwd):
    load_seed(seed, 'claude', sid)
    target = home / 'projects' / project_slug(cwd)
    target.mkdir(parents=True)
    shutil.copyfile(Path(seed) / 'claude' / (sid + '.jsonl'), target / (sid + '.jsonl'))


def capture(home, sid, cwd, destination, work):
    projects = home / 'projects'
    if not symlink_free(projects):
        raise ValueError('Claude Code session store contains a link')
    data = read_private(projects / project_slug(cwd) / (sid + '.jsonl'))
    if data is None:
        raise ValueError('Claude Code session transcript is missing')
    (destination / 'claude').mkdir(parents=True)
    (destination / 'claude' / (sid + '.jsonl')).write_bytes(data)
    (destination / 'session.json').write_text(json.dumps({
        'schema_version': 1, 'client': 'claude', 'session_id': sid, 'native_workspace': str(work),
        'scope': 'one_original_client_session', 'resumption': 'native', 'credential_files_included': False}))
    load_seed(destination, 'claude', sid)


def model_binding(state, events, request):
    """Models of the assistant messages actually returned in this session."""
    path = Path(state) / 'claude'
    models = []
    for transcript in (path.glob('*.jsonl') if path.is_dir() else []):
        for line in transcript.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            model = (row.get('message') or {}).get('model') if row.get('type') == 'assistant' else None
            if model and model != '<synthetic>':
                models.append(model)
    init = [event.get('model') for event in events if event.get('type') == 'system' and event.get('subtype') == 'init']
    if not models:
        return {'verified': False, 'reason': 'claude_assistant_model_absent', 'init_model': init[-1] if init else None}
    same = len(set(models)) == 1
    return {'verified': same, 'source': 'claude_session_assistant_messages', 'model': models[-1],
            'reasoning_effort': request.get('reasoning_effort'),
            'effort_source': 'CLI --effort; the SRT policy admits only output_config.effort=high',
            'messages': len(models), 'reason': None if same else 'mixed_models'}


def run(request, profile, output, cancel, report):
    from .formal_transport import describe_layout
    profile = load_profile(profile)
    layout = describe_layout(profile, output, 'claude', request.get('readonly', False))
    root = Path(layout['root'])
    root.mkdir(parents=True)
    work, reference, cwd = Path(layout['work']), Path(layout['reference']), Path(layout['cwd'])
    shutil.copytree(request['work_source'], work)
    shutil.copytree(request['reference_source'], reference)
    shutil.copyfile(request['response_schema_file'], reference / 'formal-response-schema.json')
    if cwd != work:
        cwd.mkdir()
    readonly = bool(request.get('readonly'))
    launcher, home = root / 'launcher', root / 'claude-home'
    for path in (launcher, home):
        path.mkdir(mode=0o700)
    (launcher / 'settings.json').write_text(json.dumps(settings(readonly)))
    sid = request.get('session_id')
    if sid:
        restore(request['session_state_source'], sid, home, cwd)
    base_url, token = gateway_credentials(profile)
    prompt = Path(request['prompt_file']).read_text()
    images = [str(reference / Path(path).relative_to(request['reference_source'])) for path in request.get('images', [])]
    if images:
        prompt += '\n\nRead these local evidence images:\n' + '\n'.join(images)
    # A project moved from another client keeps its own earlier transcript for the next fresh
    # author session (output = project/worker_turns/<turn>/.benchmark-sandbox/sandbox-run).
    handoff = Path(output).resolve().parents[3] / 'claude-handoff' / 'PREVIOUS_SESSION.md'
    if not sid and request.get('role') == 'author' and handoff.is_file():
        shutil.copyfile(handoff, launcher / 'PREVIOUS_SESSION.md')
        prompt = ('This task continues an earlier attempt on this same task by another agent session that has '
                  'ended. Its own conversation transcript (your predecessor\'s work on this task) is in '
                  + str(launcher / 'PREVIOUS_SESSION.md') + '. Read it first, then continue from the current '
                  'state of the workspace.\n\n' + prompt)
    effort = request.get('reasoning_effort') or 'high'
    command = [profile['claude_executable'], '-p', '--output-format', 'stream-json', '--verbose',
               '--model', request['model'], '--effort', effort, '--settings', str(launcher / 'settings.json'),
               '--dangerously-skip-permissions', '--disallowed-tools', *WEB_TOOLS, '--add-dir', str(reference)]
    if sid:
        command += ['--resume', sid]
    mounts = [{'source': str(work), 'target': str(work), 'access': 'read' if readonly else 'write'},
              {'source': str(reference), 'target': str(reference), 'access': 'read'},
              {'source': str(launcher), 'target': str(launcher), 'access': 'read'},
              {'source': str(home), 'target': str(home), 'access': 'write'},
              {'source': str(Path(profile['claude_executable']).parent),
               'target': str(Path(profile['claude_executable']).parent), 'access': 'read'}]
    if cwd != work:
        mounts.append({'source': str(cwd), 'target': str(cwd), 'access': 'write'})
        command += ['--add-dir', str(work)]
    mounts.extend({'source': path, 'target': path, 'access': 'read'} for path in profile['runtime_read_paths'])
    masked = True  # the key only ever exists on the host and in SRT's injector
    environment = {'PATH': ':'.join(profile['controller_path']), 'CLAUDE_CONFIG_DIR': str(home),
                   'ANTHROPIC_BASE_URL': base_url, **({} if masked else {credential_variable(profile): token}),
                   'ANTHROPIC_MODEL': request['model'], 'ANTHROPIC_SMALL_FAST_MODEL': request['model'],
                   'ANTHROPIC_DEFAULT_HAIKU_MODEL': request['model'], 'ANTHROPIC_DEFAULT_SONNET_MODEL': request['model'],
                   'ANTHROPIC_DEFAULT_OPUS_MODEL': request['model'], 'CLAUDE_CODE_SUBAGENT_MODEL': request['model'],
                   'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1', 'DISABLE_AUTOUPDATER': '1',
                   'DISABLE_TELEMETRY': '1', 'DISABLE_ERROR_REPORTING': '1', 'IS_SANDBOX': '1',
                   'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                   'MKL_NUM_THREADS': '1'}
    policy = parse_policy({'schema_version': 1, 'mounts': mounts, 'cwd': str(cwd), 'timeout_seconds': None,
                           'env': environment}, root, reserved_targets=('/proc', '/dev', '/sys'))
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
                controller_path=tuple(profile['controller_path']), allowed_domains=[gateway_host(profile)],
                # An endpoint of the owner's is inspected as Messages inference; a host with a fixed rule keeps it.
                model_endpoints=[declare('anthropic_messages', profile['api_base_url'])],
                input_data=prompt.encode(),
                # A static key never enters the sandbox: SRT injects it only for the gateway host.
                **({'credential_rules': {'envVars': [{'name': credential_variable(profile), 'mode': 'mask',
                                                      'injectHosts': [gateway_host(profile)]}]},
                    'credential_environment': {credential_variable(profile): token}} if masked else {}),
                parent_proxy_environment={name: os.environ[name] for name in ('HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY')
                                          if name in os.environ},
                cancel_event=stop, harness_control=HarnessControl(stop), capture_limit_bytes=256 * 1024 * 1024))
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=execute)
    thread.start()
    events_path = root / 'events.jsonl'
    pending, offset = b'', 0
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
                        text = json.dumps(row, ensure_ascii=False)
                        if token in text:
                            stop.set()
                            violations.append({'kind': 'policy_violation', 'message': 'Gateway token appeared in output'})
                            text = text.replace(token, '[REDACTED]')
                            row = json.loads(text)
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
            raise RuntimeError('Claude Code SRT cleanup did not finish')
    if errors:
        raise errors[0]
    captured = original_events(events_path, allow_incomplete=stop.is_set())
    stderr_text = ((root / 'srt/stderr.log').read_bytes()[-16000:]).decode('utf-8', 'replace') \
        if (root / 'srt/stderr.log').is_file() else ''
    stderr_text = stderr_text.replace(token, '[REDACTED]')
    ids = [event.get('session_id') for event in captured if event.get('session_id')]
    session = root / 'session-state'
    if runtime.get('cleanup_confirmed') and ids:
        try:
            session.mkdir()
            capture(home, session_id(ids[-1]), cwd, session, work)
        except (OSError, ValueError) as error:
            shutil.rmtree(session, ignore_errors=True)
            violations.append({'kind': 'policy_violation', 'message': 'Claude Code session capture refused: ' + str(error)})
    error = provider_error(captured, stderr_text, runtime.get('returncode'))
    receipt = {**runtime, 'policy_violations': violations,
               'claude_model_binding': model_binding(session, captured, request) if session.is_dir() else None,
               'passed': runtime.get('cleanup_confirmed') is True and error is None and not violations and bool(ids),
               'work_export_complete': runtime.get('cleanup_confirmed') is True,
               'provider_error': dict(violations[0], needs_external_action=True) if violations else error}
    return {'receipt': receipt, 'events': events_path, 'work': work, 'session': session,
            'response': root / 'response.json'}
