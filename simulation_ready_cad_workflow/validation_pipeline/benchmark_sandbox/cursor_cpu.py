"""Original Cursor CLI in the strict native CPU SRT boundary (CE).

SRT is the filesystem/network boundary: the turn sees only its own work copy,
its own reference copy, the Cursor/CAD runtime and a fresh private home. The
network allows only Cursor's domains. Cursor's own OS sandbox is unavailable on
CE kernels (no Landlock V3), so Cursor runs with its sandbox disabled and Shell
allowed by its permission list. Web search stays unapproved (headless rejects
it). Cursor rewrites its own config at startup, so the config folder is
writable; a successful web/MCP tool call or a changed approval setting is a
policy violation that stops the turn.

The login reaches the client as a one-file handoff: the in-sandbox launcher
writes it, waits for the client to read and close it, deletes it, and only then
releases the prompt. The Cursor node binary is execute-only, so the running
client is not dumpable and same-uid tools cannot read its memory.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import threading

from .execution import HarnessControl
from .host_identity import selected_host
from .formal_state import capture_session, original_events, restore_session
from .policy import parse_policy
from .srt import run_srt

ALLOWED_DOMAINS = ['*.cursor.sh', 'cursor.com', '*.cursor.com']
PROFILE_FIELDS = {'schema_version', 'backend', 'allocation_id', 'node', 'uid', 'python_executable',
                  'cursor_root', 'srt_node', 'srt_entrypoint', 'tini', 'controller_path',
                  'runtime_read_paths', 'normal_account_source', 'cad_python', 'chrono_python'}
QUOTA_TERMS = ('usage limit', 'quota', 'rate_limit', 'rate limit', 'out of usage', 'spend limit')
AUTH_TERMS = ('unauthorized', 'authentication', 'token_revoked', 'not logged in', 'login required', '401',
              'actionrequirederror', 'data retention policy')  # account needs a person to act


GATEWAY_KEY_ENV = 'CURSOR_GATEWAY_API_KEY'
# Gateway mode (profile has api_base_url): original Cursor CLI local provider mode
# (cursor-agent-local --authless) against an HTTPS Anthropic Messages gateway such as
# relay.example.com. No Cursor login exists; normal_account_source is the gateway key file,
# which SRT masks and injects only for the gateway host. The in-sandbox adapter
# (cursor_gateway_shim) sets adaptive thinking and the experiment effort, and SRT's
# strict-ccpool-inference-only-v1 refuses any other model or effort.
GATEWAY = {'effort': 'high', 'min_max_tokens': 32000, 'max_output_tokens': 64000,
           'context_length': 200000, 'timeout_seconds': 180}


def installed_models(profile):
    """Where `bench setup -a cursor` keeps the model list of the installation's Cursor CLI: beside the copy of
    its release (cursor_root), named after it. The model binding reads it (formal_transport). None for a
    profile without a local copy of the CLI (a cluster guest)."""
    if not profile.get('cursor_root'):
        return None
    root = Path(profile['cursor_root'])
    return root.with_name(root.name + '.models.json')


def parse_model_list(text):
    """`cursor-agent models`: one `id - label` line per model; the CLI marks the account's default model with
    " (default)", which is not part of the label a turn reports."""
    rows = (re.match(r'^(\S+) - (.+?)(?: \(default\))?\s*$', line) for line in text.splitlines())
    return {row.group(1): {'display_name': row.group(2)} for row in rows if row}


def gateway_host(profile):
    return profile['api_base_url'].split('://', 1)[1]


def gateway_affinity(request, output):
    """Stable gateway session per project: a turn, its continue retries and resumes keep one upstream cache.

    Turns within a project run one at a time, so the project path is a stable, unique key."""
    import uuid
    # output = <project>/worker_turns/<turn>/.benchmark-sandbox/sandbox-run
    path = Path(output).resolve()
    project = path.parents[3] if len(path.parents) > 3 and path.parents[2].name == 'worker_turns' else path
    seed = str(project)
    return {'session_id': str(uuid.uuid5(uuid.NAMESPACE_URL, 'cursor-gateway:' + seed)),
            'device_id': hashlib.sha256(b'cadharness-cursor-gateway').hexdigest()}


def load_profile(value):
    gateway = 'api_base_url' in value
    fields = PROFILE_FIELDS | {'api_base_url'} if gateway else PROFILE_FIELDS
    if set(value) != fields or value['schema_version'] != 1 or value['backend'] != 'cpu_native_cursor':
        raise ValueError('Use the documented native Cursor CPU profile fields')
    if gateway:
        if not re.fullmatch(r'https://[0-9a-z.-]+', value['api_base_url']):
            raise ValueError('A Cursor gateway must be an exact https://host base URL')
        policy = Path(value['srt_entrypoint']).parent / 'sandbox/deepseek-inference-policy.mjs'
        text = policy.read_text() if policy.is_file() else ''
        if 'strict-ccpool-inference-only-v1' not in text or ("'%s'" % gateway_host(value)) not in text:
            raise ValueError('Install the gateway inference-only SRT policy for this gateway first')
    if not selected_host(value):
        raise ValueError('Cursor runtime requires its selected non-root CPU allocation or local host')
    for name in ('python_executable', 'normal_account_source', 'cad_python', 'chrono_python'):
        if not Path(value[name]).is_absolute() or not Path(value[name]).is_file():
            raise ValueError('Missing absolute Cursor runtime path: ' + name)
    root = Path(value['cursor_root'])
    node = root / 'node'
    if not root.is_absolute() or not (root / 'index.js').is_file() or not node.is_file():
        raise ValueError('cursor_root must hold the original Cursor node and index.js')
    # An unreadable executable makes the exec'd client non-dumpable (no same-uid memory reads).
    if stat.S_IMODE(node.stat().st_mode) & 0o444 or not os.access(node, os.X_OK):
        raise ValueError('The Cursor node binary must be execute-only (chmod 111)')
    account = Path(value['normal_account_source']).resolve()
    for path in [*value['runtime_read_paths'], str(root)]:
        if not Path(path).is_absolute() or account.is_relative_to(Path(path).resolve()):
            raise ValueError('Public runtime grants cannot expose the Cursor login')
    return value


def provider_error(events, stderr_text):
    """Classify a failed original turn; quota/auth are account-scoped for the campaign."""
    if any(event.get('type') == 'result' and event.get('subtype') == 'success' and event.get('is_error') is False
           for event in events):
        return None
    messages = [json.dumps(event, ensure_ascii=False) for event in events
                if event.get('type') in {'result', 'error'} or 'error' in event]
    message = '\n'.join(messages + [stderr_text.strip()]).strip()
    if not message:
        return None
    lowered = message.lower()
    if any(term in lowered for term in QUOTA_TERMS):
        return {'kind': 'quota', 'message': message[-4000:], 'needs_external_action': True}
    if any(term in lowered for term in AUTH_TERMS):
        return {'kind': 'auth', 'message': message[-4000:], 'needs_external_action': True}
    return {'kind': 'provider', 'message': message[-4000:]}


def gateway_summary(path):
    """What the in-sandbox adapter sent (sandbox-writable, so diagnostic; SRT's policy is the enforcement)."""
    rows = []
    for line in (read_private(path) or b'').decode('utf-8', 'replace').splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    messages = [row for row in rows if row.get('path') == '/v1/messages']
    count = lambda key: {str(k): sum(1 for row in messages if row.get(key) == k)
                         for k in sorted({row.get(key) for row in messages}, key=str)}
    errors = ['%s %s' % (row.get('status'), str(row.get('error') or row.get('stream_error'))[:300])
              for row in rows if row.get('status') != 200 or row.get('stream_error')]
    return {'requests': len(rows), 'messages_requests': len(messages), 'status': count('status'),
            'model': count('model'), 'effort': count('effort'), 'thinking': count('thinking'),
            'max_tokens': count('max_tokens'), 'errors': errors[-20:]}


GUARDED_SETTINGS = ('approvalMode', 'permissions', 'autoAcceptWebSearch')


def violation(event):
    """A forbidden tool that actually ran (web search/fetch or a non-listing MCP call)."""
    if event.get('type') != 'tool_call' or event.get('subtype') != 'completed':
        return None
    call = event.get('tool_call') or {}
    for name, value in call.items():
        lowered = name.lower()
        forbidden = 'web' in lowered or ('mcp' in lowered and name != 'getMcpToolsToolCall')
        if forbidden and isinstance(value, dict) and 'success' in (value.get('result') or {}):
            return {'kind': 'policy_violation', 'tool': name,
                    'message': 'Forbidden %s completed inside a formal Cursor turn' % name}
    return None


def symlink_free(root):
    """True when no path under root (inclusive) is a symlink; the sandbox can write here."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        return False
    unreadable = []
    # A folder the host cannot list could hide a link; fail closed.
    for folder, names, files in os.walk(root, followlinks=False, onerror=unreadable.append):
        for name in names + files:
            if os.path.islink(os.path.join(folder, name)):
                return False
    return not unreadable


def read_private(path, limit=None):
    """Read a sandbox-writable file without following a planted link."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    with os.fdopen(descriptor, 'rb') as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            return None
        if limit is not None:
            size = os.fstat(stream.fileno()).st_size
            stream.seek(max(0, size - limit))
        return stream.read()


def handoff_failure(inner, runtime, sandbox_stderr, gateway, login_left):
    """The provider error of a turn whose login was not confirmed removed. Either the handoff began and was not
    seen through (the launcher's receipt says it wrote the login, or the login is still in the private home),
    or the sandbox ended before its launcher wrote any login (bubblewrap failed to start, say), which is said
    as the sandbox runtime reported it, not as a handoff that never began."""
    if gateway or login_left or inner.get('auth_written') is True:
        return {'kind': 'sandbox', 'message': 'Cursor login handoff was not confirmed removed'}
    error = runtime.get('error') or {}
    said = sandbox_stderr.strip()
    return {'kind': 'sandbox', 'message': 'The sandbox did not start the Cursor launcher: '
            + str(error.get('message') or runtime.get('status')) + (': ' + said[-1000:] if said else '')}


def guarded_settings(path):
    try:
        value = json.loads(read_private(path) or b'')
    except ValueError:
        return None
    # Cursor adds its own defaults (e.g. sandbox.networkAccess) at startup; only these are ours.
    return {**{key: value.get(key) for key in GUARDED_SETTINGS},
            'sandbox_mode': (value.get('sandbox') or {}).get('mode')}


def _cursor_config(config_dir, state, work, readable, writable, data_dir):
    from .formal_cursor_policy import build_policy
    policy = build_policy(work=str(work), readable=[str(path) for path in readable],
                          writable=[str(path) for path in writable],
                          private=[str(config_dir), str(state)], hook_log=str(state / 'formal-hook-events.jsonl'),
                          terminal_data_roots=[str(data_dir)])
    permissions = policy['permissions']
    # Cursor's OS sandbox is unavailable; Shell runs inside the SRT boundary.
    permissions['allow'] = permissions['allow'] + ['Shell(*)']
    # 'allowlist' rejects any shell command Cursor cannot parse (e.g. heredocs with
    # '@'/'%'), which headless mode turns into a refusal the original runs never saw.
    # 'unrestricted' runs them; web search stays unapproved (autoAcceptWebSearch false,
    # verified rejected in this mode) and the watchdog still stops any web/MCP call.
    (config_dir / 'cli-config.json').write_text(json.dumps({
        'version': 1, 'approvalMode': 'unrestricted', 'permissions': permissions,
        'autoAcceptWebSearch': False, 'sandbox': {'mode': 'disabled'}}))
    (config_dir / 'mcp.json').write_text('{"mcpServers":{}}')
    # Chats live in the state folder so the session capture finds them in one place.
    (state / 'chats').mkdir()
    (config_dir / 'chats').symlink_to(state / 'chats')
    return policy


def run(request, profile, output, cancel, report):
    from .formal_transport import describe_layout
    profile = load_profile(profile)
    layout = describe_layout(profile, output, 'cursor', request.get('readonly', False))
    root = Path(layout['root'])
    root.mkdir(parents=True)
    work, reference, cwd = Path(layout['work']), Path(layout['reference']), Path(layout['cwd'])
    shutil.copytree(request['work_source'], work)
    shutil.copytree(request['reference_source'], reference)
    shutil.copyfile(request['response_schema_file'], reference / 'formal-response-schema.json')
    if cwd != work:
        cwd.mkdir()
    launcher, config_dir, state = root / 'launcher', root / 'cursor-config', root / 'cursor-state'
    for path in (launcher, config_dir, state):
        path.mkdir(mode=0o700)
    data_dir = state / 'data'
    data_dir.mkdir()
    readonly = bool(request.get('readonly'))
    _cursor_config(config_dir, state, work, [work, reference] + ([cwd] if cwd != work else []),
                   [cwd] if readonly else [work], data_dir)
    formal = {'session_id': request.get('session_id'), 'session_seed': request.get('session_state_source')}
    if formal['session_id']:
        restore_session('cursor', formal, None, work, cursor_config=config_dir)
    shutil.copyfile(request['prompt_file'], launcher / 'prompt.txt')
    gateway = 'api_base_url' in profile
    for name in ('cursor_cpu_inner.py', 'agents/startup_observation.py') + (('cursor_gateway_shim.py',) if gateway else ()):
        shutil.copyfile(Path(__file__).with_name(name) if '/' not in name else Path(__file__).parent / name,
                        launcher / Path(name).name)
    argv = [str(Path(profile['cursor_root']) / 'node'), str(Path(profile['cursor_root']) / 'index.js')]
    if gateway:
        # '{gateway}' becomes the in-sandbox adapter's loopback URL; Cursor's own key value is unused.
        argv += ['--authless', '--base-url', '{gateway}', '--local-agent-api-key', 'srt-gateway']
    argv += ['--print', '--output-format', 'stream-json',
             '--sandbox', 'disabled', '--trust', '--disable-project-configs', '--disable-auto-update',
             '--workspace', str(work)]
    if request.get('model') is not None:
        argv += ['--model', request['model']]
    if formal['session_id']:
        argv += ['--resume', formal['session_id']]
    gateway_log = state / 'gateway-requests.jsonl'
    environment = {'CURSOR_CONFIG_DIR': str(config_dir), 'CURSOR_DATA_DIR': str(data_dir), 'NODE_USE_ENV_PROXY': '1'}
    if gateway:
        environment['CURSOR_ENABLE_AUTHLESS'] = '1'
    (launcher / 'inner.json').write_text(json.dumps({
        'argv': argv, 'cwd': str(cwd), 'prompt': str(launcher / 'prompt.txt'),
        'receipt': str(state / 'inner-receipt.json'), 'stderr': str(state / 'client.stderr.log'),
        'env': environment,
        **({'gateway': {**GATEWAY, 'model': request['model'], 'upstream_host': gateway_host(profile),
                        'key_env': GATEWAY_KEY_ENV, 'log': str(gateway_log),
                        **gateway_affinity(request, output)}} if gateway else {})}))
    mounts = [{'source': str(work), 'target': str(work), 'access': 'read' if readonly else 'write'},
              {'source': str(reference), 'target': str(reference), 'access': 'read'},
              {'source': str(launcher), 'target': str(launcher), 'access': 'read'},
              {'source': str(config_dir), 'target': str(config_dir), 'access': 'write'},
              {'source': str(state), 'target': str(state), 'access': 'write'},
              {'source': profile['cursor_root'], 'target': profile['cursor_root'], 'access': 'read'}]
    if cwd != work:
        mounts.append({'source': str(cwd), 'target': str(cwd), 'access': 'write'})
    mounts.extend({'source': path, 'target': path, 'access': 'read'} for path in profile['runtime_read_paths'])
    policy = parse_policy({'schema_version': 1, 'mounts': mounts, 'cwd': str(cwd), 'timeout_seconds': None,
        'env': {'PATH': ':'.join(profile['controller_path']), 'PYTHONDONTWRITEBYTECODE': '1',
                'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}}, root,
        reserved_targets=('/proc', '/dev', '/sys'))
    expected_settings = guarded_settings(config_dir / 'cli-config.json')
    violations = []
    if gateway:
        key = Path(profile['normal_account_source']).read_text().strip()
        login, secrets = None, [key]
        if len(key) < 24:
            raise ValueError('Configured gateway key file is empty')
        credentials = {'credential_rules': {'envVars': [{'name': GATEWAY_KEY_ENV, 'mode': 'mask',
                                                         'injectHosts': [gateway_host(profile)]}]},
                       'credential_environment': {GATEWAY_KEY_ENV: key}}
    else:
        login = Path(profile['normal_account_source']).read_bytes()
        secrets = [value for value in json.loads(login).values() if isinstance(value, str) and len(value) > 24]
        credentials = {}
    if not secrets:
        raise ValueError('Configured Cursor login has no token values')
    runtime, errors = {}, []
    # Our own stop: Harness cancellation sets it, and so does a policy violation,
    # so a violation is reported as such rather than as a Harness cancellation.
    stop, finished = threading.Event(), threading.Event()

    def bridge():
        while not finished.is_set():
            if cancel.wait(.2):
                stop.set()
                return
    threading.Thread(target=bridge, daemon=True).start()

    def execute():
        try:
            runtime.update(run_srt(policy, [profile['python_executable'], '-I', str(launcher / 'cursor_cpu_inner.py'),
                str(launcher / 'inner.json')], root / 'srt', node_executable=profile['srt_node'],
                srt_entrypoint=profile['srt_entrypoint'], tini_executable=profile['tini'],
                controller_path=tuple(profile['controller_path']),
                allowed_domains=[gateway_host(profile)] if gateway else ALLOWED_DOMAINS,
                input_data=login, **credentials,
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
                        if any(secret in text for secret in secrets):
                            stop.set()
                            raise ValueError('Cursor login value appeared in public output')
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
            raise RuntimeError('Cursor SRT cleanup did not finish')
    if errors:
        raise errors[0]
    captured = original_events(events_path, allow_incomplete=stop.is_set())
    inner = {}
    try:
        inner = json.loads(read_private(state / 'inner-receipt.json') or b'{}')
    except ValueError:
        pass
    stderr_text = (read_private(state / 'client.stderr.log', 16000) or b'').decode('utf-8', 'replace')
    # The host must never follow a link the agent planted into its writable chat store.
    chats_intact = (os.path.islink(config_dir / 'chats')
                    and os.readlink(config_dir / 'chats') == str(state / 'chats')
                    and symlink_free(state / 'chats'))
    if not chats_intact:
        violations.append({'kind': 'policy_violation', 'message': 'Cursor chat store contains a planted link'})
    leftover = Path(runtime.get('private_home', root / 'srt/private-home')) / '.config/cursor/auth.json'
    # Gateway mode delivers no Cursor login at all.
    login_removed = (inner.get('prompt_released') is True if gateway else
                     inner.get('auth_removed_before_prompt') is True) and not leftover.exists()
    gateway_requests = gateway_summary(gateway_log) if gateway else None
    if gateway_requests and gateway_requests['errors']:
        stderr_text += '\ngateway: ' + '\n'.join(gateway_requests['errors'])
    for secret in secrets:
        stderr_text = stderr_text.replace(secret, '[REDACTED]')
    session = root / 'session-state'
    if runtime.get('cleanup_confirmed') and captured and chats_intact:
        try:
            # state/chats is the real, link-free store behind config_dir/chats.
            files = capture_session('cursor', formal, None, work, events_path, cursor_config=state)
        except ValueError:
            files = {}
        for name, data in files.items():
            target = session / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    completed = any(event.get('type') == 'result' and event.get('subtype') == 'success'
                    and event.get('is_error') is False for event in captured)
    settings_changed = guarded_settings(config_dir / 'cli-config.json') != expected_settings
    if settings_changed:
        violations.append({'kind': 'policy_violation', 'message': 'Cursor approval settings changed during the turn'})
    receipt = {**runtime, 'inner': inner, 'login_removed_before_prompt': login_removed,
               **({'gateway': {'base_url': profile['api_base_url'], 'adapter': GATEWAY,
                               'requests': gateway_requests}} if gateway else {}),
               'policy_violations': violations, 'approval_settings_changed': settings_changed,
               'passed': runtime.get('cleanup_confirmed') is True and completed and login_removed,
               'work_export_complete': runtime.get('cleanup_confirmed') is True,
               'provider_error': None if completed else provider_error(captured, stderr_text)}
    if violations:
        receipt['passed'] = False
        receipt['provider_error'] = dict(violations[0], needs_external_action=True)
    elif not login_removed and receipt['provider_error'] is None and not cancel.is_set():
        said = (read_private(root / 'srt/stderr.log', 16000) or b'').decode('utf-8', 'replace')
        for secret in secrets:
            said = said.replace(secret, '[REDACTED]')
        receipt['provider_error'] = handoff_failure(inner, runtime, said, gateway, leftover.exists())
    return {'receipt': receipt, 'events': events_path, 'work': work, 'session': session,
            'response': root / 'response.json'}
