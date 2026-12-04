"""Private native session handoff for the maintained formal-turn backends."""
import base64
import hashlib
import json
import re
import os
import stat
from pathlib import Path
import uuid


MAX_STATE_BYTES = 64 * 1024 * 1024
MAX_DSH_STATE_BYTES = 256 * 1024 * 1024
MANAGED_WORK_CONTROL_NAMES = frozenset({
    '.cursor', '.claude', '.git', '.mcp.json', '.agents', '.codex', '.cursorignore', '.bashrc',
})
DRAFT_PROJECT_CONTROL_NAMES = frozenset({
    'workflow.json', 'task.md', 'criteria.json', 'criteria.lock.json', 'frozen_experiment.json', 'mode.json',
    'construction_budget.json', 'construction_budget.json.lock', 'workflow_runtime.json', 'construction_supervisor.json',
})


def exclude_work_path(relative):
    """Keep ordinary draft outputs; recreate only identified local controls."""
    parts = Path(relative).parts
    if not parts:
        return False
    if parts[0] in MANAGED_WORK_CONTROL_NAMES:
        return True
    if parts[0] != '.cadharness-draft':
        return False
    tail = parts[1:]
    if any(part in MANAGED_WORK_CONTROL_NAMES or part == '.benchmark-sandbox' for part in tail):
        return True
    if len(tail) < 4 or tail[:2] != ('.runtime_runs', 'projects'):
        return False
    name = tail[3]
    if name in DRAFT_PROJECT_CONTROL_NAMES:
        return True
    if name.startswith('construction_budget.json.') and name.endswith('.tmp'):
        return True
    if name.startswith('sandbox-stop-') and name.endswith('.json'):
        return True
    return tail[3:5] == ('trajectory', 'pending')


def session_id(value):
    # Kimi names sessions 'session_<uuid>'; the other clients use the bare UUID.
    bare = value[len('session_'):] if isinstance(value, str) and value.startswith('session_') else value
    if not isinstance(bare, str) or str(uuid.UUID(bare)) != bare.lower():
        raise ValueError('A native session UUID is required')
    return value


def original_events(path, *, allow_incomplete=False):
    source = Path(path)
    if not source.is_file():
        return []
    rows = []
    data = source.read_bytes()
    lines = data.splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except ValueError:
            if allow_incomplete and index == len(lines) - 1 and not data.endswith(b'\n'):
                break
            raise
        rows.append(value.get('event', value))
    return rows


def observed_session(client, events):
    from . import agent_adapter
    if agent_adapter.get(client) is not None:
        return agent_adapter.observed_session(events)
    if client == 'dsh':
        from .dsh_events import session
        return session_id(session(events))
    ids = []
    for event in events:
        value = (event.get('thread_id') if client == 'codex' and event.get('type') == 'thread.started'
                 else event.get('session_id') if client in ('cursor', 'claude')
                 else event.get('session_id') if client == 'kimi' and event.get('type') == 'session.resume_hint'
                 else None)
        if value and value not in ids:
            ids.append(session_id(value))
    if len(ids) != 1:
        raise ValueError('Native events must identify exactly one original session')
    return ids[0]


def load_seed(source, client, expected_id):
    source = Path(source)
    if (source / 'session.json').stat().st_size > 64 * 1024:
        raise ValueError('Native session metadata exceeds its declared bound')
    metadata = json.loads((source / 'session.json').read_text(encoding='utf-8'))
    expected_id = session_id(expected_id)
    if metadata.get('client') != client or metadata.get('session_id') != expected_id:
        raise ValueError('Private session seed does not match this original client session')
    native_bytes = 0
    from .agent_adapter import STATE_PREFIX, get as registered_adapter
    adapter_client = registered_adapter(client) is not None
    for path in source.rglob('*'):
        if path.is_symlink():
            raise ValueError('A private native session seed cannot contain links')
        if not path.is_file():
            continue
        relative = path.relative_to(source).as_posix()
        allowed = (relative == 'session.json' or
            client == 'dsh' and relative.startswith(('dsh/sessions/', 'dsh/storages/', 'dsh/attachments/')) or
            client == 'codex' and relative.startswith('codex/sessions/') and relative.endswith('.jsonl') or
            client == 'cursor' and relative in {'cursor/meta.json', 'cursor/store.db', 'cursor/store.db-wal', 'cursor/store.db-shm'} or
            client == 'kimi' and relative.startswith('kimi/session/') or
            adapter_client and relative.startswith(STATE_PREFIX) or
            client == 'claude' and re.fullmatch(r'claude/[0-9a-f-]{36}\.jsonl', relative) is not None)
        if not allowed:
            raise ValueError('A session seed contains data outside its one native session')
        if relative != 'session.json':
            native_bytes += path.stat().st_size
    if native_bytes > (MAX_DSH_STATE_BYTES if client == 'dsh' else MAX_STATE_BYTES):
        raise ValueError('Own native session exceeds the private handoff bound')
    if client == 'dsh':
        from .dsh_events import persisted_events
        persisted_events(source, expected_id)
    return metadata


def _copy(source, target):
    if source.is_symlink() or not source.is_file():
        raise ValueError('Native session state must contain ordinary files')
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as stream:
        stream.write(source.read_bytes())
    target.chmod(0o600)


def restore_session(client, formal, home, work, cursor_config=None):
    """Restore only the already selected session before the original client starts."""
    if not formal or not formal.get('session_id'):
        return
    source = Path(formal['session_seed'])
    sid = session_id(formal['session_id'])
    metadata = load_seed(source, client, sid)
    if client == 'codex':
        files = list((source / 'codex/sessions').rglob('*.jsonl'))
        if len(files) != 1:
            raise ValueError('Codex resume requires exactly its own original rollout')
        first = json.loads(files[0].read_bytes().splitlines()[0])
        if first.get('type') != 'session_meta' or first.get('payload', {}).get('id') != sid:
            raise ValueError('Codex rollout identity differs from native session metadata')
        _copy(files[0], Path(home) / '.codex/sessions' / files[0].relative_to(source / 'codex/sessions'))
    elif client == 'cursor':
        target = Path(cursor_config) / 'chats' / hashlib.md5(str(Path(work).resolve()).encode()).hexdigest() / sid
        files = list((source / 'cursor').iterdir())
        if not any(path.name == 'store.db' for path in files):
            raise ValueError('Cursor native store is absent')
        for path in files:
            if path.name not in {'meta.json', 'store.db', 'store.db-wal', 'store.db-shm'}:
                raise ValueError('Unexpected file in a single Cursor session seed')
            _copy(path, target / path.name)
        if os.name == 'posix':
            owner = Path(cursor_config).stat()
            for path in [target.parent.parent, target.parent, target, *target.iterdir()]:
                os.chown(path, owner.st_uid, owner.st_gid)
    else:
        raise ValueError('Unsupported native client')


def capture_session(client, formal, home, work, events_path, cursor_config=None):
    """Collect current native state after owned writers stop; never collect auth."""
    if not formal:
        return {}
    events = original_events(events_path, allow_incomplete=True)
    sid = observed_session(client, events)
    if formal.get('session_id') and sid != formal['session_id']:
        raise ValueError('Original client returned a different resumed session')
    selected = {}
    if client == 'codex':
        root = Path(home) / '.codex/sessions'
        matches = []
        for path in root.rglob('*.jsonl'):
            if path.is_symlink():
                raise ValueError('A native rollout must be an ordinary file')
            first = json.loads(path.read_bytes().splitlines()[0])
            if first.get('type') == 'session_meta' and first.get('payload', {}).get('id') == sid:
                matches.append(path)
        if len(matches) != 1:
            raise ValueError('Native Codex session has no unique persisted rollout')
        selected['codex/sessions/' + matches[0].relative_to(root).as_posix()] = matches[0].read_bytes()
    else:
        root = Path(cursor_config) / 'chats' / hashlib.md5(str(Path(work).resolve()).encode()).hexdigest() / sid
        if not (root / 'store.db').is_file():
            raise ValueError('Native Cursor session database is absent')
        for name in ('meta.json', 'store.db', 'store.db-wal', 'store.db-shm'):
            path = root / name
            if path.is_file():
                if path.is_symlink():
                    raise ValueError('Native Cursor store must be an ordinary file')
                selected['cursor/' + name] = path.read_bytes()
    if sum(map(len, selected.values())) > MAX_STATE_BYTES:
        raise ValueError('Own native session exceeds the private handoff bound')
    selected['session.json'] = (json.dumps({'schema_version': 1, 'client': client,
        'session_id': sid, 'native_workspace': str(work), 'scope': 'one_original_client_session',
        'resumption': 'native', 'credential_files_included': False}, indent=2) + '\n').encode()
    return selected


def encoded_session(client, config):
    home = Path(config['srt_output']) / 'private-home'
    if not config.get('formal_turn') or not original_events(home / 'events.jsonl'):
        return {}
    return {'session-state/' + name: base64.b64encode(data).decode('ascii')
        for name, data in capture_session(client, config.get('formal_turn'), home,
            config['work'], home / 'events.jsonl', config.get('client_state')).items()}


def codex_arguments(arguments, formal):
    if not formal:
        return arguments
    if arguments[-1] != '-':
        raise ValueError('Formal Codex must retain its original stdin prompt')
    result = [arg for arg in arguments[:-1] if arg != '--ephemeral']
    window = formal.get('context_window')
    if window is not None:
        if type(window) is not int or window <= 0:
            raise ValueError('Context window must be a positive integer')
        result += ['-c', 'model_context_window=' + str(window),
                   '-c', 'model_auto_compact_token_limit=' + str(int(window * .85))]
    if formal.get('response_schema'):
        result += ['--output-schema', formal['response_schema']]
    if formal.get('response_file'):
        result += ['--output-last-message', formal['response_file']]
    for path in formal.get('images', []):
        result += ['--image', path]
    if formal.get('session_id'):
        result += ['resume', session_id(formal['session_id'])]
    return result + ['-']


def cursor_arguments(arguments, formal):
    if not formal:
        return arguments
    if formal.get('session_id'):
        return arguments + ['--resume', session_id(formal['session_id'])]
    return arguments


def relay_original_event(config, row, account, emit):
    if not config.get('formal_turn'):
        return
    def values(value):
        if isinstance(value, dict):
            return [part for item in value.values() for part in values(item)]
        if isinstance(value, list):
            return [part for item in value for part in values(item)]
        return [value] if isinstance(value, str) and len(value) >= 16 else []
    event = row.get('event', row)
    line = json.dumps(event)
    if any(value in line for value in values(json.loads(account))):
        raise RuntimeError('Known account value withheld native event publication')
    emit('original_event', event=event)


def work_export_issues(root):
    """Name unsupported ordinary outputs so partial exports cannot look complete."""
    root = Path(root)
    ignored = {'CODEX_PREFLIGHT_WRITE.txt', 'CURSOR_BINDING_VALIDATION.txt'}
    issues = []
    for folder, directories, filenames in os.walk(root, followlinks=False):
        parent = Path(folder)
        for name in list(directories):
            path = parent / name
            relative = path.relative_to(root)
            if exclude_work_path(relative):
                directories.remove(name)
                continue
            if path.is_symlink() or not stat.S_ISDIR(path.lstat().st_mode):
                issues.append({'path': relative.as_posix(), 'reason': 'unsupported_directory'})
                directories.remove(name)
        for name in filenames:
            path = parent / name
            relative = path.relative_to(root)
            if exclude_work_path(relative) or name in ignored:
                continue
            if name in {'auth.json', 'credentials.json'} or not stat.S_ISREG(path.lstat().st_mode):
                issues.append({'path': relative.as_posix(), 'reason': 'unsupported_ordinary_file'})
    return issues
