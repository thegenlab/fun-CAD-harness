"""Interpret original DSH SDK notifications without treating an enqueue as completion."""


def session(events):
    ids = {row['session_id'] for row in events if row.get('type') == 'dsh.session'}
    if len(ids) != 1:
        raise ValueError('DSH capture must identify one SDK root session')
    return ids.pop()


def native_events(events, root_only=True):
    sid = session(events)
    for row in events:
        if row.get('method') == 'session.event':
            params = row['params']
            if not root_only or params['sessionId'] == sid:
                yield params['event']


def outcome(events):
    result = {'completed': False, 'text': None, 'usage': {}, 'provider_error': None}
    for event in native_events(events, root_only=False):
        data = event.get('data', {})
        usage = data.get('usage')
        billed = event.get('type') == 'assistant/message' or (
            event.get('type') == 'compaction/summary' and data.get('llmStreamCall') is True)
        if billed and isinstance(usage, dict):
            for key, value in usage.items():
                if isinstance(value, (int, float)):
                    result['usage'][key] = result['usage'].get(key, 0) + value
    for event in native_events(events):
        data = event.get('data', {})
        if event['type'] == 'assistant/message':
            blocks = data.get('message', {}).get('content', [])
            text = ''.join(block.get('text', '') for block in blocks if block.get('type') == 'text')
            if text:
                result['text'] = text
        elif event['type'] == 'turn/end':
            reason = data['reason']
            result['completed'] = reason['kind'] == 'completed'
            if reason['kind'] == 'error':
                result['provider_error'] = {'kind': 'provider', **reason['error']}
    for row in events:
        if row.get('type') == 'dsh.error':
            result['completed'] = False
            result['provider_error'] = row['error']
    return result


def persisted_events(state, sid):
    """Read the selected root's native log; child logs are separate sessions."""
    import json
    from pathlib import Path
    matches = list((Path(state) / 'dsh/sessions').glob('*/' + sid + '/session.v4.jsonl'))
    if len(matches) != 1:
        raise ValueError('DSH has no unique persisted SDK root session')
    rows = [json.loads(line) for line in matches[0].read_text().splitlines() if line.strip()]
    if not rows or rows[0].get('type') != 'session' or rows[0].get('id') != sid:
        raise ValueError('DSH native session header differs from the selected root')
    return rows[1:]


def model_binding(events, state=None):
    result = {'verified': False, 'source': 'native_dsh_request_header_and_context',
              'session_id': session(events), 'model': None, 'reasoning_effort': None,
              'context_window': None, 'reason': 'native_model_metadata_absent'}
    native = (persisted_events(state, result['session_id']) if state is not None else [])
    native += list(native_events(events))
    for event in native:
        data = event.get('data', {})
        if event['type'] == 'request/header':
            config = data['header']['config']
            result.update(model=config.get('model'), reasoning_effort=config.get('reasoningEffort'),
                          provider=config.get('provider'))
        elif event['type'] == 'request/context':
            result['context_window'] = data.get('contextWindow')
    result['verified'] = (result.get('provider') == 'deepseek-official'
                          and bool(result['model']) and bool(result['reasoning_effort'])
                          and isinstance(result['context_window'], int))
    if result['verified']:
        result['reason'] = 'original_sdk_session_request_metadata'
    return result
