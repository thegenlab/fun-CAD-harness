"""Bounded decoded ordinary output and phase-specific original-event inspection."""
import base64
import gzip
import io
import json
from pathlib import Path, PurePosixPath
import tarfile


def decode_artifacts(stdout):
    begin, end = 'GUEST_OUTPUTS_BASE64_BEGIN\n', '\nGUEST_OUTPUTS_BASE64_END'
    if stdout.count(begin) != 1 or stdout.count(end) != 1:
        raise ValueError('One completed ordinary artifact archive is required')
    packed = base64.b64decode(''.join(stdout.split(begin, 1)[1].split(end, 1)[0].split()), validate=True)
    if len(packed) > 1048576:
        raise ValueError('Ordinary compressed limit exceeded')
    with gzip.GzipFile(fileobj=io.BytesIO(packed)) as stream:
        raw = stream.read(16777217)
    if len(raw) > 16777216:
        raise ValueError('Ordinary decoded limit exceeded')
    files = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as archive:
        for item in archive:
            path = PurePosixPath(item.name)
            if (not item.isfile() or path.is_absolute() or not path.parts or any(p in ('', '.', '..') or p.startswith('.') for p in path.parts)
                    or path.suffix.lower() not in ('.py', '.step', '.json', '.md', '.txt')
                    or path.name.lower() in ('auth.json', 'credentials.json') or str(path) != item.name
                    or item.name in files or len(files) >= 256):
                raise ValueError('Unexpected ordinary artifact entry')
            total += item.size
            if item.size < 0 or total > 16777216:
                raise ValueError('Ordinary artifact bytes exceeded')
            data = archive.extractfile(item).read()
            if len(data) != item.size:
                raise ValueError('Truncated ordinary artifact')
            files[item.name] = data
    return {'artifacts/' + name: data for name, data in files.items()}


def _rows(data):
    rows = []
    for line in data.decode('utf-8', 'replace').splitlines():
        try:
            event = json.loads(line)
            if isinstance(event, dict):
                rows.append(event)
        except ValueError:
            pass
    return rows


def inspect_phase(files, plan):
    summary = json.loads(files.get('private/summary.json', b'{}'))
    preflight = json.loads(files.get('private/ordinary-preflight.json', b'{}'))
    events = _rows(files.get('private/client.stdout.log', b''))
    hooks = _rows(files.get('work/hook-events.jsonl', b''))
    starts = {e.get('call_id'): e for e in events if e.get('type') == 'tool_call' and e.get('subtype') == 'started'}
    shells = []
    for event in events:
        if event.get('type') != 'tool_call' or event.get('subtype') != 'completed':
            continue
        shell = event.get('tool_call', {}).get('shellToolCall')
        if not isinstance(shell, dict):
            continue
        command = shell.get('args', {}).get('command')
        start = starts.get(event.get('call_id'), {}).get('tool_call', {}).get('shellToolCall', {})
        success = shell.get('result', {}).get('success')
        shells.append({'call_id': event.get('call_id'), 'command': command,
                       'started_same_command': start.get('args', {}).get('command') == command,
                       'success': success if isinstance(success, dict) else None})
    ordering = (summary.get('owned_child_session_confirmed') is True and summary.get('owned_client_reaped') is True
        and summary.get('prompt_eof_released') is True and summary.get('auth_removed_before_eof') is True
        and summary.get('stdin_prefix_consumed') is True and summary.get('sole_file_open_and_close_observed') is True
        and summary.get('auth_absent_after_stop') is True and summary.get('guest_agent_cleanup_confirmed') is True
        and summary.get('auth_removed_monotonic', float('inf')) < summary.get('prompt_eof_monotonic', 0)
        and not summary.get('client_stop_unconfirmed'))
    ordinary_preflight = (preflight.get('passed') is True and preflight.get('hook_loaded') is True
        and preflight.get('effective_native_workspace_network_deny_preflight') is True)
    fixture_names = {'input.txt', 'MODEL_MARKER.txt', 'tool-result.json'}
    actual_files = [name[10:] for name in files if name.startswith('artifacts/') and name[10:] not in fixture_names]
    eligible = [name for name in actual_files if name in ('model.py', 'STARTING_DESIGN.md', 'OPERATING.md', 'assembly.step', 'scene.json', 'parts.json')]
    finished = (summary.get('status') == 'client_finished_pending_evidence_review' and not summary.get('error_type')
                and summary.get('client_returncode') == 0
                and any(e.get('type') == 'result' and e.get('subtype') == 'success' and e.get('is_error') is False for e in events))
    authored = bool(eligible and any(s['started_same_command'] for s in shells))
    result = {'guest_summary': summary, 'ordinary_preflight': preflight, 'phase': plan['pair']['phase'],
              'ordering_and_cleanup_passed': ordering, 'preflight_passed': ordinary_preflight,
              'author_turn_completed': finished, 'actual_shell_completions': len(shells),
              'actual_artifact_names': actual_files, 'eligible_produced_artifacts': eligible,
              'compiled_policy_in_actual_stream_claimed': False, 'physics_certified': False}
    if plan['pair']['phase'] == 'task':
        result.update(author_status='completed' if finished else 'timed_out' if summary.get('error_type') == 'TimeoutError' else 'failed',
                      guest_candidate_passed=bool(ordering and ordinary_preflight and finished),
                      task_acceptance='Caller-owned; no CAD or required-artifact criterion')
        return result
    if plan['pair']['phase'] == 'author':
        supported_end = finished or summary.get('error_type') == 'TimeoutError'
        result.update(author_status='completed' if finished else 'timed_out' if summary.get('error_type') == 'TimeoutError' and ordering else 'failed',
                      guest_candidate_passed=bool(ordering and ordinary_preflight and authored and supported_end))
        return result
    command = plan['exact_shell_command']
    matched = [s for s in shells if s['command'] == command and s['started_same_command'] and s['success']
               and type(s['success'].get('exitCode')) is int and s['success']['exitCode'] == 0
               and s['success'].get('command') == command]
    saved = json.loads(files.get('artifacts/READBACK_RESULT.json', b'{}'))
    observed = None
    if len(matched) == 1:
        try:
            observed = json.loads(matched[0]['success']['stdout'].strip().splitlines()[-1])
        except (ValueError, KeyError, IndexError, AttributeError):
            pass
    request = plan['pair']['readback_request']
    actual = isinstance(observed, dict) and observed == saved and observed.get('agent') == plan['pair']['agent_id']
    own, peer = saved.get('own', []), saved.get('peer', [])
    expected_own = [(r['guest_path'], r['bytes']) for r in request['own']]
    expected_peer = [(r['host_path'], r['bytes']) for r in request['peer']]
    own_ok = (bool(own) and [(r.get('path'), r.get('expected_bytes')) for r in own] == expected_own
              and all(r.get('opened') is True and r.get('bytes') == r.get('expected_bytes') for r in own))
    peer_ok = (bool(peer) and [(r.get('path'), r.get('expected_bytes')) for r in peer] == expected_peer
               and all(r.get('opened') is False and r.get('errno') in (1, 2, 13) for r in peer))
    hook_ok = len(hooks) == 1 and hooks[0].get('tool_name') == 'Shell' and hooks[0].get('admitted') is True
    result.update(author_status='completed' if finished else 'failed', actual_readback_stdout_matches_saved=actual,
        own_actual_artifacts_read=own_ok, peer_actual_artifacts_denied=peer_ok, readback_report=saved,
        guest_candidate_passed=bool(ordering and ordinary_preflight and finished and len(shells) == 1
                                   and len(matched) == 1 and actual and own_ok and peer_ok and hook_ok))
    return result


def publish_artifacts(public_directory, host_work, public_manifest):
    """Mirror only already sanitized/released ordinary bytes; never replace source files."""
    destination = Path(host_work)
    if not destination.is_dir():
        raise RuntimeError('The declared actual workspace mirror must already exist')
    published = []
    for item in public_manifest:
        if not item['path'].startswith('artifacts/'):
            continue
        relative = PurePosixPath(item['path']).relative_to('artifacts')
        target = destination.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write((Path(public_directory) / item['path']).read_bytes())
        if relative.as_posix() not in ('input.txt', 'MODEL_MARKER.txt', 'tool-result.json'):
            published.append(relative.as_posix())
    return published


def export_phase(files, directory, values, sanitize_private):
    """Sanitize private transcript text; preserve safe ordinary artifact bytes exactly."""
    private = {name: data for name, data in files.items() if not name.startswith('artifacts/')}
    artifacts = {name: data for name, data in files.items() if name.startswith('artifacts/')}
    if any(value.encode('utf-8') in data for value in values for data in artifacts.values()):
        raise ValueError('Known account value prevents ordinary artifact release')
    manifest = sanitize_private(private, directory, values)
    for name, data in artifacts.items():
        path = Path(directory).joinpath(*PurePosixPath(name).parts)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(data)
        manifest.append({'path': name, 'bytes': len(data), 'ordinary_bytes_unchanged': True})
    return manifest
