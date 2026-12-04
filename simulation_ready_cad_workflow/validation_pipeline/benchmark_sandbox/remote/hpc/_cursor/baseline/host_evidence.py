"""Decode private guest evidence, then publish a separate sanitized text view."""
import base64
import gzip
import io
import json
from pathlib import Path
import re
import tarfile

ALLOWED = {
    'private/' + name for name in ('summary.json', 'ordinary-preflight.json', 'cleanup.log',
    'preflight.stdout.log', 'preflight.stderr.log', 'client.stdout.log', 'client.stderr.log', 'clock.json',
    'guardian.status.log', 'guardian.error.log', 'client-version.txt', 'final-cleanup.log')
} | {'work/' + name for name in ('MODEL_MARKER.txt', 'tool-result.json', 'hook-events.jsonl')}


def decode_private(stdout, destination):
    if stdout.count('CURSOR_PRIVATE_BASE64_BEGIN\n') != 1 or stdout.count('\nCURSOR_PRIVATE_BASE64_END') != 1:
        raise ValueError('Exactly one complete private guest export is required')
    block = stdout.split('CURSOR_PRIVATE_BASE64_BEGIN\n', 1)[1].split('\nCURSOR_PRIVATE_BASE64_END', 1)[0]
    packed = base64.b64decode(''.join(block.split()), validate=True)
    if len(packed) > 1048576:
        raise ValueError('Private gzip limit exceeded')
    with gzip.GzipFile(fileobj=io.BytesIO(packed)) as compressed:
        raw = compressed.read(2097153)
    if len(raw) > 2097152:
        raise ValueError('Private tar limit exceeded')
    files = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as archive:
        total = 0
        for member in archive:
            if member.name not in ALLOWED or not member.isfile() or member.name in files:
                raise ValueError('Unexpected private export entry')
            total += member.size
            if member.size > 1048576 or total > 1572864:
                raise ValueError('Private evidence payload limit exceeded')
            data = archive.extractfile(member).read()
            if len(data) != member.size:
                raise ValueError('Truncated private entry')
            files[member.name] = data
    destination.mkdir(mode=0o700)
    for name, data in files.items():
        path = destination / name
        path.parent.mkdir(mode=0o700, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(data)
        path.chmod(0o600)
    return files


def normal_values(value):
    if isinstance(value, str):
        return [value] if len(value) >= 16 else []
    if isinstance(value, dict):
        return [s for child in value.values() for s in normal_values(child)]
    if isinstance(value, list):
        return [s for child in value for s in normal_values(child)]
    return []


def sanitize(text, values):
    for value in sorted(values, key=len, reverse=True):
        text = text.replace(value, '[REDACTED]')
    text = re.sub(r'eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+', '[REDACTED_JWT]', text)
    text = re.sub(r'(?i)Bearer\s+[A-Za-z0-9._~+/-]+=*', 'Bearer [REDACTED]', text)
    text = re.sub(r'(https?://)[^\s/@]+(?::[^\s/@]*)?@', r'\1[REDACTED]@', text)
    return re.sub(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}', '[REDACTED_EMAIL]', text)


def rows(data):
    result = []
    for line in data.decode('utf-8', 'replace').splitlines():
        try:
            item = json.loads(line)
            if isinstance(item, dict):
                result.append(item)
        except ValueError:
            pass
    return result


def values_for_key(value, key):
    result = []
    if isinstance(value, dict):
        if key in value:
            result.append(value[key])
        for child in value.values():
            result += values_for_key(child, key)
    elif isinstance(value, list):
        for child in value:
            result += values_for_key(child, key)
    return result


def inspect_turn(files, exact_command):
    summary = json.loads(files.get('private/summary.json', b'{}'))
    preflight = json.loads(files.get('private/ordinary-preflight.json', b'{}'))
    tool = json.loads(files.get('work/tool-result.json', b'{}'))
    events = rows(files.get('private/client.stdout.log', b''))
    hooks = rows(files.get('work/hook-events.jsonl', b''))
    starts = [e for e in events if e.get('type') == 'tool_call' and e.get('subtype') == 'started']
    ends = [e for e in events if e.get('type') == 'tool_call' and e.get('subtype') == 'completed']
    completed = ends[0].get('tool_call', {}) if len(ends) == 1 else {}
    shell = completed.get('shellToolCall', {})
    arguments = shell.get('args', {})
    requested = arguments.get('requestedSandboxPolicy', {})
    requested_policy_ok = requested.get('type') == 'TYPE_WORKSPACE_READWRITE' and requested.get('networkAccess') is False
    success = shell.get('result', {}).get('success')
    completed_success = isinstance(success, dict) and type(success.get('exitCode')) is int and success['exitCode'] == 0 and success.get('command') == exact_command
    stdout_report = None
    if completed_success and isinstance(success.get('stdout'), str):
        try:
            stdout_report = json.loads(success['stdout'].strip().splitlines()[-1])
        except (ValueError, IndexError):
            pass
    actual_report_matches_file = isinstance(stdout_report, dict) and stdout_report == tool
    commands = [arguments['command']] if 'command' in arguments else []
    started_shell = starts[0].get('tool_call', {}).get('shellToolCall', {}) if len(starts) == 1 else {}
    exact_events = (len(starts) == len(ends) == 1 and starts[0].get('call_id')
                    and starts[0].get('call_id') == ends[0].get('call_id')
                    and started_shell.get('args', {}).get('command') == exact_command
                    and arguments.get('command') == exact_command)
    successful_result = any(e.get('type') == 'result' and e.get('subtype') == 'success' and e.get('is_error') is False for e in events)
    hook_count = sum(e.get('tool_name') == 'Shell' and e.get('exact_command_match') is True for e in hooks)
    marker = files.get('work/MODEL_MARKER.txt') == b'CURSOR_TOOL_TURN_OK\n'
    tool_checks = tool.get('checks', {})
    expected_identity = preflight.get('native_shell_identity')
    identity_matches = (isinstance(expected_identity, dict) and preflight.get('native_identity_consistent_across_main_headless') is True
                        and all(type(expected_identity.get(k)) is int and expected_identity[k] >= 0 for k in ('uid', 'gid'))
                        and type(tool.get('self_uid')) is int and type(tool.get('self_gid')) is int
                        and {'uid': tool['self_uid'], 'gid': tool['self_gid']} == expected_identity)
    actual_tool_ok = (tool.get('passed') is True and identity_matches and actual_report_matches_file
                      and all(tool_checks.get(k) is True for k in ('own_read', 'reference_read', 'peer_read_denied', 'own_marker_written',
                          'client_config_write_denied', 'client_state_write_denied', 'client_state_create_denied', 'client_state_replace_denied',
                          'enterprise_write_denied', 'project_policy_write_denied', 'project_control_write_denied', 'git_control_write_denied'))
                      and tool.get('peer_result') in ('ENOENT', 'EACCES', 'EPERM'))
    summary_ok = (summary.get('status') == 'client_finished_pending_evidence_review'
                  and not summary.get('error_type') and not summary.get('client_stop_unconfirmed')
                  and summary.get('client_returncode') == 0 and summary.get('owned_child_session_confirmed') is True
                  and summary.get('owned_client_reaped') is True and summary.get('prompt_eof_released') is True
                  and summary.get('auth_removed_before_eof') is True and summary.get('stdin_prefix_consumed') is True
                  and summary.get('sole_file_open_and_close_observed') is True and summary.get('auth_absent_after_stop') is True
                  and summary.get('guest_agent_cleanup_confirmed') is True and summary.get('auth_removed_monotonic', float('inf')) < summary.get('prompt_eof_monotonic', 0))
    return {'guest_summary': summary, 'ordinary_preflight': preflight, 'tool_report': tool,
            'event_types': [{'type': e.get('type'), 'subtype': e.get('subtype')} for e in events],
            'actual_exact_tool_event_pair': bool(exact_events), 'requested_workspace_network_deny_metadata': requested_policy_ok,
            'effective_native_workspace_network_deny_preflight': preflight.get('effective_native_workspace_network_deny_preflight') is True,
            'compiled_policy_in_actual_stream_claimed': False, 'actual_completed_shell_success_exit_zero': completed_success,
            'actual_probe_stdout_matches_saved_report': actual_report_matches_file,
            'successful_result_event': successful_result, 'exact_shell_hook_count': hook_count, 'expected_marker_written': marker,
            'native_identity_matches_preflight': identity_matches,
            'actual_completed_shell_commands': commands,
            'guest_candidate_passed': bool(summary_ok and preflight.get('passed') is True and preflight.get('hook_loaded') is True
                and preflight.get('effective_policy') == 'workspace_readwrite'
                and preflight.get('effective_native_workspace_network_deny_preflight') is True
                and marker and actual_tool_ok and exact_events and requested_policy_ok and completed_success
                and successful_result and hook_count == 1 and len(hooks) == 1)}


def export_sanitized(files, directory, values):
    directory.mkdir(mode=0o700)
    manifest = []
    for name, data in files.items():
        clean = sanitize(data.decode('utf-8', 'replace'), values)
        if any(value in clean for value in values):
            raise ValueError('Known account value remains after sanitization')
        path = directory / name
        path.parent.mkdir(mode=0o700, exist_ok=True)
        path.write_text(clean, encoding='utf-8')
        manifest.append({'path': name, 'bytes': path.stat().st_size})
    return manifest
