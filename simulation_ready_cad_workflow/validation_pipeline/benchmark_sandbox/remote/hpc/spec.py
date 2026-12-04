"""Trusted fixed-role task specification for the accepted remote guest layout."""
import json
from pathlib import Path, PurePosixPath
import re

FIELDS = {'schema_version', 'client', 'prompt_file', 'input_directory', 'reference_directory',
          'newremote_run_root', 'model', 'timeout_seconds'}
BACKENDS = {'hpc_nsjail_guest', 'cpu_srt_guest'}


def model_identifier(value, client):
    if value is None and client == 'cursor':
        return None
    if (not isinstance(value, str) or not value or value.startswith('-') or len(value) > 256
            or re.search(r'[\s\x00-\x1f\x7f]', value)):
        raise ValueError('model must be a nonempty identifier without whitespace, controls or a leading dash')
    return value


def contains(parent, path):
    try:
        Path(path).relative_to(Path(parent))
        return True
    except ValueError:
        return False


def exclude_account(paths, account_source):
    if account_source is None:
        return
    account = Path(account_source).expanduser().resolve()
    for name, value in paths.items():
        path = Path(value).expanduser().resolve()
        if path == account or name in ('input_directory', 'reference_directory') and contains(path, account):
            raise ValueError('Declared public source includes the configured normal account source: ' + name)


def load_spec(source, *, account_source=None, public_ca_source=None, max_prompt_bytes=65536):
    path = Path(source).resolve(strict=True)
    exclude_account({'source_spec': path}, account_source)
    exclude_account({'source_spec': path}, public_ca_source)
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict) or set(value) != FIELDS or type(value.get('schema_version')) is not int or value['schema_version'] != 1:
        raise ValueError('Remote task specification must contain exactly the documented version1 fields')
    if value['client'] not in ('codex', 'cursor'):
        raise ValueError('Only the accepted original Codex and Cursor clients are supported')
    value['model'] = model_identifier(value['model'], value['client'])
    seconds = value['timeout_seconds']
    if seconds is not None and (type(seconds) is not int or not 1 <= seconds <= 604260):
        raise ValueError('timeout_seconds must be null for a trusted Harness-controlled run, or an integer from1 through604260 for a finite smoke')
    for name in ('prompt_file', 'input_directory', 'reference_directory'):
        raw = value[name]
        if not isinstance(raw, str) or not raw:
            raise ValueError(name + ' must name an explicit source')
        candidate = Path(raw).expanduser()
        candidate = candidate if candidate.is_absolute() else path.parent / candidate
        if candidate.is_symlink():
            raise ValueError('Source roots must not be symbolic links')
        candidate = candidate.resolve(strict=True)
        if name != 'prompt_file' and candidate.parent == candidate:
            raise ValueError('A filesystem root cannot be a public input/reference tree')
        if not (candidate.is_file() if name == 'prompt_file' else candidate.is_dir()):
            raise ValueError('Wrong source type: ' + name)
        value[name] = str(candidate)
    exclude_account({key: value[key] for key in ('prompt_file', 'input_directory', 'reference_directory')}, account_source)
    exclude_account({key: value[key] for key in ('prompt_file', 'input_directory', 'reference_directory')}, public_ca_source)
    prompt = Path(value['prompt_file']).read_bytes()
    if not 0 < len(prompt) <= max_prompt_bytes:
        raise ValueError(f'The public prompt must contain 1 through {max_prompt_bytes} bytes')
    remote = value['newremote_run_root']
    if (not isinstance(remote, str) or not remote.startswith('/') or remote == '/'
            or str(PurePosixPath(remote)) != remote or '..' in PurePosixPath(remote).parts
            or '\\' in remote or re.search(r'[\s\x00-\x1f\x7f]', remote)):
        raise ValueError('newremote_run_root must be a normalized non-root absolute Linux path')
    value['source_spec'] = str(path)
    return value


def planned_runtime(value=None):
    value = value or {'outer_backend': 'hpc_nsjail_guest', 'runtime_descriptor': {'trusted_profile_required_at_run': True}}
    if (not isinstance(value, dict) or set(value) != {'outer_backend', 'runtime_descriptor'}
            or value['outer_backend'] not in BACKENDS or not isinstance(value['runtime_descriptor'], dict)
            or not value['runtime_descriptor']):
        raise ValueError('A supported outer_backend and nonempty trusted runtime_descriptor are required')
    return value


def budgets(seconds):
    if seconds is None:
        return {'model_seconds': None, 'startup_seconds': 120, 'handoff_seconds': 30,
                'public_boot_preflight_seconds': 240, 'cleanup_export_seconds': 60,
                'outer_wall_seconds': None, 'ssh_observation_seconds': None,
                'refresh_avoidance_margin_seconds': 600, 'captured_bytes': 1048576,
                'timer_owner': 'harness'}
    return {'model_seconds': seconds, 'startup_seconds': 120, 'handoff_seconds': 30,
            'public_boot_preflight_seconds': 240, 'cleanup_export_seconds': 60,
            'outer_wall_seconds': seconds + 540, 'ssh_observation_seconds': seconds + 660,
            'refresh_avoidance_margin_seconds': 600, 'captured_bytes': 1048576}
