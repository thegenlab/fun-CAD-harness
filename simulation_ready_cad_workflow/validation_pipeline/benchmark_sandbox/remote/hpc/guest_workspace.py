"""Remove only known preflight products before a generic model receives input."""
import json
import os
from pathlib import Path
import sys

FILES = {
    'codex': {'created.txt': b'GUEST_TOOL_OWN_WRITE_V1\n', 'child-created.txt': b'GUEST_TOOL_CHILD_WRITE_V1\n',
              'input/own.txt': b'GUEST_TOOL_OWN_V1\n'},
    'cursor': {'input.txt': b'SYNTHETIC_OWN'},
}
CONTROLS = {'codex': set(), 'cursor': {'.cursor', '.git'}}


def clear_preflight_workspace(workspace, client):
    workspace = Path(workspace)
    expected = FILES[client]
    controls = CONTROLS[client]
    allowed_top = {Path(name).parts[0] for name in expected} | controls
    if any(path.name not in allowed_top for path in workspace.iterdir()):
        raise RuntimeError('Unexpected workspace entry before the model; preserve it and stop')
    for name, value in expected.items():
        path = workspace / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != value:
            raise RuntimeError('Preflight fixture changed; preserve workspace and stop')
    if client == 'codex' and {path.name for path in (workspace / 'input').iterdir()} != {'own.txt'}:
        raise RuntimeError('Unexpected input fixture contents; preserve workspace and stop')
    for name in expected:
        (workspace / name).unlink()
    if client == 'codex':
        (workspace / 'input').rmdir()
    remaining = {path.name for path in workspace.iterdir()}
    if remaining != controls or any(not (workspace / name).is_dir() for name in controls):
        raise RuntimeError('Generic ordinary workspace is not empty after fixture cleanup')
    return {'passed': True, 'client': client, 'removed_preflight_files': sorted(expected),
            'ordinary_workspace_empty': True, 'retained_native_control_directories': sorted(controls),
            'task_or_reference_modified': False}


def main():
    if (sys.platform != 'linux' or os.geteuid() != 0 or os.environ.get('GUEST_MECHANICAL_VM') != '1'
            or len(sys.argv) != 2 or sys.argv[1] not in FILES):
        raise RuntimeError('Only trusted disposable guest startup can clear preflight fixtures')
    client = sys.argv[1]
    workspace = '/work' if client == 'codex' else '/home/agent/work'
    result = clear_preflight_workspace(workspace, client)
    print('GUEST_WORKSPACE_READY=' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
