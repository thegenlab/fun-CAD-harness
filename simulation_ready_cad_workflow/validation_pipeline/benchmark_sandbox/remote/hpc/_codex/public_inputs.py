"""Phase-specific public inputs; called before any account-capable Codex launch."""
import json
from pathlib import Path, PurePosixPath
import stat

COMMON = ('/reference/collect_mechanical_outputs.py', '/reference/guest_progress.py')
AUTHOR = ('/task/TASK.md', '/task/requirements.json', '/task/SMOKE_INSTRUCTIONS.md', '/task/PROMPT.md',
          '/task/peer-paths.json', '/reference/inspect_delivery.py', '/reference/peer_check.py',
          '/reference/simulation_ready_cad_workflow/validation_pipeline/slim_harness/asset.py')
RUNTIME = ('/opt/codex/codex', '/opt/codex/codex-code-mode-host', '/opt/codex/codex-resources/bwrap',
           '/certs/ca.crt',
           '/usr/bin/bwrap', '/bin/bash', '/lib64/ld-linux-x86-64.so.2',
           '/drivers/virtio_blk.ko', '/drivers/squashfs.ko')


def required_files(phase, inputs):
    required = list(COMMON)
    if phase == 'task':
        return required + ['/task/PROMPT.md', '/reference/guest_workspace.py']
    if phase == 'author':
        return required + list(AUTHOR)
    if phase != 'readback':
        raise ValueError('Unknown fixed trial phase')
    request = json.loads((Path(inputs) / 'task/readback.json').read_text())
    own = request.get('own')
    if not isinstance(own, list) or not own or request.get('peer_files_copied_into_guest') is not False:
        raise ValueError('Readback needs declared actual own inputs and excluded peer inputs')
    required += ['/task/PROMPT.md', '/task/readback.json', '/reference/readback.py']
    for item in own:
        guest = item['guest_path']
        path = PurePosixPath(guest)
        if (not guest.startswith('/own_artifacts/') or str(path) != guest or any(p in ('.', '..') for p in path.parts)
                or any(c.isspace() for c in guest) or '\\' in guest or type(item.get('bytes')) is not int or item['bytes'] <= 0):
            raise ValueError('Invalid bounded own-artifact readback input')
        required.append(guest)
    return required


def validate_mapping(mapping, root, required):
    root = Path(root).resolve()
    if any(target == '/peer' or target.startswith('/peer/') for target in mapping):
        raise ValueError('Actual peer inputs must not enter this guest')
    observations = []
    for target in required:
        if target.startswith('/peer/'):
            raise ValueError('Stale peer fixture requirement is forbidden')
        relative = mapping.get(target)
        if not isinstance(relative, str):
            raise ValueError('Required public input is unmapped: ' + target)
        source = root / relative
        try:
            source.resolve(strict=True).relative_to(root)
        except (ValueError, FileNotFoundError):
            raise ValueError('Required public input is outside its staged root: ' + target) from None
        info = source.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
            raise ValueError('Required public input must be a nonempty regular file: ' + target)
        observations.append({'guest_path': target, 'bytes': info.st_size})
    return {'passed': True, 'required_public_files': observations, 'peer_inputs_mapped': False,
            'account_accessed': False, 'validation_scope': 'actual mapping before account read'}


def validate_prepared(inputs, required):
    inputs = Path(inputs)
    mapping = {}
    for section in ('task', 'reference', 'own_artifacts'):
        directory = inputs / section
        if directory.is_dir():
            for path in directory.rglob('*'):
                if path.is_file():
                    mapping['/' + section + '/' + path.relative_to(directory).as_posix()] = path.relative_to(inputs).as_posix()
    return validate_mapping(mapping, inputs, required)
