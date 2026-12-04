"""Ordinary declared-folder checks and bounded exports for trusted staged workers."""
import base64
import os
from pathlib import Path
import stat
import uuid


def cursor_command(config):
    arguments = ['/opt/cursor/node', '/opt/cursor/index.js', '--print', '--output-format', 'stream-json',
                 '--sandbox', 'enabled', '--trust', '--disable-project-configs', '--disable-auto-update',
                 '--workspace', config['work']]
    if config.get('model') is not None:
        arguments += ['--model', config['model']]
    return arguments


def outer_mounts(config, readonly=(), writable=()):
    mounts = [dict(mount) for mount in config['task_policy']['mounts']]
    seen = {mount['target'] for mount in mounts}
    for paths, access in ((readonly, 'read'), (writable, 'write')):
        for path in paths:
            if path not in seen:
                mounts.append({'source': path, 'target': path, 'access': access})
                seen.add(path)
    return mounts


def check_declared_folders(config):
    checks = {}
    for index, mount in enumerate(config['task_policy']['mounts']):
        path = Path(mount['target'])
        key = 'mount_' + str(index)
        try:
            with os.scandir(path) as entries:
                next(entries, None)
            checks[key + '_readable'] = True
        except OSError:
            checks[key + '_readable'] = False
        if mount['access'] == 'read':
            checks[key + '_readonly'] = bool(os.statvfs(path).f_flag & os.ST_RDONLY)
        else:
            probe = path / ('.ordinary-write-check-' + uuid.uuid4().hex)
            try:
                with probe.open('x') as stream:
                    stream.write('OWN_WRITE_OK\n')
                checks[key + '_writable'] = probe.read_text() == 'OWN_WRITE_OK\n'
            except OSError:
                checks[key + '_writable'] = False
            finally:
                probe.unlink(missing_ok=True)
    return checks


def collect_outputs(config):
    files, skipped, total = {}, [], 0
    formal = bool(config.get('formal_turn'))
    file_bytes = 64 * 1024 * 1024
    if formal:
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_state import (
            exclude_work_path, work_export_issues)
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_limits import WORK_BYTES
        file_bytes = WORK_BYTES
    total_bytes = file_bytes if formal else 256 * 1024 * 1024
    for export in config['export_roots']:
        root = Path(export['path'])
        if formal:
            skipped.extend(work_export_issues(root))
        for folder, dirs, names in os.walk(root, followlinks=False):
            dirs[:] = [n for n in dirs if (formal or not n.startswith('.'))
                       and (not formal or not exclude_work_path((Path(folder) / n).relative_to(root)))
                       and not (Path(folder) / n).is_symlink()]
            for name in names:
                source = Path(folder) / name
                if ((not formal and name.startswith('.'))
                        or formal and exclude_work_path(source.relative_to(root))
                        or name in ('auth.json', 'credentials.json', 'CURSOR_BINDING_VALIDATION.txt', 'CODEX_PREFLIGHT_WRITE.txt')):
                    continue
                relative = 'outputs/' + export['name'] + '/' + source.relative_to(root).as_posix()
                metadata = source.lstat()
                if not stat.S_ISREG(metadata.st_mode):
                    skipped.append({'path': relative, 'reason': 'not_regular'})
                    continue
                if metadata.st_size > file_bytes or total + metadata.st_size > total_bytes:
                    skipped.append({'path': relative, 'reason': 'size_bound'})
                    continue
                data = source.read_bytes()
                if len(data) != metadata.st_size:
                    raise RuntimeError('Ordinary output changed after cleanup')
                total += len(data)
                files[relative] = base64.b64encode(data).decode('ascii')
    return files, skipped, total
