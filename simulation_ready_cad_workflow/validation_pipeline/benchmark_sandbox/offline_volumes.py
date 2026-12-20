"""Volume handoff for scanned native CPU Codex work only."""
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import tempfile

from .formal_archive import _TarBytes
from .formal_limits import FILE_COUNT, WORK_BYTES, GZIP_BYTES, PATH_BYTES, METADATA_BYTES

CPU_WORK_BYTES = 32 * 1024**3


def _evidence(path):
    parts = PurePosixPath(path).parts
    return (parts[:3] == ('.cadharness-draft', '.runtime_runs', 'author_tools')
            and ('physical.trace.numerical' in parts or path.endswith('.obj')))


BLOCK = 256 * 1024


def _check_name(name):
    path = PurePosixPath(name)
    if (not path.parts or path.is_absolute() or '..' in path.parts or str(path) != name
            or chr(92) in name or len(('work/' + name).encode()) > PATH_BYTES):
        raise ValueError('Unexpected formal handoff entry')


def _volumes(files):
    for evidence in (False, True):
        rows, used = [], 0
        for name, source, size in files:
            if _evidence(name) != evidence:
                continue
            for offset in range(0, max(1, size), WORK_BYTES):
                count = min(WORK_BYTES, size - offset)
                if rows and (used + count > WORK_BYTES or len(rows) >= FILE_COUNT - 1):
                    yield rows
                    rows, used = [], 0
                rows.append((name, source, offset, count))
                used += count
        if rows:
            yield rows


def _scan(source, secrets):
    # Scan the entire file before writing any part, including matches across volumes.
    if not secrets:
        return
    keep = max(0, max(map(len, secrets)) - 1)
    tail = b''
    with _open(source) as f:
        while block := f.read(BLOCK):
            data = tail + block
            if any(value in data for value in secrets):
                raise RuntimeError('Known account value withheld ordinary export')
            tail = data[-keep:] if keep else b''


def _open(source):
    return io.BytesIO(source) if isinstance(source, bytes) else source.open('rb')


class _Reader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size):
        data = self.stream.read(size)
        self.digest.update(data)
        return data


def export(root, files, secrets=()):
    entries = []
    seen = set()
    total = 0
    for name, source in files:
        _check_name(name)
        if name in seen:
            raise ValueError('Duplicate work file')
        seen.add(name)
        size = len(source) if isinstance(source, bytes) else source.stat().st_size
        total += size
        if total > CPU_WORK_BYTES:
            raise RuntimeError('CPU work exceeds the declared export bound')
        _scan(source, secrets)
        entries.append((name, source, size))
    root.mkdir(mode=0o700)
    index = []
    for i, rows in enumerate(_volumes(entries)):
        meta = json.dumps(dict(work_export_complete=True, work_files=[r[0] for r in rows]),
                          ensure_ascii=False).encode()
        if len(meta) > METADATA_BYTES:
            raise ValueError('Excessive handoff metadata')
        records = []
        with tarfile.open(root / f'{i}.tgz', 'w:gz', compresslevel=1, copybufsize=BLOCK) as tar:
            for name, source, offset, size in rows:
                member = tarfile.TarInfo('work/' + name)
                member.size = size
                with _open(source) as stream:
                    stream.seek(offset)
                    reader = _Reader(stream)
                    tar.addfile(member, reader)
                records.append(dict(path=name, offset=offset, size=size, sha256=reader.digest.hexdigest()))
            member = tarfile.TarInfo('handoff.json')
            member.size = len(meta)
            tar.addfile(member, io.BytesIO(meta))
        index.append(records)
    (root / 'index.json').write_text(json.dumps(index), encoding='utf-8')
    return index


def _restore_volume(path, work, rows):
    if (path.stat().st_size > GZIP_BYTES or len(rows) >= FILE_COUNT
            or sum(row['size'] for row in rows) > WORK_BYTES):
        raise ValueError('Formal volume exceeds its bound')
    names = [row['path'] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate work entry')
    with gzip.open(path, 'rb') as stream:
        bounded = _TarBytes(stream)
        with tarfile.open(fileobj=bounded, mode='r|', bufsize=BLOCK) as archive:
            members = iter(archive)
            for row in rows:
                name = row['path']
                _check_name(name)
                member = next(members, None)
                if (not member or not member.isfile() or member.name != 'work/' + name
                        or member.size != row['size'] or member.size < 0):
                    raise ValueError('Volume content mismatch')
                target = work / name
                target.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with target.open('ab' if row['offset'] else 'xb') as out:
                    if out.tell() != row['offset']:
                        raise ValueError('Non-contiguous volume')
                    with archive.extractfile(member) as src:
                        while block := src.read(BLOCK):
                            digest.update(block)
                            out.write(block)
                    if out.tell() != row['offset'] + member.size or digest.hexdigest() != row['sha256']:
                        raise ValueError('Volume content mismatch')
            meta = next(members, None)
            if (not meta or meta.name != 'handoff.json' or not meta.isfile()
                    or not 0 <= meta.size <= METADATA_BYTES
                    or json.load(archive.extractfile(meta)) != dict(work_export_complete=True, work_files=names)
                    or next(members, None) is not None):
                raise ValueError('Incomplete volume')
        while bounded.read(BLOCK):
            pass


def restore(root, dst, index):
    if sum(row['size'] for rows in index for row in rows) > CPU_WORK_BYTES:
        raise ValueError('CPU work exceeds the declared export bound')
    if json.loads((root / 'index.json').read_text(encoding='utf-8')) != index:
        raise ValueError('Volume index mismatch')
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        work = Path(tmp) / 'work'
        work.mkdir()
        for i, rows in enumerate(index):
            _restore_volume(root / f'{i}.tgz', work, rows)
        work.rename(dst)
