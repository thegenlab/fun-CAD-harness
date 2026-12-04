"""Bounded fixed-name evidence export to the trusted root-private host controller."""
import base64
import gzip
import io
import json
import os
from pathlib import Path
import stat
import tarfile

PRIVATE = Path('/run/cursor-private')
WORK = Path('/home/agent/work')
ROOT_NAMES = ('summary.json', 'ordinary-preflight.json', 'cleanup.log', 'preflight.stdout.log',
              'preflight.stderr.log', 'client.stdout.log', 'client.stderr.log', 'clock.json',
              'guardian.status.log', 'guardian.error.log', 'client-version.txt', 'final-cleanup.log')
WORK_NAMES = ('MODEL_MARKER.txt', 'tool-result.json', 'hook-events.jsonl')


def main():
    if os.geteuid() != 0 or os.environ.get('GUEST_CURSOR_HANDOFF') != '1':
        raise RuntimeError('Exclusive trusted guest required')
    summary_path = PRIVATE / 'summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    if summary.get('guest_agent_cleanup_confirmed') is not True or summary.get('auth_absent_after_stop') is not True:
        print('CURSOR_PRIVATE_EXPORT=' + json.dumps({'exported': False, 'reason': 'guest_cleanup_or_auth_removal_unconfirmed'}))
        return 32
    buffer = io.BytesIO()
    total = 0
    manifest = []
    with tarfile.open(fileobj=buffer, mode='w', format=tarfile.USTAR_FORMAT) as archive:
        for root, prefix, names in ((PRIVATE, 'private', ROOT_NAMES), (WORK, 'work', WORK_NAMES)):
            for name in names:
                path = root / name
                if not path.exists():
                    continue
                if not stat.S_ISREG(path.lstat().st_mode):
                    raise RuntimeError('Declared evidence must be an actual regular file')
                size = path.stat().st_size
                total += size
                if size > 1048576 or total > 1572864:
                    raise RuntimeError('Private evidence exceeds bounded capture')
                data = path.read_bytes()
                if len(data) != size:
                    raise RuntimeError('Evidence changed after cleanup')
                entry = tarfile.TarInfo(prefix + '/' + name)
                entry.mode = 0o600
                entry.size = len(data)
                entry.mtime = 0
                archive.addfile(entry, io.BytesIO(data))
                manifest.append({'path': entry.name, 'bytes': size})
    compressed = gzip.compress(buffer.getvalue(), mtime=0)
    if len(compressed) > 1048576:
        raise RuntimeError('Compressed private evidence exceeds 1 MiB')
    print('CURSOR_PRIVATE_EXPORT=' + json.dumps({'exported': True, 'files': manifest, 'raw_bytes': total, 'gzip_bytes': len(compressed)}))
    print('CURSOR_PRIVATE_BASE64_BEGIN')
    print(base64.b64encode(compressed).decode('ascii'))
    print('CURSOR_PRIVATE_BASE64_END', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
