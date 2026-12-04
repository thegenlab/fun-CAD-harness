"""Complete formal work or explicit private diagnostics, never a partial work export."""
import base64
import gzip
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

from .formal_limits import (CONTENT_BYTES, WORK_BYTES, SESSION_BYTES, SESSION_METADATA_BYTES,
    METADATA_BYTES, TAR_BYTES, GZIP_BYTES, ENCODED_BYTES, FILE_COUNT, PATH_BYTES)


class _DecodedFrame:
    """Read bounded compressed bytes without materializing the encoded frame."""
    def __init__(self, text, start, end):
        self.text, self.offset, self.end = text, start, end
        self.pending = b''
        self.characters = ''
        self.encoded_bytes = self.gzip_bytes = 0
        self.padded = False

    def read(self, size):
        if size < 0:
            raise ValueError('Formal compressed reads must be bounded')
        while len(self.pending) < size and self.offset < self.end:
            chunk = ''.join(self.text[self.offset:min(self.end, self.offset + 65536)].split())
            self.offset += min(self.end - self.offset, 65536)
            if self.padded and chunk:
                raise ValueError('Formal base64 has data after its padding')
            self.encoded_bytes += len(chunk)
            if self.encoded_bytes > ENCODED_BYTES:
                raise ValueError('Formal encoded handoff exceeds its bound')
            self.characters += chunk
            count = len(self.characters) // 4 * 4
            if count:
                encoded, self.characters = self.characters[:count], self.characters[count:]
                decoded = base64.b64decode(encoded, validate=True)
                self.padded = '=' in encoded
                if self.padded and self.characters:
                    raise ValueError('Formal base64 has data after its padding')
                self.gzip_bytes += len(decoded)
                if self.gzip_bytes > GZIP_BYTES:
                    raise ValueError('Formal gzip handoff exceeds its bound')
                self.pending += decoded
        if self.offset == self.end and self.characters:
            raise ValueError('Formal base64 frame has an incomplete final quartet')
        result, self.pending = self.pending[:size], self.pending[size:]
        return result


class _TarBytes:
    def __init__(self, stream):
        self.stream, self.total = stream, 0

    def read(self, size):
        data = self.stream.read(min(size, TAR_BYTES + 1 - self.total))
        self.total += len(data)
        if self.total > TAR_BYTES:
            raise ValueError('Formal tar handoff exceeds its bound')
        return data


def read_files(stdout, private_values=()):
    begin,end='FORMAL_PRIVATE_BASE64_BEGIN\n','\nFORMAL_PRIVATE_BASE64_END'
    if stdout.count(begin)!=1 or stdout.count(end)!=1:
        raise ValueError('One complete formal handoff archive is required')
    start=stdout.index(begin)+len(begin)
    finish=stdout.index(end,start)
    frame=_DecodedFrame(stdout,start,finish)
    files={};total=0;work_bytes=session_bytes=metadata_bytes=0
    with gzip.GzipFile(fileobj=frame) as stream:
      bounded=_TarBytes(stream)
      with tarfile.open(fileobj=bounded,mode='r|') as archive:
        for member in archive:
            path=PurePosixPath(member.name)
            if (not member.isfile() or path.is_absolute() or '..' in path.parts or str(path)!=member.name
                or '\\' in member.name or len(member.name.encode('utf-8'))>PATH_BYTES
                or not path.parts or path.parts[0] not in {'work','session','lifecycle','events.jsonl','response.json','handoff.json'}
                or member.name in files or len(files)>=FILE_COUNT):
                raise ValueError('Unexpected formal handoff entry')
            total+=member.size
            if member.size<0 or total>CONTENT_BYTES:raise ValueError('Formal file content exceeds its bound')
            if member.name.startswith('work/'):
                work_bytes+=member.size
            elif member.name.startswith('session/') and member.name!='session/session.json':
                session_bytes+=member.size
            else:
                metadata_bytes+=member.size
            if (work_bytes>WORK_BYTES or session_bytes>SESSION_BYTES or metadata_bytes>METADATA_BYTES
                    or member.name=='session/session.json' and member.size>SESSION_METADATA_BYTES):
                raise ValueError('Formal component content exceeds its bound')
            data=archive.extractfile(member).read()
            if len(data)!=member.size or any(value in data for value in private_values):
                raise ValueError('Private account value or incomplete file withheld formal handoff')
            files[member.name]=data
      # Tar ends before gzip's trailer. Drain it to validate CRC, ISIZE and all
      # remaining compressed bytes; no files are published until this succeeds.
      while bounded.read(65536):
          pass
    metadata=json.loads(files['handoff.json'])
    actual=sorted(name[5:] for name in files if name.startswith('work/'))
    if sorted(metadata.get('work_files',[]))!=actual:
        raise ValueError('Formal workspace inventory is incomplete')
    if metadata.get('work_export_complete') is not True:
        error = metadata.get('work_export_error')
        scope = error.get('scope') if isinstance(error, dict) else None
        limits = {'content_bytes': WORK_BYTES if scope == 'ordinary_work' else CONTENT_BYTES, 'file_count': FILE_COUNT,
            'max_path_bytes': PATH_BYTES - 16 if scope == 'ordinary_work' else PATH_BYTES}
        if (metadata.get('work_export_complete') is not False or actual or 'response.json' in files
                or 'session/session.json' not in files or not isinstance(error, dict)
                or error.get('code') != 'WORK_EXPORT_BOUND_EXCEEDED' or scope not in ('ordinary_work', 'combined_handoff')
                or error.get('work_export_complete') is not False or error.get('contents_included') is not False
                or error.get('limits') != limits or not isinstance(error.get('observed'), dict)
                or set(error['observed']) != set(limits)
                or any(type(value) is not int or value < 0 for value in error['observed'].values())):
            raise ValueError('Formal incomplete handoff must contain only bounded diagnostic session evidence')
        exceeded = [name for name in limits if error['observed'][name] > limits[name]]
        if not exceeded or error.get('exceeded') != exceeded:
            raise ValueError('Formal incomplete handoff has no verified export limit failure')
    return files,{**metadata,'content_bytes':total,'tar_bytes':bounded.total,'gzip_bytes':frame.gzip_bytes}


def cursor_lifecycle_files(stdout,destination):
    """Feed unchanged original lifecycle inspection from the complete archive."""
    files,_=read_files(stdout)
    mapped={'private/'+name:files['lifecycle/'+name]
        for name in ('summary.json','ordinary-preflight.json','clock.json')}
    mapped['private/client.stdout.log']=files['events.jsonl']
    mapped.update({'artifacts/'+name[5:]:data for name,data in files.items() if name.startswith('work/')})
    if 'work/hook-events.jsonl' in files:mapped['work/hook-events.jsonl']=files['work/hook-events.jsonl']
    destination=Path(destination);destination.mkdir(mode=0o700,exist_ok=False)
    for name,data in mapped.items():
        if name.startswith('artifacts/'):continue
        path=destination/name;path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with path.open('xb') as stream:stream.write(data)
        path.chmod(0o600)
    return mapped
