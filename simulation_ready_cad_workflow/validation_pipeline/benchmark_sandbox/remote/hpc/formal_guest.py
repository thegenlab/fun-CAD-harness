"""Trusted guest-only workspace/session handoff and fixed stop request handling."""
import argparse
import base64
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import selectors
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import tty

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formal_limits import (CONTENT_BYTES, WORK_BYTES, SESSION_BYTES, SESSION_METADATA_BYTES,
    METADATA_BYTES, TAR_BYTES, GZIP_BYTES, EVENT_BYTES, FILE_COUNT, PATH_BYTES, BASE64_CHUNK_BYTES)
from formal_state import exclude_work_path
MAX_RAW = WORK_BYTES
MAX_COMPRESSED = GZIP_BYTES
CONFIG = Path('/reference/formal-turn.json')
CONTROL = Path('/run/formal-control')


def rebind_review(reference=Path('/reference'), private=Path('/formal-private')):
    """Bind only prepared review cache records to their final copied source bytes."""
    from formal_relocation import rebind_source_stats
    review = Path(reference) / 'review'
    prepared = review / 'prepared'
    if not prepared.is_dir():
        return {'passed': True, 'documents': [], 'records': []}
    private = Path(private)
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    private.chmod(0o700)
    evidence = private / 'review-source-identity'
    evidence.mkdir(mode=0o700, exist_ok=False)
    manifest = {'passed': False, 'scope': 'review/prepared/**/*.json', 'documents': [], 'records': [],
        'original_documents': {'source': 'trusted_host_reference_snapshot',
            'path_base': 'sources/reference', 'lookup': 'review/<document>; original_sha256'}}
    pending = []
    try:
        for path in regular_files(prepared):
            if path.suffix != '.json':
                continue
            relative = path.relative_to(review)
            original = path.read_bytes()
            mapped = rebind_source_stats(json.loads(original),
                allowed_roots=[review / name for name in ('design', 'prepared', 'template')],
                records=manifest['records'], location=relative.as_posix())
            updated = (json.dumps(mapped, indent=2) + '\n').encode() if mapped != json.loads(original) else original
            pending.append((path, updated))
            manifest['documents'].append({'document': relative.as_posix(),
                'original_sha256': hashlib.sha256(original).hexdigest(), 'changed': updated != original})
        # No prepared file changes unless every unchanged source SHA validated.
        for path, data in pending:
            if path.read_bytes() != data:
                path.write_bytes(data)
        manifest['passed'] = True
    except Exception as error:
        manifest['error_type'] = type(error).__name__
        raise
    finally:
        report = evidence / 'manifest.json'
        report.write_text(json.dumps(manifest, indent=2) + '\n')
        report.chmod(0o600)
    return manifest


def settings():
    value = json.loads(CONFIG.read_text())
    if value.get('client') not in ('codex', 'cursor') or value.get('schema_version') != 1:
        raise ValueError('Expected one trusted formal guest configuration')
    return value


def require_guest():
    if sys.platform != 'linux' or os.geteuid() != 0 or os.environ.get('GUEST_MECHANICAL_VM') != '1':
        raise RuntimeError('Only the trusted disposable guest controller may perform this operation')


def regular_files(root, skip_roots=()):
    root = Path(root)
    count = total = 0
    for path in sorted(root.rglob('*')):
        if path.relative_to(root).parts[0] in skip_roots:
            continue
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('Formal handoff contains a non-regular file')
        count += 1
        total += info.st_size
        if count > FILE_COUNT or total > MAX_RAW or len(path.relative_to(root).as_posix().encode('utf-8'))>PATH_BYTES-16:
            raise ValueError('Formal handoff exceeds its declared size bound')
        yield path


def work_inventory(root, skip_roots=()):
    """Measure ordinary work before reading bytes so a failed export is explicit."""
    root = Path(root)
    files = []
    total = maximum_path = 0
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if relative.parts[0] in skip_roots or exclude_work_path(relative):
            continue
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('Formal handoff contains a non-regular file')
        files.append(path)
        total += info.st_size
        maximum_path = max(maximum_path, len(relative.as_posix().encode('utf-8')))
    observed = {'content_bytes': total, 'file_count': len(files), 'max_path_bytes': maximum_path}
    limits = {'content_bytes': MAX_RAW, 'file_count': FILE_COUNT, 'max_path_bytes': PATH_BYTES - 16}
    exceeded = [name for name in limits if observed[name] > limits[name]]
    return files, ({'code': 'WORK_EXPORT_BOUND_EXCEEDED', 'scope': 'ordinary_work',
        'observed': observed, 'limits': limits, 'exceeded': exceeded,
        'work_export_complete': False, 'contents_included': False} if exceeded else None)


def prepare_runtime():
    """Mount only the declared public runtime; no workspace, session or account."""
    require_guest()
    config=settings()
    if not config.get('chrono'):return
    chrono=config['chrono'];device=chrono['guest_device'];target=Path(chrono['guest_root'])
    if Path('/sys/class/block',device,'ro').read_text().strip()!='1':
        raise RuntimeError('Chrono block image must be read-only')
    record={'guest_device':device,'guest_root':str(target),'sha256':chrono['sha256']}
    marker=Path('/run/formal-runtime-ready.json')
    if marker.exists():
        if json.loads(marker.read_text())!=record or not os.statvfs(target).f_flag & os.ST_RDONLY:
            raise RuntimeError('Previously mounted formal runtime differs')
        return
    major,minor=map(int,Path('/sys/class/block',device,'dev').read_text().strip().split(':'))
    node=Path('/dev',device)
    if not node.exists():os.mknod(node,stat.S_IFBLK|0o600,os.makedev(major,minor))
    target.mkdir(parents=True,exist_ok=True)
    subprocess.run(['/bin/busybox','mount','-t','squashfs','-o','ro,nodev,nosuid',str(node),str(target)],check=True,timeout=10)
    wrapper=Path('/usr/bin/chrono-python')
    wrapper.write_text('#!/bin/sh\nexport LD_LIBRARY_PATH='+str(target)+'/lib\nexport PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/reference/sdk:/reference OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\nexec '+str(target)+'/bin/python "$@"\n')
    wrapper.chmod(0o755)
    marker.write_text(json.dumps(record));marker.chmod(0o600)


def prepare():
    require_guest()
    config = settings()
    work = Path(config['work'])
    seed = Path('/formal-private/work-seed')
    manifest=json.loads(Path('/formal-private/work-seed-manifest.json').read_text())
    files=list(regular_files(seed))
    if manifest.get('schema_version')!=1 or sorted(path.relative_to(seed).as_posix() for path in files)!=manifest.get('files'):
        raise RuntimeError('Formal workspace seed did not survive the trusted root transition')
    for path in files:
        relative = path.relative_to(seed)
        if exclude_work_path(relative):
            raise ValueError('Workspace seed cannot replace immutable native controls')
        target = work / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError('Formal seed cannot replace an existing guest workspace file')
        shutil.copyfile(path, target)
        target.chmod(0o644)
    from formal_relocation import relocate_draft_inputs
    draft_report = Path('/formal-private/draft-source-relocation.json')
    relocation = relocate_draft_inputs(work, originals=Path('/formal-private/draft-source-originals'),
        report_path=draft_report, rebind=True)
    relocation['original_documents'] = {
        'source': 'trusted formal work seed retained by the host',
        'path_base': 'request.work_source',
        'lookup': 'document relative path and original_sha256',
    }
    draft_report.write_text(json.dumps(relocation, indent=2) + '\n')
    for path in [work, *work.rglob('*')]:
        if exclude_work_path(path.relative_to(work)):
            continue
        os.chown(path, 1000, 1000)
    cwd = Path(config['cwd'])
    cwd.mkdir(mode=0o755, parents=True, exist_ok=True)
    os.chown(cwd, 1000, 1000)
    prepare_runtime()
    if config['client']=='cursor' and config['readonly'] and not config.get('formal_cursor_policy'):
        controls=cwd/'.cursor'
        shutil.copytree(work/'.cursor',controls)
        policy_path=controls/'sandbox.json'
        policy=json.loads(policy_path.read_text())
        for name in ('additionalReadPaths','additionalReadonlyPaths'):
            policy[name]=list(dict.fromkeys([*policy.get(name,[]),str(work)]))
        policy_path.write_text(json.dumps(policy))
        subprocess.run(['/bin/busybox','mount','--bind',str(controls),str(controls)],check=True,timeout=5)
        subprocess.run(['/bin/busybox','mount','-o','remount,bind,ro',str(controls)],check=True,timeout=5)
    if config['client']=='cursor' and config.get('formal_cursor_policy'):
        if config['formal_cursor_policy']['work']!=str(cwd):
            raise RuntimeError('The checked formal native workspace differs from the client workspace')
        for target in (cwd/'.cursor',cwd/'.git',cwd/'.cursorignore',cwd/'.bashrc'):
            if not target.exists() or not os.statvfs(target).f_flag & os.ST_RDONLY:
                raise RuntimeError('Formal native workspace controls must be sealed before model launch')
    from formal_state import restore_session
    restore_session(config['client'], config['formal'], config['home'], config['cwd'], config.get('cursor_config'))
    state_root = Path(config['home']) / '.codex/sessions' if config['client'] == 'codex' else Path(config['cursor_config']) / 'chats'
    if state_root.exists():
        for path in [state_root, *state_root.rglob('*')]:
            os.chown(path, 1000, 1000)
    if config['readonly']:
        subprocess.run(['/bin/busybox', 'mount', '--bind', str(work), str(work)], check=True, timeout=5)
        subprocess.run(['/bin/busybox', 'mount', '-o', 'remount,bind,ro', str(work)], check=True, timeout=5)
    CONTROL.mkdir(mode=0o700, exist_ok=False)
    (CONTROL/'prepared.json').write_text(json.dumps({'prepared':True,'client':config['client'],'readonly':config['readonly']}))


def stop_listener():
    """Accept one literal STOP; the endpoint cannot execute host or guest commands."""
    require_guest()
    config = settings()
    device = Path('/dev/ttyS1')
    if not device.exists():
        os.mknod(device, stat.S_IFCHR | 0o600, os.makedev(4, 65))
    if not stat.S_ISCHR(device.stat().st_mode):
        raise RuntimeError('Expected the private second serial device')
    device.chmod(0o600)
    descriptor = os.open(device, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    tty.setraw(descriptor)
    selector = selectors.DefaultSelector()
    selector.register(descriptor, selectors.EVENT_READ)
    pending = b''
    try:
        (CONTROL/'listener-ready').write_text('READY\n')
        print('FORMAL_STOP_CHANNEL_READY=true', flush=True)
        while not (CONTROL/'finished').exists():
            for _, _ in selector.select(.1):
                data = os.read(descriptor, 64)
                if not data:
                    continue
                pending += data
                if len(pending) > 64:
                    raise RuntimeError('Invalid fixed stop message')
                if b'\n' not in pending:
                    continue
                if pending != b'STOP\n':
                    raise RuntimeError('The private endpoint accepts only STOP')
                (CONTROL/'stop-requested').write_text('STOP\n')
                command = '/reference/collect_mechanical_outputs.py' if config['client']=='codex' else '/reference/collector.py'
                result = subprocess.run(['/usr/bin/cad-python','-I',command,'--cleanup-agent'],
                    stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=20)
                (CONTROL/'stop-cleanup.json').write_text(json.dumps({'returncode':result.returncode,'operation':'owned_guest_agent_cleanup'}))
                return 0 if result.returncode == 0 else 1
    finally:
        selector.close()
        os.close(descriptor)
    return 0


def codex_exec(arguments):
    config = settings()
    from formal_state import codex_arguments
    command = codex_arguments(arguments, config['formal'])
    if config['formal'].get('author_visual_policy', 'full') != 'full':
        from native_visual_hook import configure
        command = configure(command, config['formal'], python_executable='/usr/bin/cad-python',
                            private_home=config['home'], environment=os.environ.copy())
    os.chdir(config['cwd'])
    os.execv(command[0], command)


def emit_events(client, log, stop):
    """Relay authentic lines into host-private capture, never invent a model event."""
    require_guest()
    offset = 0
    pending = b''
    total = 0
    while True:
        if log.is_file():
            with log.open('rb') as stream:
                stream.seek(offset)
                data = stream.read(65536)
                offset += len(data)
            pending += data
            total += len(data)
            if total > EVENT_BYTES or len(pending) > 1024 * 1024:
                raise ValueError('Original event stream exceeds its capture bound')
            while b'\n' in pending:
                line,pending = pending.split(b'\n',1)
                if not line.strip():
                    continue
                event = json.loads(line)
                sys.stdout.write('FORMAL_NATIVE_EVENT='+json.dumps({'client':client,'event':event})+'\n')
                sys.stdout.flush()
        if stop.exists():
            return
        time.sleep(.05)


def capture():
    require_guest()
    config = settings()
    if config['client']=='cursor':
        summary=json.loads(Path('/run/cursor-private/summary.json').read_text())
        clean=summary.get('guest_agent_cleanup_confirmed') is True and summary.get('auth_absent_after_stop') is True
    else:
        clean=not Path('/home/agent/.codex/auth.json').exists() and not Path('/runtime-login/auth.json').exists()
        records=[json.loads(line.split('=',1)[1]) for line in Path('/agent-cleanup.log').read_text().splitlines()
                 if line.startswith('GUEST_AGENT_CLEANUP_RESULT=')]
        clean=clean and len(records)==1 and records[0].get('confirmed') is True
    if not clean:
        raise RuntimeError('Formal export requires actual agent cleanup and account removal')
    from formal_state import MANAGED_WORK_CONTROL_NAMES, capture_session, work_export_issues
    files={'session/'+name:data for name,data in capture_session(config['client'],config['formal'],
        config['home'],config['cwd'],config['events'],config.get('cursor_config')).items()}
    work=Path(config['work'])
    issues=work_export_issues(work)
    if issues:
        retained=[{'path':item['path'],'reason':item['reason']} for item in issues[:128]
                  if len(item['path'].encode('utf-8'))<=PATH_BYTES]
        report={'schema_version':1,'client':config['client'],'issue_count':len(issues),
            'issues':retained,'omitted_issue_count':len(issues)-len(retained),
            'contents_included':False,'work_export_complete':False}
        encoded=json.dumps(report,separators=(',',':'))
        evidence=CONTROL/'work-export-issues.json';evidence.write_text(encoded);evidence.chmod(0o600)
        print('FORMAL_WORK_EXPORT_ISSUES='+encoded,flush=True)
        raise ValueError('Formal workspace contains unsupported ordinary outputs; full export withheld')
    work_files, export_error = work_inventory(work)
    if export_error is None:
        for path in work_files:
            relative=path.relative_to(work)
            files['work/'+relative.as_posix()]=path
    events=Path(config['events'])
    files['events.jsonl']=events.read_bytes()
    if config['client']=='cursor':
        for name in ('summary.json','ordinary-preflight.json','clock.json'):
            files['lifecycle/'+name]=Path('/run/cursor-private',name).read_bytes()
    else:
        files['lifecycle/agent-cleanup.log']=Path('/agent-cleanup.log').read_bytes()
        if config['formal'].get('author_visual_policy', 'full') != 'full':
            from native_visual_hook import audit_summary
            visual = audit_summary(config['home'])
            if visual is not None:
                files['lifecycle/native-visual-guard.json'] = json.dumps(visual).encode()
    identity=Path('/formal-private/review-source-identity')
    if identity.is_dir():
        for path in regular_files(identity):
            files['lifecycle/review-source-identity/'+path.relative_to(identity).as_posix()]=path.read_bytes()
    draft_report=Path('/formal-private/draft-source-relocation.json')
    if draft_report.is_file():
        files['lifecycle/draft-source-relocation.json']=draft_report.read_bytes()
    response=Path(config['formal']['response_file'])
    if response.is_file() and export_error is None:files['response.json']=response.read_bytes()
    metadata={'schema_version':1,'client':config['client'],
        'work_export_complete':export_error is None,'work_export_error':export_error,
        'work_files':[name[5:] for name in files if name.startswith('work/')],
        'excluded_native_controls':sorted(MANAGED_WORK_CONTROL_NAMES),
        'harness_draft_retention':'ordinary local draft outputs and history retained; local controls recreated',
        'credential_files_included':False,
        'stop_requested':(CONTROL/'stop-requested').exists()}
    files['handoff.json']=json.dumps(metadata).encode()
    size=lambda value:len(value) if isinstance(value,bytes) else value.stat().st_size
    limits={'content_bytes':CONTENT_BYTES,'file_count':FILE_COUNT,'max_path_bytes':PATH_BYTES}
    observed={'content_bytes':sum(size(value) for value in files.values()),'file_count':len(files),
        'max_path_bytes':max(len(name.encode('utf-8')) for name in files)}
    exceeded=[name for name in limits if observed[name]>limits[name]]
    if exceeded and export_error is None:
        export_error={'code':'WORK_EXPORT_BOUND_EXCEEDED','scope':'combined_handoff',
            'observed':observed,'limits':limits,'exceeded':exceeded,
            'work_export_complete':False,'contents_included':False}
        files={name:data for name,data in files.items() if not name.startswith('work/') and name!='response.json'}
        metadata.update(work_export_complete=False,work_export_error=export_error,work_files=[])
        files['handoff.json']=json.dumps(metadata).encode()
    if export_error is not None:
        report=json.dumps(export_error,separators=(',',':'))
        (CONTROL/'work-export-error.json').write_text(report)
        (CONTROL/'work-export-error.json').chmod(0o600)
        print('FORMAL_WORK_EXPORT_ERROR='+report,flush=True)
    if (sum(size(value) for value in files.values())>CONTENT_BYTES or len(files)>FILE_COUNT
            or any(len(name.encode('utf-8'))>PATH_BYTES for name in files)):
        raise ValueError('Diagnostic formal handoff itself exceeds its declared bounds')
    metadata_bytes=sum(size(value) for name,value in files.items()
        if not name.startswith(('work/','session/')) or name=='session/session.json')
    if metadata_bytes>METADATA_BYTES or len(files['session/session.json'])>SESSION_METADATA_BYTES:
        raise ValueError('Formal handoff metadata exceeds its declared bound')
    print('FORMAL_PRIVATE_BASE64_BEGIN',flush=True)
    encoded=EncodedArchive(sys.stdout)
    with gzip.GzipFile(fileobj=encoded,mode='wb',mtime=0) as compressed:
        bounded=TarWriter(compressed)
        with tarfile.open(fileobj=bounded,mode='w|') as archive:
            for name,data in sorted(files.items()):
                entry=tarfile.TarInfo(name);entry.size=size(data);entry.mode=0o600
                with (io.BytesIO(data) if isinstance(data,bytes) else data.open('rb')) as source:
                    archive.addfile(entry,source)
    encoded.finish()
    print('FORMAL_PRIVATE_BASE64_END',flush=True)
    (CONTROL/'finished').touch()


class EncodedArchive:
    def __init__(self, output):
        self.output=output
        self.pending=b''
        self.total=0

    def write(self, data):
        length=len(data)
        self.total+=length
        if self.total>MAX_COMPRESSED:
            raise ValueError('Formal handoff exceeds compressed limit')
        self.pending+=data
        while len(self.pending)>=BASE64_CHUNK_BYTES:
            chunk,self.pending=self.pending[:BASE64_CHUNK_BYTES],self.pending[BASE64_CHUNK_BYTES:]
            self.output.write(base64.b64encode(chunk).decode('ascii')+'\n')
        return length

    def flush(self):
        self.output.flush()

    def finish(self):
        if self.pending:
            self.output.write(base64.b64encode(self.pending).decode('ascii')+'\n')
        self.pending=b''
        self.flush()


class TarWriter:
    def __init__(self, stream):
        self.stream=stream
        self.total=0

    def write(self, data):
        self.total+=len(data)
        if self.total>TAR_BYTES:
            raise ValueError('Formal tar overhead exceeds its bound')
        return self.stream.write(data)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','prepare-runtime','rebind-review','stop-listener','codex-exec','events','capture'])
    parser.add_argument('arguments',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='prepare-runtime':prepare_runtime()
    elif args.action=='rebind-review':require_guest();rebind_review()
    elif args.action=='stop-listener':return stop_listener()
    elif args.action=='capture':capture()
    elif args.action=='codex-exec':codex_exec(args.arguments)
    else:
        config=settings();emit_events(config['client'],Path(config['events']),CONTROL/'events-finished')
    return 0


if __name__=='__main__':raise SystemExit(main())
