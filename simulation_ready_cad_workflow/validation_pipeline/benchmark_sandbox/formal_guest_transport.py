"""Trusted formal-turn transport for the existing disposable Linux guests."""
import base64
import errno
import gzip
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path, PurePosixPath
import shutil
import stat
import tarfile
import threading
import time
import uuid

from .execution import HarnessControl
from .formal_state import relay_original_event
from .formal_archive import read_files
from .formal_limits import CAPTURE_BYTES, POST_MODEL_CAPTURE_SECONDS
from .remote.hpc.prepare import prepare_hpc


def decode_native_line(line, client):
    """Decode a native record plus complete adjacent trusted progress frames."""
    prefix=b'FORMAL_NATIVE_EVENT='
    if not line.startswith(prefix):raise ValueError('Expected one formal native event record')
    text=line[len(prefix):].decode('utf-8')
    decoder=json.JSONDecoder()
    row,end=decoder.raw_decode(text)
    if not isinstance(row,dict) or set(row)!={'client','event'} or row['client']!=client or not isinstance(row['event'],dict):
        raise ValueError('Unexpected formal event client or shape')
    remaining=text[end:].strip()
    known={'ready','prompt_released','client_finished','observer_finished','observation_error'}
    known|=({'turn.started','item.started','item.completed','turn.completed','turn.failed'} if client=='codex'
        else {'assistant','tool_call:started','tool_call:completed','result:success','result:error'})
    while remaining:
        marker='HPC_PAIR_EVENT='
        if not remaining.startswith(marker):raise ValueError('Unknown trailing formal event data')
        progress,end=decoder.raw_decode(remaining[len(marker):])
        if (not isinstance(progress,dict) or set(progress)!={'kind','sequence','guest_monotonic','guest_boot_id'}
            or progress['kind'] not in known or type(progress['sequence']) is not int or progress['sequence']<0
            or type(progress['guest_monotonic']) not in (int,float) or not math.isfinite(progress['guest_monotonic'])
            or progress['guest_monotonic']<0 or not isinstance(progress['guest_boot_id'],str)
            or str(uuid.UUID(progress['guest_boot_id']))!=progress['guest_boot_id']):
            raise ValueError('Invalid adjacent guest progress record')
        remaining=remaining[len(marker)+end:].strip()
    return row

def _reference_originals(files, reference_source, private_values):
    name='lifecycle/review-source-identity/manifest.json'
    if name not in files:
        return []
    manifest=json.loads(files[name])
    expected={'source':'trusted_host_reference_snapshot','path_base':'sources/reference',
        'lookup':'review/<document>; original_sha256'}
    if (manifest.get('passed') is not True or manifest.get('original_documents')!=expected
            or manifest.get('scope')!='review/prepared/**/*.json'
            or not isinstance(manifest.get('documents'),list) or reference_source is None):
        raise ValueError('Verified retained reference originals are required')
    reference=Path(reference_source).resolve(strict=True)
    originals=[];seen=set();overlap=max((len(value)-1 for value in private_values),default=0)
    for row in manifest['documents']:
        if not isinstance(row,dict) or not isinstance(row.get('document'),str):
            raise ValueError('Unexpected retained reference document')
        path=PurePosixPath(row['document']);digest=row['original_sha256']
        if (not path.parts or path.is_absolute() or '..' in path.parts or path.as_posix()!=row['document']
                or '\\' in row['document'] or path.parts[0]!='prepared' or path.suffix!='.json'
                or path in seen or not isinstance(digest,str) or not re.fullmatch('[0-9a-f]{64}',digest)):
            raise ValueError('Unexpected retained reference original')
        seen.add(path)
        source=reference/'review'/path
        if source.is_symlink() or not source.is_file() or not source.resolve().is_relative_to(reference/'review/prepared'):
            raise ValueError('Retained reference original is absent or outside its snapshot')
        measured=hashlib.sha256();tail=b''
        with source.open('rb') as stream:
            for data in iter(lambda:stream.read(1024*1024),b''):
                if any(value in tail+data for value in private_values):
                    raise ValueError('Private account value withheld retained reference original')
                measured.update(data)
                tail=(tail+data)[-overlap:] if overlap else b''
        if measured.hexdigest()!=digest:
            raise ValueError('Retained reference original differs from guest rebinding evidence')
        originals.append((source,'lifecycle/review-source-identity/originals/'+path.as_posix()))
    return originals


def decode_handoff(stdout, output, private_values, *, reference_source=None):
    files,metadata=read_files(stdout,private_values)
    originals=_reference_originals(files,reference_source,private_values)
    output=Path(output);output.mkdir(mode=0o700,exist_ok=False)
    for folder in ('work','session'):(output/folder).mkdir(mode=0o700)
    for name,data in files.items():
        path=output.joinpath(*PurePosixPath(name).parts)
        path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with path.open('xb') as stream:stream.write(data)
        path.chmod(0o600)
    for source,name in originals:
        target=output.joinpath(*PurePosixPath(name).parts)
        target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with source.open('rb') as original,target.open('xb') as copied:
            shutil.copyfileobj(original,copied,length=1024*1024)
        target.chmod(0o600)
    return metadata


def secret_values(value):
    if isinstance(value,dict):return [item for child in value.values() for item in secret_values(child)]
    if isinstance(value,list):return [item for child in value for item in secret_values(child)]
    return [value.encode()] if isinstance(value,str) and len(value)>=16 else []


def send_stop(directory):
    directory=Path(directory)
    endpoint=directory/'formal-stop.in'
    if not endpoint.exists():return False
    if not stat.S_ISFIFO(endpoint.lstat().st_mode):raise ValueError('The formal stop endpoint is not an owned FIFO')
    try:descriptor=os.open(endpoint,os.O_WRONLY|os.O_NONBLOCK|os.O_NOFOLLOW)
    except OSError as error:
        if error.errno in (errno.ENOENT,errno.ENXIO):return False
        raise
    try:return os.write(descriptor,b'STOP\n')==5
    finally:os.close(descriptor)


def run_guest_turn(request, profile, output, cancel, report):
    from .formal_transport import backend_profile, describe_layout
    transport_profile=profile
    profile=backend_profile(profile);output=Path(output)
    client=request['client'];layout=describe_layout(profile,output,client,request.get('readonly',False))
    if client=='cursor' and request.get('images'):
        raise ValueError('The reviewed original Cursor interface has no verified image argument')
    sources=output/'sources';sources.mkdir(mode=0o700)
    shutil.copytree(request['reference_source'],sources/'reference')
    shutil.copyfile(request['response_schema_file'],sources/'reference/formal-response-schema.json')
    (sources/'input').mkdir()
    shutil.copyfile(request['prompt_file'],sources/'PROMPT.md')
    task={'schema_version':1,'client':client,'prompt_file':str(sources/'PROMPT.md'),
        'input_directory':str(sources/'input'),'reference_directory':str(sources/'reference'),
        'newremote_run_root':layout['root'],'model':request['model'],'timeout_seconds':None}
    spec=sources/'task.json';spec.write_text(json.dumps(task))
    images=[layout['reference']+'/'+Path(path).resolve().relative_to(Path(request['reference_source']).resolve()).as_posix()
            for path in request.get('images',[])]
    formal={'work_source':request['work_source'],'session_id':request.get('session_id'),
        'session_state_source':request.get('session_state_source'),'readonly':bool(request.get('readonly')),
        'images':images,'reasoning_effort':request.get('reasoning_effort') if client=='codex' else None,
        'author_visual_policy':request.get('author_visual_policy','full'),
        'native_visual_capability':request.get('native_visual_capability')}
    for name in ('chrono_image','chrono_image_sha256'):
        if name in transport_profile:formal[name]=transport_profile[name]
    runtime_path=output/'runtime.json';runtime_path.write_text(json.dumps(profile))
    record=prepare_hpc(spec,output/'bundle',planned_runtime={'outer_backend':profile['backend'],'runtime_descriptor':profile},formal_turn=formal)
    payload=output/'bundle/payload';target=Path(layout['root']);scoped_cancel=threading.Event()
    if cancel.is_set():scoped_cancel.set()
    if profile['backend']=='cpu_srt_guest':
        from .remote.cpu.cursor_guest import run_prepared
        preflight=run_prepared(output/'bundle',runtime_path,cancel_event=scoped_cancel,
            harness_control=HarnessControl(scoped_cancel),preflight_only=True)
        if preflight.get('passed') is not True:
            empty=output/'unreleased';empty.mkdir();(empty/'events.jsonl').write_text('')
            return {'receipt':preflight,'events':empty/'events.jsonl','work':empty/'work','session':empty/'session','response':empty/'response.json'}
        log=target/'run/srt/stdout.log';stop_directory=target/'run/private-work'
    else:
        from .remote.hpc.runner import run_prepared
        case=json.loads((payload/('binding.json' if client=='codex' else 'launch-plan.json')).read_text())
        runtime_output=target/'sandbox' if client=='codex' else target/case['case']
        log=runtime_output/'stdout.log';stop_directory=runtime_output/'rootfs/work'
    account=Path(profile['normal_account_source']);original=account.read_bytes();values=secret_values(json.loads(original))
    stop=threading.Event();errors=[];observed=[];keepers=[];state={'stop_sent':False,'forced_outer_cancel':False}
    def watch():
        offset=0;pending=b'';cancelled_at=None;discard_line=False
        try:
            while not stop.wait(.05):
                if not keepers and all((stop_directory/name).exists() for name in ('formal-stop.in','formal-stop.out')):
                    for name in ('formal-stop.in','formal-stop.out'):
                        path=stop_directory/name;info=path.lstat()
                        if not stat.S_ISFIFO(info.st_mode) or stat.S_IMODE(info.st_mode)!=0o600:
                            raise ValueError('Unexpected formal FIFO metadata')
                        keepers.append(os.open(path,os.O_RDWR|os.O_NONBLOCK|os.O_NOFOLLOW))
                if log.is_file():
                    with log.open('rb') as stream:stream.seek(offset);data=stream.read(65536);offset+=len(data)
                    if discard_line:
                        _,separator,data=data.partition(b'\n')
                        if separator:discard_line=False
                    pending+=data
                    while b'\n' in pending:
                        line,pending=pending.split(b'\n',1)
                        if not line.startswith(b'FORMAL_NATIVE_EVENT='):continue
                        row=decode_native_line(line,client)
                        relay_original_event({'formal_turn':True},row,original,lambda _kind,**value:report({'type':'original_event',**value}))
                        observed.append(row['event'])
                    if len(pending)>1024*1024:
                        if pending.startswith(b'FORMAL_NATIVE_EVENT='):raise ValueError('Formal native event line exceeds bound')
                        pending=b'';discard_line=True
                if cancel.is_set():
                    if cancelled_at is None:cancelled_at=time.monotonic()
                    if not state['stop_sent']:state['stop_sent']=send_stop(stop_directory)
                    grace=POST_MODEL_CAPTURE_SECONDS+120 if state['stop_sent'] else 60
                    if time.monotonic()-cancelled_at>grace:
                        state['forced_outer_cancel']=True;scoped_cancel.set()
        except Exception as error:
            errors.append(type(error).__name__);scoped_cancel.set()
    watcher=threading.Thread(target=watch,daemon=True);watcher.start()
    receipt=None
    try:
        receipt=run_prepared(output/'bundle',runtime_path,cancel_event=scoped_cancel,harness_control=HarnessControl(scoped_cancel),
            capture_limit_bytes=CAPTURE_BYTES)
    finally:
        stop.set();watcher.join(timeout=5)
        for descriptor in keepers:os.close(descriptor)
    if watcher.is_alive():errors.append('formal_observer_stop_unconfirmed')
    same=account.read_bytes()==original
    receipt.update(formal_observer_errors=errors,original_account_unchanged=same,
        formal_stop=state,work_export_complete=False)
    spool=stop_directory/'formal-serial.log'
    if spool.is_file():
        receipt['private_serial_capture']={'path':str(spool),'bytes':spool.stat().st_size,
            'bounded_bytes':CAPTURE_BYTES+1,'overflow_sentinel_bytes':1,'retained':True,
            'evidence_path':str(spool)}
        if receipt.get('cleanup_confirmed') is True:
            retained=output/'private-serial.stdout.log'
            try:
                with spool.open('rb') as source,retained.open('xb') as target:
                    shutil.copyfileobj(source,target,length=1024*1024)
                retained.chmod(0o600)
                receipt['private_serial_capture']['evidence_path']=str(retained)
            except OSError as error:
                receipt['private_serial_capture']['copy_error']=type(error).__name__
    if receipt.get('cleanup_confirmed') is True:
        for name in ('formal-stop.in','formal-stop.out'):
            path=stop_directory/name
            if path.exists() and stat.S_ISFIFO(path.lstat().st_mode):path.unlink()
    state['fifo_absent_after_cleanup']=all(not (stop_directory/name).exists() for name in ('formal-stop.in','formal-stop.out'))
    if cancel.is_set():receipt.update(status='cancelled',passed=False)
    handoff=output/'guest-handoff'
    if receipt.get('cleanup_confirmed') is True and same and not errors and log.is_file():
        try:
            metadata=decode_handoff(log.read_text(errors='replace').replace('\r\n','\n'),handoff,values,
                reference_source=sources/'reference')
            receipt.update(work_export_complete=metadata['work_export_complete'],formal_handoff_released=True)
            if metadata.get('work_export_error') is not None:
                receipt.update(passed=False, work_export_error=metadata['work_export_error'])
        except (OSError,ValueError,KeyError,tarfile.TarError) as error:
            receipt.update(passed=False,formal_handoff_released=False,formal_handoff_error=type(error).__name__)
    else:receipt.update(passed=False,formal_handoff_released=False)
    if receipt.get('formal_handoff_released') is not True:
        handoff=output/'unreleased-handoff'
    if not handoff.exists():
        handoff.mkdir(mode=0o700);(handoff/'events.jsonl').write_text(''.join(json.dumps(event)+'\n' for event in observed))
    del original
    (output/'guest-backend-receipt.json').write_text(json.dumps(receipt,indent=2))
    return {'receipt':receipt,'events':handoff/'events.jsonl','work':handoff/'work',
        'session':handoff/'session','response':handoff/'response.json',
        'native_visual_audit':handoff/'lifecycle/native-visual-guard.json'}
