"""Original Cursor startup and owned input lifecycle; no account in argv/env."""
import array
from datetime import datetime,timezone
import errno
import fcntl
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import termios
import threading
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime_transport import normalize_runtime_proxies
from plain_stdin import PlainStdin
from cursor_controls import prepare_controls
from startup_observation import SingleFileObservation

def save(path,value):
    path=Path(path);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value));os.replace(temp,path)

def queued(descriptor):
    value=array.array('i',[0]);fcntl.ioctl(descriptor,termios.FIONREAD,value,True);return value[0]

def main():
    phase=sys.argv[1];c=json.loads(Path(sys.argv[2]).read_text());home=Path(os.environ['HOME']);work=Path(c['work'])
    env=normalize_runtime_proxies(os.environ)
    env.update({'CURSOR_CONFIG_DIR':c['client_state'],'CURSOR_DATA_DIR':str(home/'state'),
        'XDG_CONFIG_HOME':c['private_auth_root'],'NODE_USE_ENV_PROXY':'1','CASE_FILE':c['case_file']})
    (home/'state').mkdir(exist_ok=True)
    controls=prepare_controls(c,home)
    if not controls['passed']:raise RuntimeError('Ordinary immutable-control gates failed')
    if phase=='preflight':
        print(json.dumps({'type':'ordinary_controls','receipt':controls}),flush=True)
        return subprocess.run(['/opt/cursor/node',c['trusted_public']+'/cursor_component.cjs'],env=env,cwd=work,timeout=65).returncode
    auth=Path(c['private_auth_root'])/'cursor/auth.json'
    if not auth.is_file():raise RuntimeError('Expected task-private login file is absent')
    from agent_support import cursor_command
    argv=['/opt/cursor/node',c['trusted_public']+'/cursor_component.cjs','--held-input-validation'] if c['validation_only'] else cursor_command(c)
    if c.get('formal_turn'):
        sys.path.insert(0,c['trusted_public']+'/code')
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_state import cursor_arguments
        argv=cursor_arguments(argv,c['formal_turn'])
    read_fd,write_fd=os.pipe();os.write(write_fd,b'\n')
    if queued(read_fd)!=1:raise RuntimeError('Owned input prefix control failed')
    state={'argv':argv,'launcher_pid':os.getpid(),'launcher_pgid':os.getpgrp(),'config_controls':controls,
        'prompt_released':False,'stdin_eof_released':False,'source_clock_domain':c['source_clock_domain']}
    client=None;file_observer=None;readers=[];stop_readers=threading.Event();packets=queue.Queue(maxsize=32);pending=b'';closed=set();captured=0
    input_ready=False;input_eof=False;input_pending=bytearray();input_writer=None
    write_stream=os.fdopen(write_fd,'wb',buffering=0);os.set_blocking(0,False)
    started=time.monotonic();model_start=None;error=None;cancel=threading.Event();drain_deadline=None
    previous={sig:signal.signal(sig,lambda *_:cancel.set()) for sig in (signal.SIGTERM,signal.SIGINT)}
    def pump(stream,name):
        try:
            while not stop_readers.is_set():
                data=os.read(stream.fileno(),65536)
                packet=(name,data,time.monotonic(),datetime.now(timezone.utc).isoformat())
                while not stop_readers.is_set():
                    try:packets.put(packet,timeout=.05);break
                    except queue.Full:pass
                if not data:break
        except OSError:pass
    with (home/'events.jsonl').open('xb') as events,(home/'client.stderr.log').open('xb') as stderr:
        try:
            file_observer=SingleFileObservation(auth)
            client=subprocess.Popen(argv,stdin=read_fd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,cwd=work,start_new_session=True)
            state.update(stock_started=True,stock_pid=client.pid,child_pgid=os.getpgid(client.pid))
            if state['child_pgid']!=client.pid or client.pid<=1:raise RuntimeError('Owned client session not established')
            readers=[threading.Thread(target=pump,args=(stream,name),daemon=True) for stream,name in ((client.stdout,'stdout'),(client.stderr,'stderr'))]
            for reader in readers:reader.start()
            while client.poll() is None or len(closed)<2:
                if client.poll() is not None and drain_deadline is None:drain_deadline=time.monotonic()+2
                if drain_deadline is not None and time.monotonic()>=drain_deadline:
                    state['cleanup_timed_out']=True
                    raise TimeoutError('Client exited but inherited output pipes did not close during finalization')
                if cancel.is_set() or (home/'stop-client.json').exists():state['cancelled']=True;break
                file_observer.update()
                if file_observer.write_close_seen:
                    raise RuntimeError('Unexpected write-close on the one supplied temporary file')
                state.update(sole_file_open_observed=file_observer.open_seen,
                    sole_file_read_close_observed=file_observer.read_close_seen,
                    sole_file_open_and_close_observed=file_observer.open_seen and file_observer.read_close_seen,
                    sole_file_write_close_observed=file_observer.write_close_seen)
                if read_fd is not None and queued(read_fd)==0:
                    os.close(read_fd);read_fd=None;state['parent_pipe_sentinel_consumed']=True
                startup_observed=state.get('parent_pipe_sentinel_consumed') and state.get('sole_file_open_and_close_observed')
                if not startup_observed and time.monotonic()-started>c['startup_timeout_seconds']:
                    raise TimeoutError('Original client file/read-close and input ordering did not become ready')
                if startup_observed and not input_ready and (home/'auth-unlinked.json').exists():
                    if auth.exists():raise RuntimeError('Temporary account path remains before release')
                    try:(auth.parent/'readonly-control.txt').write_text('NONSECRET');raise RuntimeError('Auth directory is writable')
                    except OSError as exc:
                        if exc.errno not in (errno.EROFS,errno.EACCES,errno.EPERM):raise
                    state.update(auth_readonly_confirmed=True,auth_absent=True,pre_model_ready=True)
                    input_ready=True
                if input_ready and not input_eof:
                    try:data=os.read(0,65536)
                    except BlockingIOError:data=None
                    if data==b'':
                        input_eof=True;payload=bytes(input_pending)
                        if not payload or payload!=Path(c['prompt_file']).read_bytes():raise ValueError('Released public prompt mismatch')
                        input_writer=PlainStdin(write_stream,payload);model_start=time.monotonic()
                    elif data is not None:
                        input_pending.extend(data)
                        if len(input_pending)>1024*1024:raise ValueError('Public prompt exceeds1MiB bound')
                if input_writer is not None:
                    input_writer.step()
                    if input_writer.closed:
                        state.update(prompt_released=True,stdin_eof_released=True,released_prompt_bytes=input_writer.written)
                if model_start is not None and c['authoring_timeout_seconds'] is not None and time.monotonic()-model_start>c['authoring_timeout_seconds']:
                    raise TimeoutError('Cursor authoring budget expired')
                save(home/'client-state.json',{**state,'stock_alive':client.poll() is None,'elapsed_seconds':time.monotonic()-started})
                try:name,data,stamp,utc=packets.get(timeout=.025)
                except queue.Empty:continue
                if not data:closed.add(name);continue
                captured+=len(data)
                if captured>8*1024*1024:raise RuntimeError('Original client output exceeded8MiB bound')
                if name=='stderr':stderr.write(data);stderr.flush();continue
                pending+=data
                while b'\n' in pending:
                    line,pending=pending.split(b'\n',1)
                    try:value=json.loads(line)
                    except ValueError:value={'type':'non_json_stdout','text':line.decode('utf-8','replace')}
                    record={'observed_monotonic':stamp,'observed_utc':utc,'source_clock_domain':c['source_clock_domain'],'event':value}
                    events.write((json.dumps(record)+'\n').encode());events.flush()
        except BaseException as exc:error={'type':type(exc).__name__,'message':str(exc)}
        finally:
            if client is not None:
                if state.get('child_pgid')==client.pid:
                    try:os.killpg(client.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                if client.poll() is None:
                    try:client.wait(timeout=4)
                    except subprocess.TimeoutExpired:pass
                if state.get('child_pgid')==client.pid:
                    try:os.killpg(client.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                if client.poll() is None:client.wait(timeout=3)
                state['owned_group_cleanup_completed']=False
                try:os.killpg(client.pid,0)
                except ProcessLookupError:state['owned_group_cleanup_completed']=True
            stop_readers.set()
            if read_fd is not None:os.close(read_fd)
            if not write_stream.closed:write_stream.close()
            for reader in readers:reader.join(timeout=2)
            if client is not None:client.stdout.close();client.stderr.close()
            if file_observer is not None:file_observer.close()
            for sig,handler in previous.items():signal.signal(sig,handler)
    state.update(returncode=None if client is None else client.returncode,guardian_alive_before_final=True,error=error,
        io_threads_stopped=not any(reader.is_alive() for reader in readers),stdin=None if input_writer is None else input_writer.receipt(),captured_bytes=captured,wall_seconds=time.monotonic()-started)
    state['input_delivered']=input_writer is not None and input_writer.written==input_writer.total and input_writer.closed and not input_writer.early_closed
    save(home/'client-result.json',state)
    return 0 if not error and not state.get('cancelled') and state.get('returncode')==0 and state.get('owned_group_cleanup_completed') and state['input_delivered'] and state['io_threads_stopped'] else 1

if __name__=='__main__':raise SystemExit(main())
