"""Trusted task-owned WSL controller for the original Cursor backend."""
import argparse
import atexit
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import time
import uuid


def save(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2));os.replace(temporary,path)

def emit(kind,**value):print(json.dumps({'type':kind,**value}),flush=True)

def owned(path,mode=0o700):
    path=Path(path);path.mkdir(parents=True,exist_ok=True);os.chown(path,1000,1000);path.chmod(mode);return path

def regular(path,text,mode=0o600):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text);os.chown(path,1000,1000);path.chmod(mode)

def stage(value):
    c=value['config'];root=Path(c['pair_root']);public=Path(c['trusted_public'])
    owned(c['controller_parent'])
    for key in ('controller_root','client_state','controls','etc_root','private_auth_root'):
        path=Path(c[key])
        if not path.is_relative_to(root):raise ValueError('Cursor task path leaves prepared pair root')
        if path.exists():raise FileExistsError('Fresh Cursor state already exists: '+key)
        owned(path)
    clock=time.get_clock_info('monotonic');boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if clock.implementation!='clock_gettime(CLOCK_MONOTONIC)' or str(uuid.UUID(boot))!=boot:raise RuntimeError('Unsupported source clock')
    c['source_clock_domain']={'kind':'linux-clock-monotonic','environment':'CADHarness-Isolation','boot_id':boot,'time_namespace':'initial'}
    controls=Path(c['controls']);work=Path(c['work']);parent=Path(c['controller_parent'])
    for name in ('cursor','claude','git'):owned(controls/name)
    for name in ('commands','agents'):owned(controls/'claude'/name)
    owned(controls/'git/hooks')
    regular(controls/'git/config','');regular(controls/'git/fence.txt','READONLY_GIT_CONTROLS')
    for path,data in {
        controls/'cursor/hooks.json':{'version':1,'hooks':{}},controls/'cursor/mcp.json':{'mcpServers':{}},
        controls/'claude/settings.json':{},controls/'claude/settings.local.json':{},controls/'root-mcp.json':{'mcpServers':{}},
    }.items():regular(path,json.dumps(data))
    regular(controls/'cursor/fence.txt','READONLY_PROJECT_CONTROLS')
    readonly=[m['target'] for m in c['task_policy']['mounts'] if m['access']=='read']+[c['input'],c['client_state']]
    regular(controls/'cursor/sandbox.json',json.dumps(c['cursor_native_policies']['run']))
    for phase,home in [('preflight',str(Path(c['controller_root'])/'preflight-srt/private-home')),('run',str(Path(c['srt_output'])/'private-home'))]:
        phase_root=controls/phase;phase_root.mkdir()
        for name in ('cursor','claude','git'):shutil.copytree(controls/name,phase_root/name)
        shutil.copyfile(controls/'root-mcp.json',phase_root/'root-mcp.json')
        policy_path=phase_root/'cursor/sandbox.json';policy=json.loads(policy_path.read_text())
        policy=c['cursor_native_policies'][phase];policy_path.write_text(json.dumps(policy))
        for path in [phase_root,*phase_root.rglob('*')]:
            os.chown(path,1000,1000);path.chmod(0o700 if path.is_dir() else 0o600)
    for name in ('.cursor','.claude','.git'):(work/name).mkdir(exist_ok=False)
    regular(work/'.mcp.json','{}')
    state=Path(c['client_state'])
    permissions={'allow':[],'deny':['Read(/**)','Write(/**)','WebFetch(*)','Mcp(*:*)']}
    hook_command='/opt/cursor/node '+str(public/'cursor_guard.cjs')
    hooks={'version':1,'hooks':{'preToolUse':[{'command':hook_command,'matcher':'*','failClosed':True,'timeout':5}]}}
    if c.get('formal_turn'):
        sys.path.insert(0,c['public_code'])
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_cursor_policy import configure_local, formal_hook_config
        permissions=configure_local(c,public)
        hooks=formal_hook_config(hook_command)
    regular(state/'cli-config.json',json.dumps({'version':1,'approvalMode':'allowlist','permissions':permissions,'sandbox':{'mode':'enabled','readBoundary':'workspace',
        'networkAccess':'user_config_only','networkAllowlist':[]}}))
    regular(state/'mcp.json','{"mcpServers":{}}');regular(state/'permissions.json','{}')
    etc=Path(c['etc_root']);owned(etc/'cursor');owned(etc/'ssl/certs')
    regular(etc/'passwd','harness:x:1000:1000::/home/controller:/bin/bash\n',0o644)
    regular(etc/'group','harness:x:1000:\n',0o644)
    for name in ('resolv.conf','hosts'):regular(etc/name,'',0o644)
    regular(etc/'cursor/hooks.json',json.dumps(hooks))
    config_path=public/'config.json';save(config_path,c);config_path.chmod(0o444)
    case={**c,'base':str(parent),'command':'/usr/bin/python3 -I '+str(public/'cursor_probe.py')+' '+str(config_path)}
    save(c['case_file'],case);Path(c['case_file']).chmod(0o444)
    owned(parent/'controller-home')
    def drop():os.setgroups([]);os.setgid(1000);os.setuid(1000)
    positive={'declared_task_folders':all(Path(m['target']).is_dir() for m in c['task_policy']['mounts'])}
    if not all(positive.values()):raise RuntimeError('Staged declared folders are missing')
    result=subprocess.run(view(c,['/opt/cursor/node',str(public/'cursor_component.cjs'),'--normalize-config']),
        env=environment(c),preexec_fn=drop,capture_output=True,text=True,timeout=25)
    regular(Path(c['controller_root'])/'normalize.stdout.log',result.stdout)
    regular(Path(c['controller_root'])/'normalize.stderr.log',result.stderr)
    if result.returncode:raise RuntimeError('Original normalizer failed before account delivery')
    save(Path(c['controller_root'])/'stage.json',{'positive_file_controls':positive,'account_accessed':False,'model_started':False})
    emit('staged',positive_file_controls=positive,account_accessed=False,model_started=False)

def environment(c):
    return {'HOME':'/home/controller','PATH':'/usr/bin:/bin','SHELL':'/bin/bash','LANG':'C','LC_ALL':'C','TMPDIR':'/tmp',
        'CASE_FILE':c['case_file'],'CURSOR_CONFIG_DIR':c['client_state'],'CURSOR_DATA_DIR':c['client_state']+'/data','GIT_OPTIONAL_LOCKS':'0'}

def view(c,command,phase='run'):
    root=PurePosixPath(c['pair_root']);parent=PurePosixPath(c['controller_parent']);controls=PurePosixPath(c['controls'])/phase;work=PurePosixPath(c['work'])
    CANDIDATE=PurePosixPath(c['runtime']['cursor_candidate_root']);PUBLIC=PurePosixPath(c['runtime']['cursor_public_root'])
    args=['/usr/bin/bwrap','--unshare-user','--unshare-pid','--unshare-ipc','--unshare-uts','--die-with-parent','--new-session',
        '--uid','1000','--gid','1000','--cap-drop','ALL','--proc','/proc','--dev','/dev','--tmpfs','/tmp','--dir','/lib','--dir','/sbin','--dir','/home',
        '--ro-bind','/lib/ld-musl-x86_64.so.1','/lib/ld-musl-x86_64.so.1','--ro-bind',str(CANDIDATE/'usrbin'),'/usr/bin',
        '--ro-bind','/usr/lib','/usr/lib','--dir','/bin','--ro-bind','/bin/busybox','/bin/busybox','--ro-bind',str(PUBLIC/'support/bin/bash'),'/bin/bash',
        '--symlink','busybox','/bin/sh','--symlink','busybox','/bin/cat','--symlink','busybox','/bin/ls','--symlink','busybox','/bin/mkdir','--ro-bind','/sbin/tini-static','/sbin/tini-static',
        '--ro-bind',str(PUBLIC/'support/lib64'),'/lib64','--ro-bind',str(PUBLIC/'support/lib/x86_64-linux-gnu'),'/lib/x86_64-linux-gnu',
        '--ro-bind',str(PUBLIC/'cursor'),'/opt/cursor','--ro-bind',str(CANDIDATE/'node_modules'),'/opt/srt/node_modules',
        '--bind',str(root),str(root),'--bind',str(parent/'controller-home'),'/home/controller','--ro-bind',c['etc_root'],'/etc',
        '--ro-bind','/etc/ssl/certs','/etc/ssl/certs','--ro-bind','/etc/resolv.conf','/etc/resolv.conf','--ro-bind','/etc/hosts','/etc/hosts',
        '--ro-bind',c['trusted_public'],c['trusted_public'],'--ro-bind',c['controls'],c['controls'],
        '--ro-bind',c['input'],c['input'],'--ro-bind',c['reference'],c['reference'],
        '--ro-bind',str(controls/'cursor'),str(work/'.cursor'),'--ro-bind',str(controls/'claude'),str(work/'.claude'),
        '--ro-bind',str(controls/'git'),str(work/'.git'),'--ro-bind',str(controls/'root-mcp.json'),str(work/'.mcp.json'),
        '--ro-bind',c['private_auth_root'],c['private_auth_root']]
    if c.get('formal_cursor_ignore'):
        args+=['--ro-bind',c['formal_cursor_ignore'],str(work/'.cursorignore')]
    virtual={'/bin','/usr/bin','/usr/lib','/lib','/lib64','/opt/cursor','/etc',c['trusted_public'],c['input'],c['reference']}
    for value in c['runtime_read_paths']:
        if value not in virtual:args+=['--ro-bind',value,value]
    for mount in c['task_policy']['mounts']:
        if mount['access']=='read':args+=['--ro-bind',mount['target'],mount['target']]
    return args+['--remount-ro','/','--chdir',c['work'],'--',*command]

def read_json(path):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return None

def event_rows(path):
    path=Path(path)
    if not path.is_file():return []
    return [json.loads(line) for line in path.read_bytes().split(b'\n')[:-1] if line]

def secret_values(value,key=''):
    if isinstance(value,dict):return [item for name,child in value.items() for item in secret_values(child,name)]
    if isinstance(value,list):return [item for child in value for item in secret_values(child,key)]
    return [value] if isinstance(value,str) and len(value)>16 and any(part in key.lower() for part in ('token','secret','key')) else []

def sanitized(text,values):
    for value in values:text=text.replace(value,'[REDACTED]')
    text=re.sub(r'eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+','[REDACTED_JWT]',text)
    text=re.sub(r'(https?://)[^/@\s]+@',r'\1[REDACTED_USERINFO]@',text)
    text=re.sub(r'(?i)Bearer\s+[A-Za-z0-9._~+/-]+=*','Bearer [REDACTED]',text)
    return re.sub(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}','[REDACTED_EMAIL]',text)

def run_view(c,phase):
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip()!=c['source_clock_domain']['boot_id']:raise RuntimeError('WSL source clock domain changed after staging')
    if time.get_clock_info('monotonic').implementation!='clock_gettime(CLOCK_MONOTONIC)':raise RuntimeError('Source monotonic clock changed')
    case=Path(c['controller_root'])
    def drop():os.setgroups([]);os.setgid(1000);os.setuid(1000)
    out=(case/(phase+'-coordinator.stdout.log')).open('wb');err=(case/(phase+'-coordinator.stderr.log')).open('wb')
    process=subprocess.Popen(['/sbin/tini-static','-s','-p','SIGTERM','--',*view(c,['/usr/bin/python3','-B',c['trusted_public']+'/cursor_coordinator.py',phase,c['trusted_public']+'/config.json'],phase=phase)],
        stdin=subprocess.DEVNULL,stdout=out,stderr=err,env=environment(c),preexec_fn=drop,start_new_session=True)
    out.close();err.close();return process

def preflight(c):
    case=Path(c['controller_root']);process=run_view(c,'preflight')
    try:process.wait(timeout=100)
    except subprocess.TimeoutExpired:
        (case/'cancel').touch();process.wait(timeout=15)
    runtime=read_json(case/'preflight-runtime.json') or {};rows=[]
    log=case/'preflight-srt/stdout.log'
    for line in log.read_text(errors='replace').splitlines() if log.exists() else []:
        try:rows.append(json.loads(line))
        except ValueError:pass
    observed=next((row for row in reversed(rows) if 'reports' in row),{})
    result={'scope':'No-account original Cursor declared-folder controls','runtime':runtime,'observed':observed,'records':rows,'stderr_tail':(case/'preflight-srt/stderr.log').read_text(errors='replace')[-6000:] if (case/'preflight-srt/stderr.log').exists() else '',
        'passed':process.returncode==0 and runtime.get('status')=='completed' and runtime.get('cleanup_confirmed') is True and observed.get('passed') is True}
    result=json.loads(sanitized(json.dumps(result),[]))
    save(case/'preflight.json',result);emit('preflight',receipt=result);return 0 if result['passed'] else 1

def run(c):
    case=Path(c['controller_root']);home=Path(c['srt_output'])/'private-home';auth=Path(c['private_auth_root'])/'cursor/auth.json'
    sys.path.insert(0,c['public_code'])
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_state import restore_session, relay_original_event
    if (read_json(case/'preflight.json') or {}).get('passed') is not True:raise RuntimeError('Fresh preflight required before account delivery')
    with (case/'run-started.json').open('x') as stream:json.dump({'started_utc':datetime.now(timezone.utc).isoformat()},stream)
    account=sys.stdin.buffer.read(256*1024+1)
    if not 0<len(account)<=256*1024 or not isinstance(json.loads(account),dict):raise ValueError('Unsupported one-file login')
    owned(auth.parent)
    descriptor=os.open(auth,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(descriptor,'wb') as stream:stream.write(account)
    os.chown(auth,1000,1000);atexit.register(lambda:auth.unlink(missing_ok=True))
    (Path(c['work'])/'CURSOR_BINDING_VALIDATION.txt').unlink(missing_ok=True)
    process=None;ready=False;released=False;cancelled=False;count=0;error=None;started=time.monotonic();last_beat=0;ready_at=None;cancel_at=None
    try:
        restore_session('cursor',c.get('formal_turn'),home,c['work'],c['client_state'])
        process=run_view(c,'run')
        while process.poll() is None:
            state=read_json(home/'client-state.json') or {}
            if state.get('sole_file_write_close_observed') is True:
                raise RuntimeError('Unexpected temporary-file write-close before handoff')
            if (state.get('parent_pipe_sentinel_consumed') is True
                    and state.get('sole_file_open_and_close_observed') is True
                    and state.get('sole_file_write_close_observed') is False and auth.exists()):
                auth.unlink();save(home/'auth-unlinked.json',{'removed':True})
            if not ready and state.get('pre_model_ready') is True:
                if (auth.exists() or state.get('auth_readonly_confirmed') is not True
                        or state.get('sole_file_open_and_close_observed') is not True
                        or state.get('sole_file_write_close_observed') is not False):raise RuntimeError('Unsafe readiness state')
                emit('ready',pre_model_ready=True,source_clock_domain=c['source_clock_domain']);ready=True;ready_at=time.monotonic()
            if (case/'cancel').exists():
                if home.is_dir():save(home/'stop-client.json',{'cancel':True})
                else:(case/'cancel-srt').touch()
                cancelled=True
                if cancel_at is None:cancel_at=time.monotonic()
            if cancel_at is not None and time.monotonic()-cancel_at>8:(case/'cancel-srt').touch()
            if cancel_at is not None and time.monotonic()-cancel_at>20:raise TimeoutError('Cursor scoped cancellation cleanup bound expired')
            if ready and not cancelled and (case/'release').exists():
                (case/'release-srt').touch();released=True
            if cancelled and (home/'client-result.json').exists():(case/'cancel-srt').touch()
            events=home/'events.jsonl'
            rows=event_rows(events)
            for row in rows[count:]:
                relay_original_event(c,row,account,emit)
                event=row['event'];kind=event.get('type')
                if not c['validation_only'] and kind in ('assistant','tool_call','result'):
                    emit('model_activity',original_cli_event=kind+(':'+event['subtype'] if event.get('subtype') else ''),raw_event_file=str(events),
                         source_observed_monotonic=row['observed_monotonic'],source_observed_utc=row['observed_utc'],source_clock_domain=row['source_clock_domain'])
            count=len(rows)
            if time.monotonic()-last_beat>5:emit('heartbeat',phase='authoring' if released else 'starting');last_beat=time.monotonic()
            if c['outer_timeout_seconds'] is None and not released:
                if not ready and time.monotonic()-started>c['startup_timeout_seconds']:raise TimeoutError('Cursor bootstrap readiness bound expired')
                if ready_at is not None and time.monotonic()-ready_at>30:raise TimeoutError('Cursor prompt handoff bound expired')
            if c['outer_timeout_seconds'] is not None and time.monotonic()-started>c['outer_timeout_seconds']+40:raise TimeoutError('Cursor worker lifecycle bound expired')
            time.sleep(.05)
    except BaseException as exc:error={'type':type(exc).__name__,'message':str(exc)}
    finally:
        if process is not None and process.poll() is None:
            if home.is_dir():save(home/'stop-client.json',{'cancel':True})
            else:(case/'cancel-srt').touch()
            end=time.monotonic()+8
            while time.monotonic()<end and not (home/'client-result.json').exists():time.sleep(.05)
            (case/'cancel-srt').touch()
            try:process.wait(timeout=12)
            except subprocess.TimeoutExpired:process.terminate();process.wait(timeout=5)
        auth.unlink(missing_ok=True)
        runtime=read_json(case/'run-runtime.json') or {};client=read_json(home/'client-result.json') or {}
        if not runtime:
            error=error or {'type':'CoordinatorStartupFailure','message':sanitized((case/'run-coordinator.stderr.log').read_text(errors='replace')[-6000:] if (case/'run-coordinator.stderr.log').exists() else 'No runtime receipt',[])}
        rows=event_rows(home/'events.jsonl')
        for row in rows[count:]:
            relay_original_event(c,row,account,emit)
            event=row['event'];kind=event.get('type')
            if not c['validation_only'] and kind in ('assistant','tool_call','result'):
                emit('model_activity',original_cli_event=kind+(':'+event['subtype'] if event.get('subtype') else ''),raw_event_file=str(home/'events.jsonl'),source_observed_monotonic=row['observed_monotonic'],source_observed_utc=row['observed_utc'],source_clock_domain=row['source_clock_domain'])
        values=secret_values(json.loads(account));raw_absent=True
        for name in ('events.jsonl','client.stderr.log','hook-events.jsonl'):
            source=home/name
            if source.is_file():
                text=source.read_text(errors='replace');raw_absent=raw_absent and not any(value in text for value in values)
                (case/('sanitized-'+name)).write_text(text if c.get('formal_turn') and raw_absent else sanitized(text,values))
        completed=any(x['event'].get('type')=='result' and x['event'].get('subtype')=='success' and x['event'].get('is_error') is False for x in rows)
        fake=any(x['event'].get('passed') is True and 'reports' in x['event'] for x in rows)
        cleanup=runtime.get('cleanup_confirmed') is True and client.get('owned_group_cleanup_completed') is True
        result={'scope':'Synthetic Cursor lifecycle only' if c['validation_only'] else 'Original Cursor bounded authoring',
            'validation_only':c['validation_only'],'process_memory_boundary':'unverified','overall_credential_isolation_accepted':False,'debug_capture_enabled':False,'native_policy_gate_overridden':False,'original_model_label':next((row['event'].get('model') for row in rows if row['event'].get('type')=='system' and row['event'].get('subtype')=='init'),None),'known_private_values_absent_from_raw_logs':raw_absent,'pre_model_ready':ready,'shared_input_released':released,'cancelled':cancelled,
            'runtime':runtime,'client_result':client,'error':error,'cleanup_confirmed':cleanup,'temporary_account_removed':not auth.exists(),
            'turn_completed':completed,'synthetic_component_passed':fake,'source_clock_domain':c['source_clock_domain'],'wall_seconds':time.monotonic()-started,
            'passed':not error and raw_absent and cleanup and not auth.exists() and runtime.get('status')=='completed' and runtime.get('returncode')==0 and client.get('returncode')==0 and client.get('input_delivered') is True and client.get('io_threads_stopped') is True and (fake if c['validation_only'] else completed)}
        save(case/'backend-receipt.json',result);emit('terminal',receipt=result);del account
    return 0 if result['passed'] else 1

def export(c):
    case=Path(c['controller_root']);work=Path(c['work']);home=Path(c['srt_output'])/'private-home';files={};skipped=[];total=0
    sys.path.insert(0,c['public_code'])
    from agent_support import collect_outputs
    files,skipped,total=collect_outputs(c)
    session={'required':bool(c.get('formal_turn')),'available':False,'resumable':False}
    if c.get('formal_turn'):
        sys.path.insert(0,c['public_code'])
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_state import encoded_session
        try:
            state=encoded_session('cursor',c)
            files.update(state)
            session.update(available=bool(state),resumable=bool(state))
        except (OSError,ValueError,TypeError,KeyError) as error:
            session.update(error_type=type(error).__name__,reason='Native session state could not be preserved')
    evidence={'preflight.json':case/'preflight.json','backend-receipt.json':case/'backend-receipt.json','runtime-result.json':Path(c['srt_output'])/'result.json',
        'events.jsonl':case/'sanitized-events.jsonl','client.stderr.log':case/'sanitized-client.stderr.log','client-result.json':home/'client-result.json','hook-events.jsonl':case/'sanitized-hook-events.jsonl'}
    for name,path in evidence.items():
        if path.is_file():files['evidence/'+name]=base64.b64encode(path.read_bytes()).decode()
    print(json.dumps({'files':files,'skipped':skipped,'ordinary_export_bytes':total,'session_export':session}))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['preflight','run','export','release','cancel']);parser.add_argument('config');a=parser.parse_args();c=json.loads(Path(a.config).read_text())
    if a.phase in ('release','cancel'):(Path(c['controller_root'])/a.phase).touch();return 0
    if a.phase=='preflight':return preflight(c)
    if a.phase=='run':return run(c)
    export(c);return 0

if __name__=='__main__':raise SystemExit(main())
