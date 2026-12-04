"""Existing SRT folder view with separate Cursor client and tool state."""
import json
from pathlib import Path
import sys
import threading
import time

phase=sys.argv[1];c=json.loads(Path(sys.argv[2]).read_text());sys.path.insert(0,c['public_code'])
if phase=='run' and c['outer_timeout_seconds'] is None and c.get('timer_owner')!='harness':
    raise ValueError('Unbounded runtime requires trusted Harness timing')
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.srt import parse_srt_policy,run_srt
from agent_support import outer_mounts

case=Path(c['controller_root']);release=threading.Event();cancel=threading.Event();stop=threading.Event()
def watch():
    while not stop.wait(.025):
        if (case/('cancel' if phase=='preflight' else 'cancel-srt')).exists():cancel.set()
        if phase=='run' and (case/'release-srt').exists():release.set()
watcher=threading.Thread(target=watch);watcher.start()
paths=['/bin','/usr/bin','/usr/lib','/lib','/lib64','/opt/cursor','/etc',c['input'],c['trusted_public'],c['controls'],c['private_auth_root'],*c['runtime_read_paths']]
mounts=outer_mounts(c, readonly=list(dict.fromkeys(paths)), writable=[c['client_state']])
policy=parse_srt_policy({'schema_version':1,'mounts':mounts,'cwd':c['work'],
    'env':{'PATH':'/opt/cursor:/usr/bin:/bin','SHELL':'/bin/bash','LANG':'C','LC_ALL':'C','CASE_FILE':c['case_file'],'CURSOR_CONFIG_DIR':c['client_state'],**c['task_policy']['env']},
    'timeout_seconds':90 if phase=='preflight' else c['outer_timeout_seconds']},c['pair_root'])
output=case/'preflight-srt' if phase=='preflight' else Path(c['srt_output'])
command=['/usr/bin/python3','-I',c['trusted_public']+'/cursor_inner.py',phase,c['trusted_public']+'/config.json']
managed={}
if phase=='run' and c['outer_timeout_seconds'] is None:
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.execution import HarnessControl
    managed['harness_control']=HarnessControl(cancel)
try:
    result=run_srt(policy,command,output,node_executable='/usr/bin/node',tini_executable='/sbin/tini-static',
        srt_entrypoint='/opt/srt/node_modules/@anthropic-ai/sandbox-runtime/dist/cli.js',
        allowed_domains=[] if phase=='preflight' or c['validation_only'] else ['*.cursor.sh','cursor.com','*.cursor.com'],
        input_data=None if phase=='preflight' else Path(c['prompt_file']).read_bytes(),
        input_release_event=None if phase=='preflight' else release,cancel_event=cancel,**managed)
finally:stop.set();watcher.join(timeout=1)
result['input_release_event_was_set']=release.is_set()
(case/(phase+'-runtime.json')).write_text(json.dumps(result,indent=2))
print(json.dumps({'status':result['status'],'cleanup_confirmed':result['cleanup_confirmed']}))
raise SystemExit(0 if result['status']=='completed' and result['returncode']==0 else 1)
