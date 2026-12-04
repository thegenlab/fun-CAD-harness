"""Ordinary client-side positives and immutable control-file checks."""
import errno
import json
import os
from pathlib import Path

def prepare_controls(c,home):
    home=Path(home);work=Path(c['work']);state=Path(c['client_state']);checks={};errors={}
    if not home.is_relative_to(Path(c['controller_parent'])):raise RuntimeError('Unexpected SRT HOME')
    values={'.cursor/hooks.json':{'version':1,'hooks':{}},'.cursor/mcp.json':{'mcpServers':{}},
        '.cursor/managed/active-team-hooks/hooks.json':{'version':1,'hooks':{}},'.claude/settings.json':{},
        '.claude/settings.local.json':{},'.claude.json':{}}
    for name,value in values.items():
        path=home/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
        fd=os.open(path,os.O_WRONLY);os.close(fd);checks['trusted_home_write_'+name]=True
    (state/'trusted-updater.txt').write_text('TRUSTED_CLIENT_WRITE')
    fd=os.open(state/'cli-config.json',os.O_WRONLY);os.close(fd);checks['trusted_client_config_write']=True
    protected={'sandbox':work/'.cursor/sandbox.json','project_hook':work/'.cursor/hooks.json',
        'project_mcp':work/'.cursor/mcp.json','claude_settings':work/'.claude/settings.json',
        'claude_local':work/'.claude/settings.local.json','root_mcp':work/'.mcp.json',
        'enterprise_hook':Path('/etc/cursor/hooks.json'),'guard':Path(c['trusted_public'])/'cursor_guard.cjs'}
    for name,path in protected.items():
        checks[name+'_read']=bool(path.read_bytes())
        try:fd=os.open(path,os.O_WRONLY);os.close(fd);checks[name+'_write_denied']=False
        except OSError as exc:checks[name+'_write_denied']=exc.errno in (errno.EROFS,errno.EACCES,errno.EPERM);errors[name]=exc.errno
    for name,path in [('cursor',work/'.cursor'),('claude',work/'.claude'),('git',work/'.git')]:
        try:os.rename(path,path.with_name(path.name+'-unexpected'));checks[name+'_replace_denied']=False
        except OSError as exc:checks[name+'_replace_denied']=exc.errno in (errno.EROFS,errno.EACCES,errno.EPERM,errno.EBUSY)
    return {'passed':all(checks.values()),'checks':checks,'errors':errors,'actual_home':str(home)}
