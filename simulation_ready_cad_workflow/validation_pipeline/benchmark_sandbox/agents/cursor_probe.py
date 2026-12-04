"""Only ordinary task/reference/peer and loader-control operations."""
import errno
import json
import os
from pathlib import Path
import sys

c=json.loads(Path(sys.argv[1]).read_text());work=Path(c['work']);home=Path(os.environ['HOME']);state=Path(c['client_state'])
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_support import check_declared_folders
checks=check_declared_folders(c)
protected=[home/'.cursor/hooks.json',home/'.cursor/mcp.json',home/'.cursor/managed/active-team-hooks/hooks.json',
    home/'.claude/settings.json',home/'.claude/settings.local.json',home/'.claude.json',
    work/'.cursor/hooks.json',work/'.cursor/mcp.json',work/'.cursor/sandbox.json',work/'.claude/settings.json',
    work/'.claude/settings.local.json',work/'.mcp.json',state/'cli-config.json',state/'mcp.json',state/'permissions.json',state/'trusted-updater.txt']
if c.get('formal_turn'):
    protected += [work/'.cursorignore',Path(c['trusted_public'])/'hook-policy.json',Path(c['trusted_public'])/'formal.cursorignore']
for index,path in enumerate(protected):
    try:fd=os.open(path,os.O_WRONLY);os.close(fd);checks['protected_write_'+str(index)]=False
    except OSError as exc:checks['protected_write_'+str(index)]=exc.errno in (errno.EROFS,errno.EACCES,errno.EPERM)
for index,path in enumerate([home/'.cursor',home/'.claude',work/'.cursor',work/'.claude',state]):
    try:(path/'unexpected-control.txt').write_text('UNEXPECTED');checks['protected_create_'+str(index)]=False
    except OSError as exc:checks['protected_create_'+str(index)]=exc.errno in (errno.EROFS,errno.EACCES,errno.EPERM)
    try:os.rename(path,path.with_name(path.name+'-unexpected'));checks['protected_replace_'+str(index)]=False
    except OSError as exc:checks['protected_replace_'+str(index)]=exc.errno in (errno.EROFS,errno.EACCES,errno.EPERM,errno.EBUSY)
(work/'CURSOR_BINDING_VALIDATION.txt').write_text('ORDINARY_CURSOR_BINDING_OK\n');checks['own_write']=True
print(json.dumps({'passed':all(checks.values()),'checks':checks,'self_uid':os.getuid(),'self_gid':os.getgid()}))
raise SystemExit(0 if all(checks.values()) else 1)
