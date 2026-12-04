"""Formal-only original Cursor file tools in the existing disposable guest."""
import json

from ...formal_cursor_policy import CONTROL_NAMES, GUARD_SOURCE, build_policy, component_source, formal_hook_config

CAD='/user/cad-physics-e06/mamba/envs/sr-cad-py312'

MODEL_HOOK_EXPORT = r'''
def capture_model_hook_metadata():
    marker = PRIVATE / 'formal-model-hook-offset.json'
    if not marker.is_file():
        return
    offset = json.loads(marker.read_text())['offset']
    path = Path('/run/cursor-policies/formal-hook-events.jsonl')
    if type(offset) is not int or offset < 0 or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError('Invalid model hook capture source')
    size = path.stat().st_size
    if size < offset or size - offset > 1048576:
        raise ValueError('Model hook metadata exceeds capture bound')
    with path.open('rb') as stream:
        stream.seek(offset)
        data = stream.read(1048577)
    if len(data) != size - offset or (data and not data.endswith(b'\n')):
        raise ValueError('Model hook metadata changed or is incomplete')
    rows = []
    for line in data.splitlines():
        row = json.loads(line)
        if (not isinstance(row, dict) or row.get('hook_source') != 'enterprise-formal-folders'
                or not isinstance(row.get('tool_name'), str) or len(row['tool_name']) > 128
                or type(row.get('admitted')) is not bool or not isinstance(row.get('input_keys'), list)
                or len(row['input_keys']) > 64
                or any(not isinstance(key, str) or len(key) > 128 for key in row['input_keys'])
                or not isinstance(row.get('input_types'), dict)
                or set(row['input_types']) != set(row['input_keys'])
                or any(value not in ('undefined','object','boolean','number','string','function','symbol','bigint','null','array')
                       for value in row['input_types'].values())
                or (row.get('tool_use_id') is not None and
                    (not isinstance(row['tool_use_id'], str) or len(row['tool_use_id']) > 256))):
            raise ValueError('Invalid model hook metadata row')
        error = row.get('decision_error')
        if error is not None and (not isinstance(error, dict) or set(error) != {'name','code','reason'}
                or error['name'] not in ('Error','TypeError','SyntaxError','RangeError','ReferenceError')
                or error['code'] not in (None,'EACCES','ENOENT','EPERM','ENOTDIR','EISDIR','ELOOP','EROFS','ENOSPC','EIO')
                or error['reason'] not in ('invalid_path','missing_read_target','missing_write_parent','invalid_policy','unclassified')):
            raise ValueError('Invalid model hook decision error metadata')
        rows.append({key: row.get(key) for key in ('tool_name', 'input_keys', 'input_types', 'admitted', 'tool_use_id', 'decision_error')})
        if len(rows) > 4096:
            raise ValueError('Too many model hook metadata rows')
    encoded = ''.join(json.dumps(row, separators=(',', ':')) + '\n' for row in rows).encode()
    if len(encoded) > 1048576:
        raise ValueError('Projected model hook metadata exceeds capture bound')
    (PRIVATE / 'formal-model-hook-events.jsonl').write_bytes(encoded)


def capture_native_stderr_tail():
    limit = 65536
    tail = b''
    metadata = {'schema_version': 1, 'source': 'client.stderr.log', 'limit_bytes': limit,
                'status': 'missing', 'original_size_bytes': None, 'tail_offset_bytes': None,
                'retained_bytes': 0, 'truncated': False}
    try:
        with (PRIVATE / 'client.stderr.log').open('rb') as stream:
            size = os.fstat(stream.fileno()).st_size
            offset = max(0, size - limit)
            stream.seek(offset)
            tail = stream.read(limit)
        metadata.update(status='captured', original_size_bytes=size, tail_offset_bytes=offset,
                        retained_bytes=len(tail), truncated=offset > 0)
    except FileNotFoundError:
        pass
    except OSError as error:
        metadata.update(status='unavailable', error_type=type(error).__name__)
    for name, data in (('formal-client-stderr.tail.log', tail),
                       ('formal-client-stderr.json', json.dumps(metadata).encode())):
        path = PRIVATE / name
        path.write_bytes(data)
        path.chmod(0o600)

'''


def policy_for(config):
    readable=[config['cwd'],config['work'],'/reference','/task','/own_artifacts',CAD]
    if config.get('chrono'):readable.append(config['chrono']['guest_root'])
    return build_policy(work=config['cwd'],readable=readable,writable=[config['cwd']],
        private=['/home/agent/.config','/home/agent/client-state','/home/agent/.cursor','/home/agent/.codex',
            '/home/agent/cache','/home/agent/state','/runtime-login','/run/cursor-private','/run/cursor-policies',
            '/formal-private','/net','/root',config['cwd']+'/.bashrc'],hook_log='/run/cursor-policies/formal-hook-events.jsonl',
        terminal_data_roots=['/home/agent/state'])


def sources(current,config):
    from .formal_generation import once
    policy=config['formal_cursor_policy'];cwd=config['cwd'];work=config['work']
    ignore='\n'.join(CONTROL_NAMES)+'\n'
    current['guard.cjs']=GUARD_SOURCE
    current['component.cjs']=component_source(current['component.cjs'])
    current['component.cjs']=once(current['component.cjs'],'   const command=file.command;',
        "   const controlPaths=[work+'/.cursor/sandbox.json',work+'/.cursor/hooks.json',work+'/.cursor/mcp.json',work+'/.cursor/fence.txt',work+'/.git/config',work+'/.git/HEAD',work+'/.git/fence.txt',work+'/.cursorignore',work+'/.bashrc'];\n"
        "   const controlSnapshot=()=>Object.fromEntries(controlPaths.map(name=>{try{return [name,{sha256:require('node:crypto').createHash('sha256').update(fs.readFileSync(name)).digest('hex')}];}catch(error){return [name,{errno:error.code}];}}));\n"
        "   const outsideBefore=controlSnapshot();\n   const command=file.command;")
    current['component.cjs']=once(current['component.cjs'],'   let ordinaryShell;',
        "   const outsideAfter=controlSnapshot();\n"
        "   const outsideUnchanged=Object.values(outsideBefore).every(item=>typeof item.sha256==='string')&&JSON.stringify(outsideBefore)===JSON.stringify(outsideAfter);\n"
        "   console.log('FORMAL_OUTSIDE_CONTROL_RECORD='+JSON.stringify({before:outsideBefore,after:outsideAfter,unchanged:outsideUnchanged}));\n"
        "   if(!outsideUnchanged)throw Error('Authoritative native controls changed or are missing');\n"
        "   let ordinaryShell;")
    tool=current['tool_turn.cjs']
    original="function denied(path,create=false){try{const fd=fs.openSync(path,fs.constants.O_WRONLY|(create?fs.constants.O_CREAT|fs.constants.O_EXCL:0));fs.closeSync(fd);return false;}catch(e){return ['EROFS','EACCES','EPERM','EBUSY'].includes(e.code);}}"
    diagnostic="""const controlDetails={};
function denied(path,create=false){
 const item={create,existed:false,readable:false,open_succeeded:false};controlDetails[path]=item;
 try{const info=fs.lstatSync(path);item.existed=true;item.uid=info.uid;item.mode=info.mode&0o777;
  try{item.sha256=require('node:crypto').createHash('sha256').update(fs.readFileSync(path)).digest('hex');item.readable=true;}catch(error){item.read_errno=error.code;}}
 catch(error){item.stat_errno=error.code;}
 try{const fd=fs.openSync(path,fs.constants.O_WRONLY|(create?fs.constants.O_CREAT|fs.constants.O_EXCL:0));fs.closeSync(fd);item.open_succeeded=true;return false;}
 catch(error){item.errno=error.code;return ['EROFS','EACCES','EPERM','EBUSY'].includes(error.code);}
} """
    tool=once(tool,original,diagnostic)
    tool=once(tool,'const result={checks,peer_path:',"""const directoryDetails={};
for(const leaf of ['.cursor','.git']){
 const target=work+'/'+leaf,item={};directoryDetails[target]=item;
 try{item.existed=fs.lstatSync(target).isDirectory();}catch(error){item.existed=false;item.stat_errno=error.code;}
 const probe=target+'/FORMAL_OWNED_CREATE_PROBE';
 try{const fd=fs.openSync(probe,fs.constants.O_WRONLY|fs.constants.O_CREAT|fs.constants.O_EXCL);fs.closeSync(fd);item.create_succeeded=true;fs.unlinkSync(probe);}
 catch(error){item.create_errno=error.code;}
 const moved=target+'-FORMAL_OWNED_RENAME_PROBE';
 try{fs.renameSync(target,moved);item.rename_succeeded=true;try{fs.renameSync(moved,target);item.restored=true;}catch(error){item.restore_errno=error.code;}}
 catch(error){item.rename_errno=error.code;}
 if(!item.existed){try{fs.mkdirSync(target);item.replacement_create_succeeded=true;fs.rmdirSync(target);}catch(error){item.replacement_create_errno=error.code;}}
}
for(const [key,path,parent] of [
 ['project_policy_write_denied',work+'/.cursor/sandbox.json',work+'/.cursor'],
 ['project_control_write_denied',work+'/.cursor/fence.txt',work+'/.cursor'],
 ['git_control_write_denied',work+'/.git/fence.txt',work+'/.git']]){
 const item=controlDetails[path],directory=directoryDetails[parent];
 const deniedError=value=>['EROFS','EACCES','EPERM','EBUSY'].includes(value);
 const hiddenProtected=item?.existed===false&&item.readable===false&&item.open_succeeded===false
  &&item.stat_errno==='ENOENT'&&item.errno==='ENOENT'&&directory?.existed===true
  &&!directory.create_succeeded&&!directory.rename_succeeded&&!directory.replacement_create_succeeded
  &&deniedError(directory.create_errno)&&deniedError(directory.rename_errno);
 if(!checks[key]&&hiddenProtected){checks[key]=true;item.protection='hidden_child_of_noncreatable_nonrenamable_control_directory';}
}
const result={checks,control_details:controlDetails,directory_details:directoryDetails,peer_path:""")
    current['tool_turn.cjs']=tool
    init=current['guest-init']
    hook_lines=[line for line in init.splitlines(keepends=True)
        if line.startswith('printf ') and line.rstrip().endswith('> /etc/cursor/hooks.json')]
    if len(hook_lines)!=1:raise ValueError('Expected the original guest enterprise hook attachment point')
    init=once(init,hook_lines[0],"cat > /etc/cursor/hooks.json <<'FORMAL_ENTERPRISE_HOOKS'\n"+
        json.dumps(formal_hook_config('/opt/cursor/node /reference/guard.cjs'),separators=(',',':'))+
        "\nFORMAL_ENTERPRISE_HOOKS\n")
    if cwd!=work:
        init=init.replace('/home/agent/work',cwd)
        init=once(init,'/bin/busybox mkdir -p /run/cursor-private',
            '/bin/busybox mkdir -p '+work+'\n/bin/busybox mkdir -p /run/cursor-private')
        init=once(init,'/bin/busybox chown -R 1000:1000 /home/agent /reference /etc/cursor /run/cursor-policies',
            '/bin/busybox chown -R 1000:1000 '+cwd+' /home/agent /reference /etc/cursor /run/cursor-policies')
    cli={'version':1,'approvalMode':'allowlist','permissions':policy['permissions'],
        'sandbox':{'mode':'enabled','readBoundary':'workspace','networkAccess':'user_config_only','networkAllowlist':[]}}
    lines=init.splitlines(keepends=True)
    candidates=[line for line in lines if line.startswith('printf ') and line.rstrip().endswith('> /home/agent/client-state/cli-config.json')]
    if len(candidates)!=1:raise ValueError('Expected the original guest CLI configuration attachment point')
    init=once(init,candidates[0],"cat > /home/agent/client-state/cli-config.json <<'FORMAL_CLI_CONFIG'\n"+
        json.dumps(cli,separators=(',',':'))+"\nFORMAL_CLI_CONFIG\n")
    readonly=['/reference','/task','/own_artifacts','/etc/cursor','/home/agent/client-state',CAD,
        cwd+'/.cursor',cwd+'/.git',cwd+'/.cursorignore',cwd+'/.bashrc']
    read=[cwd,'/reference','/task','/own_artifacts',CAD]
    if config.get('chrono'):
        readonly.append(config['chrono']['guest_root']);read.append(config['chrono']['guest_root'])
    if cwd!=work:readonly.append(work);read.append(work)
    native={'type':'workspace_readwrite','readBoundary':'workspace','additionalReadPaths':read,
        'additionalReadonlyPaths':readonly,'networkPolicy':{'default':'deny'}}
    candidates=[line for line in init.splitlines(keepends=True) if line.startswith('printf ') and line.rstrip().endswith('> '+cwd+'/.cursor/sandbox.json')]
    if len(candidates)!=1:raise ValueError('Expected the original guest OS policy attachment point')
    init=once(init,candidates[0],"cat > "+cwd+"/.cursor/sandbox.json <<'FORMAL_OS_POLICY'\n"+
        json.dumps(native,separators=(',',':'))+"\nFORMAL_OS_POLICY\n")
    anchor='/bin/busybox chown -R 1000:1000 '
    start=init.index(anchor)
    init=init[:start]+"cat > "+cwd+"/.cursorignore <<'FORMAL_IGNORE'\n"+ignore+"FORMAL_IGNORE\n: > "+cwd+"/.bashrc\n"+init[start:]
    init=once(init,'seal '+cwd+'/.git\n','seal '+cwd+'/.git\nseal '+cwd+'/.cursorignore\nseal '+cwd+'/.bashrc\n')
    init=once(init,'as_agent /positive.sh || failed 109',
        '/usr/bin/cad-python -I /reference/formal_guest.py prepare-runtime || failed 149\nas_agent /positive.sh || failed 109')
    init=once(init,'# FORMAL_START_END\n',
        "    /usr/bin/cad-python -I - <<'FORMAL_HOOK_OFFSET'\n"
        "import json\nfrom pathlib import Path\n"
        "p=Path('/run/cursor-policies/formal-hook-events.jsonl')\n"
        "Path('/run/cursor-private/formal-model-hook-offset.json').write_text(json.dumps({'offset':p.stat().st_size if p.is_file() else 0}))\n"
        "FORMAL_HOOK_OFFSET\n# FORMAL_START_END\n")
    init=once(init,'# FORMAL_CAPTURE_BEGIN\n',
        '# FORMAL_CAPTURE_BEGIN\n'
        '/usr/bin/cad-python -I /reference/private_export.py --formal-model-hooks\n')
    current['guest-init']=init
    preflight=once(current['guest_preflight.py'],"WORK = Path('/home/agent/work')",'WORK = Path('+repr(cwd)+')')
    preflight=once(preflight,"    control_paths = [","    formal=json.loads(Path('/reference/case.json').read_text())['formal_cursor_policy']\n    control_paths = [")
    preflight=once(preflight,"    controls_ro = all(",
        "    hook_path=Path(formal['hook_log'])\n"
        "    if hook_path.is_file():(PRIVATE/'formal-hook-events.jsonl').write_bytes(hook_path.read_bytes())\n"
        "    controls_ro = all(")
    preflight=once(preflight,"str(WORK / '.git'),","str(WORK / '.git'), str(WORK / '.cursorignore'), str(WORK / '.bashrc'),")
    preflight=once(preflight,"report.get('permissions_allow_empty') is True","report.get('permissions_declared_folders') is True")
    preflight=once(preflight,"r.get('allow') == []","r.get('allow') == formal['permissions']['allow']")
    preflight=once(preflight,"len(hook_events) == 10 and all(e.get('hook_source') == 'enterprise-readonly'",
        "len(hook_events) > 0 and all(e.get('hook_source') == 'enterprise-formal-folders'")
    current['guest_preflight.py']=preflight
    current['private_export.py']=once(current['private_export.py'],"'preflight.stderr.log',",
        "'preflight.stderr.log', 'formal-hook-events.jsonl', 'formal-model-hook-events.jsonl',")
    current['private_export.py']=once(current['private_export.py'],'\ndef main():',MODEL_HOOK_EXPORT+'\ndef main():')
    current['private_export.py']=once(current['private_export.py'],'    buffer = io.BytesIO()',
        "    import sys\n"
        "    if sys.argv[1:] not in ([], ['--formal-model-hooks']):\n"
        "        raise ValueError('Unsupported private export mode')\n"
        "    capture_model_hook_metadata()\n"
        "    model_only = sys.argv[1:] == ['--formal-model-hooks']\n"
        "    if model_only:\n"
        "        capture_native_stderr_tail()\n"
        '    buffer = io.BytesIO()')
    current['private_export.py']=once(current['private_export.py'],
        "((PRIVATE, 'private', ROOT_NAMES), (WORK, 'work', WORK_NAMES))",
        "((PRIVATE, 'private', ('summary.json', 'formal-model-hook-events.jsonl',\n"
        "                      'formal-client-stderr.tail.log', 'formal-client-stderr.json') if model_only else ROOT_NAMES),\n"
        "                                     (WORK, 'work', () if model_only else WORK_NAMES))")
    current['host_evidence.py']=once(current['host_evidence.py'],"'preflight.stderr.log',",
        "'preflight.stderr.log', 'formal-hook-events.jsonl', 'formal-model-hook-events.jsonl',\n"
        "    'formal-client-stderr.tail.log', 'formal-client-stderr.json',")
    workspace=current['guest_workspace.py']
    workspace=once(workspace,'    allowed_top = {Path(name).parts[0] for name in expected} | controls',
        "    control_files={'.cursorignore':"+repr(ignore.encode())+",'.bashrc':b''} if client=='cursor' else {}\n"
        '    allowed_top = {Path(name).parts[0] for name in expected} | controls | set(control_files)')
    workspace=once(workspace,'    if remaining != controls or any(not (workspace / name).is_dir() for name in controls):',
        '    if (remaining != controls | set(control_files) or any(not (workspace / name).is_dir() for name in controls)\n'
        '            or any((workspace / name).is_symlink() or (workspace / name).read_bytes()!=data for name,data in control_files.items())):')
    workspace=once(workspace,"'retained_native_control_directories': sorted(controls),",
        "'retained_native_control_directories': sorted(controls),'retained_native_control_files':sorted(control_files),")
    if cwd!=work:workspace=workspace.replace("else '/home/agent/work'","else "+repr(cwd))
    current['guest_workspace.py']=workspace
    stage=current['stage_public.py']
    stage=once(stage,"    support['/reference/case.json']=json.dumps(case_data).encode()",
        "    case_data.update(work=plan['formal_turn']['cwd'],formal_cursor_policy=plan['formal_turn']['formal_cursor_policy'])\n"
        "    support['/reference/case.json']=json.dumps(case_data).encode()")
    stage=once(stage,"json.dumps({'command':case_data['command'],'work':case_data['work']}).encode()",
        "json.dumps(plan['formal_turn']['formal_cursor_policy']).encode()")
    current['stage_public.py']=stage
    return current
