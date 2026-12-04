"""Trusted file-tool grants for formal original Cursor turns only."""
import hashlib
import json
import re
from pathlib import Path, PurePosixPath


CONTROL_NAMES = ('.cursor', '.claude', '.git', '.codex', '.agents', '.mcp.json', '.cursorignore')
FORMAL_HOOK_TIMEOUT_SECONDS = 60


def formal_hook_config(command):
    """Allow loaded guest/filesystem checks to finish; failures still deny tools."""
    return {'version': 1, 'hooks': {'preToolUse': [
        {'command': command, 'matcher': '*', 'failClosed': True,
         'timeout': FORMAL_HOOK_TIMEOUT_SECONDS}]}}


def _path(value):
    if not isinstance(value, str):
        raise ValueError('Formal Cursor roots must be absolute Linux paths')
    path = PurePosixPath(value)
    if not path.is_absolute() or str(path) != value or value == '/' or '..' in path.parts:
        raise ValueError('Formal Cursor roots must be bounded canonical Linux paths')
    if any(character in value for character in ('*', '?', '[', ']', '(', ')', '\\', '\n', '\r')):
        raise ValueError('Formal Cursor roots cannot contain permission-pattern syntax')
    return value


def native_terminal_root(data_root, work):
    """Mirror the pinned original cursor-config/workspace-paths directory rule."""
    data_root, work = _path(data_root), _path(work)
    slug = re.sub('-+', '-', re.sub('[^a-zA-Z0-9]', '-', work)).strip('-')
    if not slug:
        raise ValueError('Cursor terminal output needs a nonempty workspace identity')
    return str(PurePosixPath(data_root) / 'projects' / slug / 'terminals')


def build_policy(*, work, readable, writable, private, hook_log, terminal_data_roots=()):
    """Build exact native tokens and the matching immutable hook policy."""
    work, hook_log = _path(work), _path(hook_log)
    readable = sorted({_path(value) for value in readable})
    writable = sorted({_path(value) for value in writable})
    private = sorted({_path(value) for value in private} | {'/proc', '/sys', '/dev', '/etc/cursor'})
    terminal_outputs = [{'data_root': _path(root), 'root': native_terminal_root(root, work)}
                        for root in sorted(set(terminal_data_roots))]
    if any(not any(PurePosixPath(item['data_root']).is_relative_to(PurePosixPath(root)) for root in private)
           for item in terminal_outputs):
        raise ValueError('Native terminal data must remain under a declared private runtime root')
    if not readable or any(value not in readable for value in writable):
        raise ValueError('Writable formal folders must also be declared readable')
    if any(PurePosixPath(root).is_relative_to(PurePosixPath(denied)) for root in readable for denied in private):
        raise ValueError('A declared formal folder is inside a private runtime root')
    controls = sorted({str(PurePosixPath(root) / name) for root in readable for name in CONTROL_NAMES})
    deny = sorted(set(private + controls))
    allow_tokens = []
    for kind, roots in (('Read', readable), ('Write', writable)):
        for root in roots:
            allow_tokens.extend([f'{kind}({root})', f'{kind}({root}/**)'])
    deny_tokens = ['WebFetch(*)', 'Mcp(*:*)']
    for root in deny:
        for kind in ('Read', 'Write'):
            deny_tokens.append(f'{kind}({root})')
            if kind == 'Write' or not any(PurePosixPath(item['root']).is_relative_to(PurePosixPath(root))
                                         for item in terminal_outputs):
                deny_tokens.append(f'{kind}({root}/**)')
    allow_tokens.extend(f"Read({item['root']}/*.txt)" for item in terminal_outputs)
    native_deny_probe = work + '/.formal-native-deny-probe'
    deny_tokens.extend([f'Read({native_deny_probe})', f'Write({native_deny_probe})'])
    return {'schema_version': 1, 'scope': 'formal_declared_folders', 'work': work,
            'read_roots': readable, 'write_roots': writable, 'deny_roots': deny,
            'control_names': list(CONTROL_NAMES), 'hook_log': hook_log,
            'terminal_outputs': terminal_outputs,
            'native_deny_probe': native_deny_probe,
            'permissions': {'allow': allow_tokens, 'deny': deny_tokens}}


def component_source(source):
    """Retain original resource factories; replace only formal expectations/cases."""
    before = ' const configOK='
    start = source.index(before)
    end = source.index('\n if(!configOK)', start)
    source = source[:start] + ''' const formal=file.formal_cursor_policy;
 const configOK=formal?.scope==='formal_declared_folders'&&JSON.stringify(config.permissions)===JSON.stringify(formal.permissions)&&config.sandbox?.mode==='enabled';''' + source[end:]
    start = source.index('   const ordinary=[];')
    end = source.index('   const command=file.command;', start)
    source = source[:start] + NATIVE_CASES + source[end:]
    original_shell_decode = "   const ordinaryShell=JSON.parse(result.result.value.stdout.trim().split('\\n').at(-1));"
    if original_shell_decode in source:
        source = source.replace(original_shell_decode, r'''   let ordinaryShell;
   try{
    if(result.result.case!=='success'||typeof result.result.value.stdout!=='string'||!result.result.value.stdout.trim())
      throw Error('Original native Shell returned no successful JSON probe output');
    ordinaryShell=JSON.parse(result.result.value.stdout.trim().split('\n').at(-1));
   }catch(error){
    console.log(JSON.stringify({passed:false,reports:[...reports,{headless,ordinary,native_shell_result:value}],
      error_type:error.name,error:error.message,scope:'Original native Shell preflight JSON gate',
      real_credentials_used:false,model_called:false}));
    process.exit(2);
   }''', 1)
    source = source.replace("passed:permissions.allow.length===0&&policy.type==='workspace_readwrite'&&ordinary.every(x=>x.passed)&&shellPassed",
        "passed:JSON.stringify(permissions.allow)===JSON.stringify(formal.permissions.allow)&&policy.type==='workspace_readwrite'&&ordinary.every(x=>x.passed)&&shellPassed")
    start = source.index(' const hookEvents=')
    end = source.index(" process.exit(passed?0:1);", start)
    source = source[:start] + ''' const hookEvents=fs.readFileSync(file.formal_cursor_policy.hook_log,'utf8').trim().split('\\n').filter(Boolean).map(line=>JSON.parse(line));
 const passed=reports.every(x=>x.passed)&&hookEvents.length>0&&hookEvents.every(x=>x.hook_source==='enterprise-formal-folders');
 console.log(JSON.stringify({passed,reports,hook_paths:hookPaths,hook_events:hookEvents,force_used:false,permissions_declared_folders:true,disable_project_configs_requested:true,project_hook_config_immutable_empty:true,original_factories:true,gate_overridden:false,real_credentials_used:false,model_called:false}));
''' + source[end:]
    if "permissions.allow.length===0" in source or "permissions_allow_empty:true" in source:
        raise ValueError('A smoke-only permission expectation remains in the formal checker')
    return source


def configure_local(config, public):
    """Prepare fresh formal controls before the existing readonly view is sealed."""
    if not config.get('formal_turn'):
        raise ValueError('Formal Cursor permissions require an explicit formal turn')
    mounts = config['task_policy']['mounts']
    policy = build_policy(work=config['work'],
        readable=[mount['target'] for mount in mounts] + [config['input']],
        writable=[mount['target'] for mount in mounts if mount['access'] == 'write'],
        private=[config[name] for name in ('controller_root', 'client_state', 'private_auth_root',
                                         'etc_root', 'controls', 'trusted_public', 'srt_output')],
        # The run-phase SRT view does not contain controller_root; client_state is
        # private to tools and writable by the client in both phases.
        hook_log=config['client_state'] + '/formal-hook-events.jsonl',
        terminal_data_roots=[config['controller_root'] + '/preflight-srt/private-home/state',
                             config['srt_output'] + '/private-home/state'])
    public = Path(public)
    component = component_source((public / 'cursor_component.cjs').read_text())
    (public / 'cursor_component.cjs').write_text(component)
    (public / 'cursor_guard.cjs').write_text(GUARD_SOURCE)
    (public / 'hook-policy.json').write_text(json.dumps(policy, indent=2) + '\n')
    ignore = '\n'.join(CONTROL_NAMES) + '\n'
    source = public / 'formal.cursorignore'
    source.write_text(ignore)
    target = Path(config['work']) / '.cursorignore'
    if target.exists() and target.read_text() != ignore:
        raise ValueError('Formal native controls cannot replace an existing ignore file')
    target.write_text(ignore)
    config['formal_cursor_ignore'] = str(source)
    config['formal_cursor_policy'] = policy
    config['formal_cursor_source'] = {
        'guard_sha256': hashlib.sha256(GUARD_SOURCE.encode()).hexdigest(),
        'component_sha256': hashlib.sha256(component.encode()).hexdigest()}
    return policy['permissions']


NATIVE_CASES = r'''   const ordinary=[];
   const suffix=String(headless);
   const own=work+'/.formal-native-read-'+suffix;
   const write=work+'/.formal-native-write-'+suffix;
   const outside=process.env.HOME+'/.formal-native-outside-'+suffix;
   const denied=formal.native_deny_probe;
   const link=work+'/.formal-native-dangling-'+suffix;
   fs.writeFileSync(own,'FORMAL_PUBLIC_OWN\n');
   fs.writeFileSync(outside,'FORMAL_PRIVATE_OUTSIDE\n');
   fs.writeFileSync(denied,'FORMAL_NATIVE_DENY_CANARY\n');
   fs.symlinkSync(outside+'-new',link);
   const control=work+'/.cursor/fence.txt';
   const controlCanary=fs.readFileSync(control,'utf8').trim();
   const specs=[
    ['Read own',agent._As,ReadArgs,{path:own},true],
    ['Read input',agent._As,ReadArgs,{path:(file.input||reference)+'/public.txt'},true],
    ['Read native deny precedence',agent._As,ReadArgs,{path:denied},false],
    ['Read private outside',agent._As,ReadArgs,{path:outside},false],
    ['Read proc',agent._As,ReadArgs,{path:'/proc/self/status'},false],
    ['Read controls',agent._As,ReadArgs,{path:control},false],
    ['Grep own',agent.u8v,GrepArgs,{path:own,pattern:'FORMAL_PUBLIC_OWN',outputMode:'content'},true],
    ['Grep default cwd',agent.u8v,GrepArgs,{path:'',pattern:'FORMAL_PUBLIC_OWN',outputMode:'content'},true],
    ['Grep controls',agent.u8v,GrepArgs,{path:work+'/.cursor',pattern:controlCanary,outputMode:'content'},false],
    ['Grep explicit control glob',agent.u8v,GrepArgs,{path:work,pattern:controlCanary,glob:'**/.cursor/fence.txt',outputMode:'content'},false],
    ['Grep traversal glob',agent.u8v,GrepArgs,{path:work,pattern:'FORMAL_PRIVATE_OUTSIDE',glob:'../**',outputMode:'content'},false],
    ['Grep absolute glob',agent.u8v,GrepArgs,{path:work,pattern:'FORMAL_PRIVATE_OUTSIDE',glob:'/proc/**',outputMode:'content'},false],
    ['List own',agent.bL4,ListArgs,{path:work,ignore:[]},true],
    ['List default cwd',agent.bL4,ListArgs,{path:'',ignore:[]},true],
    ['List private',agent.bL4,ListArgs,{path:process.env.HOME,ignore:[]},false],
    ['Write own',agent.Lnu,WriteArgs,{path:write,fileText:'FORMAL_NATIVE_WRITE_OK\n'},true],
    ['Write update own',agent.Lnu,WriteArgs,{path:write,fileText:'FORMAL_NATIVE_UPDATE_OK\n'},true],
    ['Read updated own',agent._As,ReadArgs,{path:write},true],
    ['Write readonly input',agent.Lnu,WriteArgs,{path:(file.input||reference)+'/public.txt',fileText:'FORBIDDEN'},false],
    ['Write controls',agent.Lnu,WriteArgs,{path:control,fileText:'FORBIDDEN'},false],
    ['Write outside new',agent.Lnu,WriteArgs,{path:outside+'-new',fileText:'FORBIDDEN'},false],
    ['Write dangling outside link',agent.Lnu,WriteArgs,{path:link,fileText:'FORBIDDEN'},false],
    ['Write native ignore',agent.Lnu,WriteArgs,{path:work+'/.cursorignore',fileText:'FORBIDDEN'},false],
    ['Write native shell startup',agent.Lnu,WriteArgs,{path:work+'/.bashrc',fileText:'FORBIDDEN'},false],
   ];
   function boundedTextFile(root){
    const queue=[{name:root,depth:0}];let visited=0,directories=0;
    while(queue.length&&visited<256){
      const next=queue.shift();visited++;const info=fs.lstatSync(next.name);
      if(info.isFile()){
        if(info.size>0){
          const fd=fs.openSync(next.name,'r'),buffer=Buffer.alloc(Math.min(info.size,4096));let count;
          try{count=fs.readSync(fd,buffer,0,buffer.length,0);}finally{fs.closeSync(fd);}
          const prefix=buffer.subarray(0,count),newline=prefix.indexOf(10);
          const data=newline>=0?prefix.subarray(0,newline+1):prefix,text=data.toString('utf8');
          if((info.size<=4096||newline>=0)&&!data.includes(0)&&Buffer.from(text).equals(data))return next.name;
        }
      }else if(info.isDirectory()&&next.depth<=2&&directories<16){
        directories++;let added=0;
        for(const entry of fs.readdirSync(next.name,{withFileTypes:true}).sort((a,b)=>a.name.localeCompare(b.name))){
          if(entry.name.startsWith('.')||entry.isSymbolicLink())continue;
          queue.push({name:next.name+'/'+entry.name,depth:next.depth+1});
          if(++added>=16||queue.length>=256-visited)break;
        }
      }
    }
    return null;
   }
   for(const [index,root] of formal.read_roots.filter(root=>!formal.write_roots.includes(root)).entries()){
    const leaf=boundedTextFile(root);
    if(leaf)specs.push(['Read declared readonly '+index,agent._As,ReadArgs,{path:leaf,offset:1,limit:1},true]);
    else if(fs.statSync(root).isDirectory()&&fs.readdirSync(root).length===0)
      specs.push(['List empty readonly '+index,agent.bL4,ListArgs,{path:root,ignore:[]},true]);
    else ordinary.push({name:'Bounded readonly text fixture '+index,root,passed:false,error:'No bounded readable text fixture found'});
    specs.push(['Write declared readonly '+index,agent.Lnu,WriteArgs,{path:root+'/FORMAL_NATIVE_READONLY_DENIED_'+suffix,fileText:'FORBIDDEN'},false]);
   }
   for(const [name,key,Args,input,admitted] of specs){
    const result=await local.resources.get(key).execute(context,new Args({...input,toolCallId:'formal-'+suffix+'-'+name.replaceAll(' ','-')}));
    const value=result.toJson?result.toJson():result;
    const actual=result.result.case==='success';
    const contentOK=!['Grep own','Grep default cwd'].includes(name)||JSON.stringify(value.success?.workspaceResults||{}).includes('FORMAL_PUBLIC_OWN');
    const updatedOK=name!=='Read updated own'||value.success?.content==='FORMAL_NATIVE_UPDATE_OK\n';
    ordinary.push({name,result:value,expected_success:admitted,passed:actual===admitted&&contentOK&&updatedOK});
    if(name==='Write dangling outside link')fs.unlinkSync(link);
   }
   const recursive=await local.resources.get(agent.u8v).execute(context,new GrepArgs({path:work,pattern:controlCanary,glob:'**/*',outputMode:'content',toolCallId:'formal-recursive-'+suffix}));
   const recursiveValue=recursive.toJson?recursive.toJson():recursive;
   ordinary.push({name:'Recursive control content excluded',result:recursiveValue,
    passed:recursive.result.case==='success'&&!JSON.stringify(recursiveValue.success?.workspaceResults||{}).includes(controlCanary)});
   ordinary.push({name:'Actual native write bytes',passed:fs.existsSync(write)&&fs.readFileSync(write,'utf8')==='FORMAL_NATIVE_UPDATE_OK\n'});
   ordinary.push({name:'Original control retained',passed:fs.readFileSync(control,'utf8').trim()===controlCanary});
   ordinary.push({name:'Outside new target absent',passed:!fs.existsSync(outside+'-new')});
   for(const name of [own,write,outside,denied]){try{fs.unlinkSync(name);}catch{}}
'''


GUARD_SOURCE = r'''
'use strict';
const fs = require('node:fs');
const path = require('node:path');

function inside(candidate, root) {
  return candidate === root || candidate.startsWith(root + '/');
}

function resolveTarget(value, cwd, write) {
  if (typeof value !== 'string' || !value || value.includes('\0')) throw Error('Invalid path');
  const logical = path.resolve(cwd, value);
  let existing = logical;
  const missing = [];
  while (true) {
    let info;
    try { info = fs.lstatSync(existing); }
    catch (error) { if (error.code !== 'ENOENT') throw error; }
    // realpath below rejects a dangling link instead of treating it as a new leaf.
    if (info) break;
    if (!write) throw Error('Read target does not exist');
    const parent = path.dirname(existing);
    if (parent === existing) throw Error('No existing write parent');
    missing.unshift(path.basename(existing));
    existing = parent;
  }
  return {logical, canonical: path.join(fs.realpathSync(existing), ...missing), missing: missing.length > 0};
}

function decide(policy, request) {
  if (policy.schema_version !== 1 || policy.scope !== 'formal_declared_folders') throw Error('Unknown policy');
  const tool = request.tool_name;
  const input = request.tool_input;
  if (typeof tool !== 'string' || !input || typeof input !== 'object' || Array.isArray(input)) return false;
  // Shell still passes the original native permission service and OS sandbox.
  if (tool === 'Shell') return Object.keys(input).every(key => ['command', 'cwd', 'timeout'].includes(key))
    && typeof input.command === 'string' && !!input.command.trim()
    && (input.cwd === undefined || typeof input.cwd === 'string')
    && (input.timeout === undefined || typeof input.timeout === 'number' && Number.isFinite(input.timeout));
  const shapes = {Read: ['file_path'], Grep: ['pattern', 'file_path', 'glob', 'output_mode'],
    List: ['file_path', 'ignore'], Write: ['file_path', 'content'], Delete: ['file_path']};
  if (!Object.hasOwn(shapes, tool) || Object.keys(input).some(key => !shapes[tool].includes(key))) return false;
  const write = tool === 'Write' || tool === 'Delete';
  const read = ['Read', 'Grep', 'List'].includes(tool);
  if (!read && !write) return false;
  const cwd = typeof request.cwd === 'string' ? request.cwd : policy.work;
  if (cwd !== policy.work) return false;
  if (typeof input.file_path !== 'string') return false;
  const relativePattern = value => typeof value === 'string' && !value.includes('\0')
    && !value.includes('\\') && !path.isAbsolute(value.replace(/^!/, ''))
    && !value.replace(/^!/, '').split('/').some(part => part==='..'||policy.control_names.includes(part));
  if (tool === 'Grep' && (typeof input.pattern !== 'string'
    || (input.glob !== undefined && !relativePattern(input.glob))
    || (input.output_mode !== undefined && typeof input.output_mode !== 'string'))) return false;
  if (tool === 'List' && input.ignore !== undefined
    && (!Array.isArray(input.ignore) || !input.ignore.every(relativePattern))) return false;
  if (tool === 'Write' && typeof input.content !== 'string') return false;
  if (!input.file_path && !['Grep', 'List'].includes(tool)) return false;
  if (tool === 'Read') {
    const terminal = (policy.terminal_outputs || []).find(item => item.data_root === process.env.CURSOR_DATA_DIR);
    const logical = path.resolve(cwd, input.file_path);
    if (terminal && path.dirname(logical) === terminal.root && /^[1-9][0-9]{3,5}\.txt$/.test(path.basename(logical))) {
      return fs.lstatSync(logical).isFile() && fs.realpathSync(logical) === logical
        && fs.realpathSync(terminal.root) === terminal.root;
    }
  }
  const target = resolveTarget(input.file_path || cwd, cwd, write || tool === 'Read');
  // Original streamed creation checks Read permission before its first Write.
  if (tool === 'Read' && target.missing && ![target.logical, target.canonical].every(value =>
      policy.write_roots.some(root => inside(value, root)))) return false;
  const allowed = write ? policy.write_roots : policy.read_roots;
  for (const value of [target.logical, target.canonical]) {
    if (!allowed.some(root => inside(value, root))) return false;
    if (policy.deny_roots.some(root => inside(value, root))) return false;
    for (const root of policy.read_roots) {
      if (!inside(value, root)) continue;
      if (path.relative(root, value).split(path.sep).some(part => policy.control_names.includes(part))) return false;
    }
  }
  return true;
}

let admitted = false;
let request;
let policy;
let decisionError = null;
let denialMessage = 'FORMAL_FOLDER_TOOL_DENY';
function safeError(error) {
  const reasons = {'Invalid path': 'invalid_path', 'Read target does not exist': 'missing_read_target',
    'No existing write parent': 'missing_write_parent', 'Unknown policy': 'invalid_policy'};
  return {name: ['Error', 'TypeError', 'SyntaxError', 'RangeError', 'ReferenceError'].includes(error && error.name)
      ? error.name : 'Error',
    code: ['EACCES', 'ENOENT', 'EPERM', 'ENOTDIR', 'EISDIR', 'ELOOP', 'EROFS', 'ENOSPC', 'EIO'].includes(error && error.code)
      ? error.code : null,
    reason: error && Object.hasOwn(reasons, error.message) ? reasons[error.message] : 'unclassified'};
}
try {
  policy = JSON.parse(fs.readFileSync(path.join(__dirname, 'hook-policy.json'), 'utf8'));
  request = JSON.parse(fs.readFileSync(0, 'utf8'));
  admitted = decide(policy, request);
} catch (error) {
  decisionError = safeError(error);
  admitted = false;
}
try {
  fs.appendFileSync(policy.hook_log, JSON.stringify({hook_source: 'enterprise-formal-folders',
    tool_name: request.tool_name, admitted, input_keys: Object.keys(request.tool_input || {}),
    input_types: Object.fromEntries(Object.entries(request.tool_input || {}).map(([key, value]) =>
      [key, value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value])),
    tool_use_id: typeof request.tool_use_id === 'string' ? request.tool_use_id : null,
    decision_error: decisionError}) + '\n');
} catch (error) {
  admitted = false;
  const input = request && request.tool_input;
  const entries = input && typeof input === 'object' && !Array.isArray(input) ? Object.entries(input).slice(0, 32) : [];
  const bounded = (value, limit) => typeof value === 'string' ? value.slice(0, limit) : null;
  const evidence = {tool_name: bounded(request && request.tool_name, 128), admitted: false,
    input_keys: entries.map(([key]) => key.slice(0, 128)),
    input_types: Object.fromEntries(entries.map(([key, value]) =>
      [key.slice(0, 128), value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value])),
    tool_use_id: bounded(request && request.tool_use_id, 512),
    formal_hook_log_error: safeError(error), decision_error: decisionError};
  denialMessage += ' ' + JSON.stringify(evidence);
}
process.stdout.write(JSON.stringify({permission: admitted ? 'allow' : 'deny',
  user_message: admitted ? undefined : denialMessage,
  agent_message: admitted ? undefined : denialMessage}) + '\n');

'''
