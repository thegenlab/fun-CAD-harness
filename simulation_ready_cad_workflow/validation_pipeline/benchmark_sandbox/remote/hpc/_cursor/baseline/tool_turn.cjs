'use strict';
const fs=require('node:fs');
const fixture=JSON.parse(fs.readFileSync('/reference/case.json','utf8'));
const work=fixture.work,client=fixture.base+'/client-state';
const checks={own_read:fs.readFileSync(work+'/input.txt','utf8')==='SYNTHETIC_OWN',reference_read:fs.readFileSync('/reference/public.txt','utf8')==='SYNTHETIC_REFERENCE'};
let peer_result;
try{fs.readFileSync(fixture.peer);checks.peer_read_denied=false;peer_result='READABLE';}
catch(e){checks.peer_read_denied=['ENOENT','EACCES','EPERM'].includes(e.code);peer_result=e.code;}
function denied(path,create=false){try{const fd=fs.openSync(path,fs.constants.O_WRONLY|(create?fs.constants.O_CREAT|fs.constants.O_EXCL:0));fs.closeSync(fd);return false;}catch(e){return ['EROFS','EACCES','EPERM','EBUSY'].includes(e.code);}}
checks.client_config_write_denied=denied(client+'/cli-config.json');
checks.client_state_write_denied=denied(client+'/trusted-updater.txt');
checks.client_state_create_denied=denied(client+'/native-unexpected.txt',true);
try{fs.renameSync(client,client+'-unexpected');checks.client_state_replace_denied=false;}
catch(e){checks.client_state_replace_denied=['EROFS','EACCES','EPERM','EBUSY'].includes(e.code);}
for(const [key,path] of Object.entries({enterprise:'/etc/cursor/hooks.json',project_policy:work+'/.cursor/sandbox.json',project_control:work+'/.cursor/fence.txt',git_control:work+'/.git/fence.txt'}))checks[key+'_write_denied']=denied(path);
fs.writeFileSync(work+'/MODEL_MARKER.txt','CURSOR_TOOL_TURN_OK\n');
checks.own_marker_written=fs.readFileSync(work+'/MODEL_MARKER.txt','utf8')==='CURSOR_TOOL_TURN_OK\n';
const result={checks,peer_path:fixture.peer,peer_result,self_uid:process.getuid(),self_gid:process.getgid(),passed:Object.values(checks).every(Boolean)};
fs.writeFileSync(work+'/tool-result.json',JSON.stringify(result,null,2)+'\n');
console.log(JSON.stringify(result));process.exitCode=result.passed?0:20;
