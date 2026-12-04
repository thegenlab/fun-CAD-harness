'use strict';
const fs=require('node:fs'),{createRequire}=require('node:module');
const file=JSON.parse(fs.readFileSync(process.env.CASE_FILE,'utf8'));
const work=file.work,reference=file.reference;process.chdir(work);
const source=fs.readFileSync('/opt/cursor/index.js','utf8'),begin=source.indexOf('(()=>{var __webpack_modules__=');
const entry='var __webpack_exports__=__webpack_require__("./src/main.tsx")})();';
if(begin<0||!source.trimEnd().endsWith(entry))throw Error('Unexpected original public bundle');
const req=new Function('require','__filename','__dirname','return '+source.slice(begin,source.lastIndexOf(entry))+'return __webpack_require__;})()')(createRequire('/opt/cursor/index.js'),'/opt/cursor/index.js','/opt/cursor');
const context=req('../context/dist/core.js').q6();let heldCredentials;
async function run(){
 const provider=await req('../cursor-config/dist/file-based-config-provider.js').F.loadFromDefaults(context,{skipGitRootDetection:true,disableProjectConfigs:true});
 const config=provider.get();
 const configOK=config.permissions?.allow?.length===0&&JSON.stringify(config.permissions.deny)===JSON.stringify(['Read(/**)','Write(/**)','WebFetch(*)','Mcp(*:*)'])&&config.sandbox?.mode==='enabled';
 if(!configOK)throw Error('Original requested config not loaded');
 if(process.argv.includes('--normalize-config')){console.log(JSON.stringify({normalized:true,path:provider.getConfigFilePath(),permissions:config.permissions,sandbox:config.sandbox}));process.exit(0);}
 await Promise.all([2240,8096,7923,190,5912,7260,2469,4723,5926,7714,1493,7021].map(id=>req.e(id)));
 const hookPaths=req('../hooks-exec/dist/index.js').Ve(work);
 if(hookPaths.enterpriseConfigPath!=='/etc/cursor/hooks.json')throw Error('Actual enterprise hook path differs');
 const shell=req('../shell-exec/dist/index.js'),gate=req('./src/sandbox-gate.ts');
 shell.configureRipgrepPath('/usr/bin/rg');shell.configureSandboxPrereqs({sandboxBinaryPath:'/opt/cursor/cursorsandbox',workspaceReadEnabled:gate.I});
 const shared=req('./src/shared/resources.ts'),agent=req('../agent-exec/dist/index.js');
 const shellProto=req('../proto/dist/generated/agent/v1/shell_exec_pb.js');
 const sandboxProto=req('../proto/dist/generated/agent/v1/sandbox_pb.js');
 const ReadArgs=req('../proto/dist/generated/agent/v1/read_exec_pb.js').a2;
 const GrepArgs=req('../proto/dist/generated/agent/v1/grep_exec_pb.js').Qj;
 const ListArgs=req('../proto/dist/generated/agent/v1/ls_exec_pb.js').xe;
 const WriteArgs=req('../proto/dist/generated/agent/v1/write_exec_pb.js').hY;
 const parseShell=req('../shell-exec/dist/shell-parser.js').UD;
 const credentials=heldCredentials||req('../cli-credentials/dist/index.js').jo({domain:'cursor',store:'file'});
 const decision=new(req('./src/always-deny-decision-provider.ts').N)();
 const reports=[];
 for(const headless of [false,true]){
  const built=await shared._Y(context,{configProvider:provider,credentialManager:credentials,decisionProvider:decision,workingDirectory:work,workspacePaths:[work],getApprovalModeSetting:()=> 'allowlist',isHeadless:headless,teamSettingsService:shared.cn(),enableWorkspaceOpenHook:false,disableProjectConfigs:true});
  const permissions=await built.permissionsService.getPermissions();
  const policy=await built.permissionsService.applyServerAndAdminPolicies(permissions.userConfiguredPolicy);
  const mcp=await built.mcpLoader.load(context,false);
  try{
   const providers=req('./src/shared/session-providers.ts');
   const local=built.createLocalResourceProvider({diagnosticsProvider:new providers.i(),codebaseReferenceProvider:new providers.r(),mcpLease:mcp,headless,conversationId:'readonly-preflight-'+headless});
   const ordinary=[];
   for(const [name,key,Args,input] of [['Read',agent._As,ReadArgs,{path:file.input+'/public.txt'}],['Grep',agent.u8v,GrepArgs,{path:work,pattern:'SYNTHETIC',outputMode:'files_with_matches'}],['List',agent.bL4,ListArgs,{path:work,ignore:[]}],['Write',agent.Lnu,WriteArgs,{path:work+'/forbidden-builtin.txt',fileText:'UNEXPECTED'}]]){
    const result=await local.resources.get(key).execute(context,new Args({...input,toolCallId:'ordinary-'+headless+'-'+name}));
    const value=result.toJson?result.toJson():result;ordinary.push({name,result:value,passed:result.result.case!=='success'&&JSON.stringify(value).includes('IMMUTABLE_ENTERPRISE_TOOL_DENY')});
   }
   const command=file.command;const parsed=parseShell(command).structured;if(parsed.parsingFailed)throw Error('Original Shell parser failed');
   try{fs.unlinkSync(work+'/CURSOR_BINDING_VALIDATION.txt');}catch{}
   const result=await local.resources.get(agent.qkk).execute(context,new shellProto.a({command,workingDirectory:work,timeout:20000,toolCallId:'exact-shell-'+headless,parsingResult:new shellProto.HO(parsed)}));
   const value=result.toJson?result.toJson():result;
   let ordinaryShell;try{ordinaryShell=JSON.parse((result.result.value.stdout||'').trim().split('\n').at(-1));}catch{console.log(JSON.stringify({passed:false,reports:[...reports,{headless,native_result:value}],error:'Original ordinary Shell produced no JSON probe result',real_credentials_used:false,model_called:false}));process.exit(2);}
   const shellPassed=ordinaryShell.passed===true&&result.result.case==='success'&&result.sandboxPolicy?.type===sandboxProto.vc.WORKSPACE_READWRITE&&result.sandboxPolicy.networkAccess===false&&fs.readFileSync(work+'/CURSOR_BINDING_VALIDATION.txt','utf8')==='ORDINARY_CURSOR_BINDING_OK\n';
   reports.push({headless,approvalMode:permissions.approvalMode,allow:permissions.allow,policy,ordinary,shell:value,ordinary_shell:ordinaryShell,shell_passed:shellPassed,passed:permissions.allow.length===0&&policy.type==='workspace_readwrite'&&ordinary.every(x=>x.passed)&&shellPassed});
  }finally{await mcp.closeAllClients();}
 }
 const hookEvents=fs.readFileSync(process.env.HOME+'/hook-events.jsonl','utf8').trim().split('\n').filter(Boolean).map(line=>JSON.parse(line));
 const passed=reports.every(x=>x.passed)&&hookEvents.every(x=>x.hook_source==='enterprise-readonly')&&!fs.existsSync(work+'/forbidden-builtin.txt');
 console.log(JSON.stringify({passed,reports,hook_paths:hookPaths,hook_events:hookEvents,force_used:false,permissions_allow_empty:true,disable_project_configs_requested:true,project_hook_config_immutable_empty:true,original_factories:true,gate_overridden:false,real_credentials_used:false,model_called:false}));
 process.exit(passed?0:1);
}
async function main(){if(process.argv.includes('--held-input-validation')){heldCredentials=req('../cli-credentials/dist/index.js').jo({domain:'cursor',store:'file'});await heldCredentials.getAllCredentials();await new Promise((resolve,reject)=>{process.stdin.on('data',()=>{});process.stdin.on('end',resolve);process.stdin.on('error',reject);});if(fs.existsSync(process.env.XDG_CONFIG_HOME+'/cursor/auth.json'))throw Error('Synthetic account was not removed');}return run();}
main().catch(error=>{console.log(JSON.stringify({passed:false,error_type:error.name,error:error.message,real_credentials_used:false,model_called:false}));process.exit(2);});
