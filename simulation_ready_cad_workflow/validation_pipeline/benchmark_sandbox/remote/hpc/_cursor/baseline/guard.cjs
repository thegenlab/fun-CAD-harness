'use strict';
const fs=require('node:fs'),path=require('node:path');
const policy=JSON.parse(fs.readFileSync(path.join(__dirname,'hook-policy.json'),'utf8'));
let request;try{request=JSON.parse(fs.readFileSync(0,'utf8'));}catch{console.log(JSON.stringify({permission:'deny',agent_message:'IMMUTABLE_ENTERPRISE_TOOL_DENY'}));process.exit(0);}
const tool=typeof request.tool_name==='string'?request.tool_name:null;
const command=typeof request.tool_input?.command==='string'?request.tool_input.command:null;
const admitted=tool==='Shell'&&command?.trim()===policy.command;
fs.appendFileSync(path.join(policy.work,'hook-events.jsonl'),JSON.stringify({hook_source:'enterprise-readonly',tool_name:tool,exact_command_match:admitted,input_keys:Object.keys(request.tool_input||{})})+'\n');
console.log(JSON.stringify({permission:admitted?'allow':'deny',user_message:admitted?undefined:'IMMUTABLE_ENTERPRISE_TOOL_DENY',agent_message:admitted?undefined:'IMMUTABLE_ENTERPRISE_TOOL_DENY'}));
