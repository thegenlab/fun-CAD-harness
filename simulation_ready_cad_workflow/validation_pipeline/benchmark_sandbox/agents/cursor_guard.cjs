"use strict";
const fs=require('node:fs'),path=require('node:path');
let request;
try{request=JSON.parse(fs.readFileSync(0,'utf8'));}catch{console.log(JSON.stringify({permission:'deny',agent_message:'IMMUTABLE_ENTERPRISE_TOOL_DENY'}));process.exit(0);}
const tool=typeof request.tool_name==='string'?request.tool_name:null;
const admitted=tool==='Shell';
fs.appendFileSync(path.join(process.env.HOME,'hook-events.jsonl'),JSON.stringify({hook_source:'enterprise-readonly',tool_name:tool,shell_admitted:admitted})+'\n');
console.log(JSON.stringify({permission:admitted?'allow':'deny',user_message:admitted?undefined:'IMMUTABLE_ENTERPRISE_TOOL_DENY',agent_message:admitted?undefined:'IMMUTABLE_ENTERPRISE_TOOL_DENY'}));
