const {test}=require('node:test'),assert=require('node:assert/strict'),fs=require('fs'),path=require('path'),vm=require('node:vm');
const source=fs.readFileSync(path.join(__dirname,'../dashboard/static/launch.js'),'utf8');
function load(name){
 const context={};vm.createContext(context);
 const start=source.indexOf(`  function ${name}(`);const end=source.indexOf('\n  function ',start+5);
 vm.runInContext(source.slice(start,end),context);return context[name];
}
test('a launched run opens the live project view and keeps the capability hash',()=>{
 const url=load('launchRedirectUrl');
 assert.equal(url('','.runtime_runs/projects/demo/runs/r01','#human=abc'),'/?run=.runtime_runs%2Fprojects%2Fdemo%2Fruns%2Fr01&view=current&refresh=1#human=abc');
 assert.equal(url('/harness/dashboard','.runtime_runs/projects/a b/runs/r01',''),'/harness/dashboard/?run=.runtime_runs%2Fprojects%2Fa%20b%2Fruns%2Fr01&view=current&refresh=1');
 assert.equal(url(undefined,'.runtime_runs/projects/x/runs/r01'),'/?run=.runtime_runs%2Fprojects%2Fx%2Fruns%2Fr01&view=current&refresh=1');
});

async function renderLaunch(providers) {
  const field = { value: "", addEventListener() {}, querySelector() { return this; } };
  const root = { innerHTML: "", querySelector: () => field, querySelectorAll: () => [] };
  const options = { modes: ["free"], providers, checks: { ready: true }, execution: { mode: "local" } };
  const context = {
    window: { QUEST_BOOT: { apiBase: "/api" } }, document: { getElementById: () => root },
    location: { hash: "#human=test" }, URLSearchParams,
    fetch: async () => ({ ok: true, json: async () => options }),
  };
  vm.runInNewContext(source, context);
  await new Promise(resolve => setImmediate(resolve));
  return root.innerHTML;
}

test("a free-only host shows its installed Claude agent and no benchmark mode", async () => {
  const html = await renderLaunch([{id: "claude_code", default_model: "claude-test", default_reasoning: "medium"}]);
  assert.match(html, /name="mode" value="free" checked/);
  assert.doesNotMatch(html, /name="mode" value="(?:benchmark|custom)"/);
  assert.match(html, /<option value="claude_code" selected>Claude Code<\/option>/);
  assert.doesNotMatch(html, /experimental|value="codex"/);
});

test("an empty installation disables both launch actions", async () => {
  const html = await renderLaunch([]);
  assert.match(html, /data-submit disabled/);
  assert.match(html, /data-queue disabled/);
});
