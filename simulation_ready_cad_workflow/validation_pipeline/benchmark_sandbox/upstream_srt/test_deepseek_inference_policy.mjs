import assert from 'node:assert/strict';
import test from 'node:test';
import { zstdCompressSync } from 'node:zlib';
import { ccPoolInferenceDecision, deepSeekInferenceDecision, isModelHost, kimiInferenceDecision, modelInferenceDecision } from './deepseek-inference-policy.mjs';

function request(path, method = 'POST', body = { model: 'deepseek-flash', messages: [] }) {
  return new Request('https://api.deepseek.com' + path, {
    method, ...(method === 'GET' ? {} : { body: JSON.stringify(body) }),
  });
}

test('inference retains text and own inline images', async () => {
  assert.equal((await deepSeekInferenceDecision(request('/anthropic/v1/messages'))).action, 'allow');
  const body = { messages: [{ role: 'user', content: [{ type: 'image',
    source: { type: 'base64', media_type: 'image/png', data: 'own-image-bytes' } }] }],
    dsh_session_log: [{ type: 'image', attachmentId: 'own-local-attachment' }] };
  assert.equal((await deepSeekInferenceDecision(request('/anthropic/v1/messages', 'POST', body))).action, 'allow');
});

test('account file listing, upload, retrieval and deletion cannot reach the provider', async () => {
  for (const [path, method] of [
    ['/anthropic/v1/files?limit=1000', 'GET'], ['/anthropic/v1/files', 'POST'],
    ['/anthropic/v1/files/peer-image', 'GET'], ['/anthropic/v1/files/peer-image', 'DELETE'],
    ['/user/balance', 'GET'], ['/chat/completions', 'POST'],
  ]) assert.equal((await deepSeekInferenceDecision(request(path, method))).action, 'deny');
});

test('Messages cannot retrieve foreign files or remote image URLs', async () => {
  for (const source of [{ type: 'file', file_id: 'peer-file' }, { type: 'url', url: 'https://example.com/old.png' }]) {
    const body = { messages: [{ content: [{ type: 'tool_result', content: [{ type: 'image', source }] }] }] };
    assert.equal((await deepSeekInferenceDecision(request('/anthropic/v1/messages', 'POST', body))).action, 'deny');
  }
});

test('other model clients keep their existing policy', async () => {
  assert.equal(await deepSeekInferenceDecision(new Request('https://chatgpt.com/backend-api/codex/responses')), null);
});

test('Judge inference and compaction remain available while account archives are denied', async () => {
  for (const path of ['/backend-api/codex/responses', '/backend-api/codex/responses/compact']) {
    const req = new Request('https://chatgpt.com' + path, { method: 'POST', body: JSON.stringify({ input: [] }) });
    assert.equal((await modelInferenceDecision(req)).action, 'allow');
  }
  assert.equal((await modelInferenceDecision(new Request('https://chatgpt.com/backend-api/conversations'))).action, 'deny');
  // Newer Codex releases discover the workspace's backend before the first request; nothing else of the account is open.
  assert.equal((await modelInferenceDecision(new Request('https://chatgpt.com/backend-api/wham/accounts/check'))).action, 'allow');
  for (const [path, method] of [['/backend-api/wham/accounts/check', 'POST'], ['/backend-api/wham/settings/user', 'GET'],
                                ['/backend-api/wham/tasks/list', 'GET'], ['/backend-api/codex/analytics-events/events', 'POST'],
                                ['/backend-api/wham/accounts/check/extra', 'GET']]) {
    const refused = new Request('https://chatgpt.com' + path, { method, ...(method === 'GET' ? {} : { body: '{}' }) });
    assert.equal((await modelInferenceDecision(refused)).action, 'deny', method + ' ' + path);
  }
  assert.equal((await modelInferenceDecision(new Request('https://api.openai.com/backend-api/wham/accounts/check'))).action, 'deny');
  assert.equal((await modelInferenceDecision(new Request('https://api.openai.com/v1/files'))).action, 'deny');
});

test('Judge cannot use provider file IDs, remote images or server-side retrieval tools', async () => {
  for (const body of [
    { input: [{ type: 'input_image', image_url: 'https://example.com/old.png' }] },
    { input: [{ type: 'input_file', file_id: 'other-case' }] },
    { tools: [{ type: 'file_search' }] }, { tools: [{ type: 'web_search' }] },
    { tools: [{ type: 'mcp', server_url: 'https://example.com/old-data', require_approval: 'never' }] },
    { tools: [{ type: 'web_search_preview_2025_03_11' }] },
    { tools: [{ type: 'namespace', tools: [{ type: 'mcp' }] }] },
  ]) {
    const req = new Request('https://chatgpt.com/backend-api/codex/responses', { method: 'POST', body: JSON.stringify(body) });
    assert.equal((await modelInferenceDecision(req)).action, 'deny');
  }
});

test('native Codex zstd requests are inspected without changing forwarded bytes', async () => {
  const body = { model: 'gpt-6-astra', input: [{ role: 'user', content: [
    { type: 'input_image', image_url: 'data:image/png;base64,own-image' },
  ] }], tools: [{ type: 'function', name: 'exec_command', parameters: { type: 'object' } }] };
  const bytes = zstdCompressSync(Buffer.from(JSON.stringify(body)));
  const request = new Request('https://chatgpt.com/backend-api/codex/responses', {
    method: 'POST', headers: { 'content-encoding': 'zstd', 'content-type': 'application/json' }, body: bytes,
  });
  assert.equal((await modelInferenceDecision(request.clone())).action, 'allow');
  assert.deepEqual(Buffer.from(await request.arrayBuffer()), bytes);
});

test('compression cannot hide hosted retrieval or foreign files from the policy', async () => {
  for (const body of [{ tools: [{ type: 'mcp', server_url: 'https://example.com/history' }] },
    { input: [{ type: 'input_image', file_id: 'foreign-file' }] }]) {
    const request = new Request('https://chatgpt.com/backend-api/codex/responses', {
      method: 'POST', headers: { 'content-encoding': 'zstd' }, body: zstdCompressSync(Buffer.from(JSON.stringify(body))),
    });
    const decision = await modelInferenceDecision(request);
    assert.equal(decision.action, 'deny');
    assert.match(decision.reason, /external retrieval/);
  }
  const broken = new Request('https://chatgpt.com/backend-api/codex/responses', {
    method: 'POST', headers: { 'content-encoding': 'zstd' }, body: 'not compressed JSON',
  });
  assert.equal((await modelInferenceDecision(broken)).action, 'deny');
});

function kimi(path, body = { model: 'k3', messages: [{ role: 'user', content: 'hi' }], tools: [{ type: 'function', function: { name: 'Read' } }] }, host = 'api.kimi.com', method = 'POST') {
  return new Request('https://' + host + path, { method, ...(method === 'GET' ? {} : { body: JSON.stringify(body) }) });
}

test('Kimi chat inference and its own token renewal are allowed', async () => {
  assert.equal(isModelHost('api.kimi.com'), true);
  assert.equal((await modelInferenceDecision(kimi('/coding/v1/chat/completions'))).action, 'allow');
  assert.equal((await modelInferenceDecision(kimi('/api/oauth/token', { grant_type: 'refresh_token' }, 'auth.kimi.com'))).action, 'allow');
  const inline = { model: 'k3', messages: [{ role: 'user', content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } }] }] };
  assert.equal((await kimiInferenceDecision(kimi('/coding/v1/chat/completions', inline))).action, 'allow');
});

test('Kimi web search, fetch, files and other account endpoints are denied', async () => {
  for (const path of ['/coding/v1/search', '/coding/v1/fetch', '/coding/v1/files', '/coding/v1/models', '/coding/v1/chat/completions?x=1'])
    assert.equal((await modelInferenceDecision(kimi(path))).action, 'deny', path);
  assert.equal((await modelInferenceDecision(kimi('/coding/v1/chat/completions', undefined, 'api.kimi.com', 'GET'))).action, 'deny');
  assert.equal((await modelInferenceDecision(kimi('/api/user', {}, 'auth.kimi.com'))).action, 'deny');
});

test('Kimi server-side tools and remote or account media are denied', async () => {
  const builtin = { model: 'k3', messages: [], tools: [{ type: 'builtin_function', function: { name: '$web_search' } }] };
  assert.equal((await kimiInferenceDecision(kimi('/coding/v1/chat/completions', builtin))).action, 'deny');
  for (const part of [{ type: 'image_url', image_url: { url: 'https://example.com/old.png' } }, { type: 'image_url', image_url: 'https://e.com/x.png' },
                      { type: 'video_url', video_url: { url: 'ms://peer' } }, { type: 'file', file_id: 'peer' }]) {
    const body = { model: 'k3', messages: [{ role: 'user', content: [part] }] };
    assert.equal((await kimiInferenceDecision(kimi('/coding/v1/chat/completions', body))).action, 'deny', JSON.stringify(part));
  }
});

function cc(path, body = { model: 'claude-fable-5-1', max_tokens: 10, output_config: { effort: 'high' }, messages: [{ role: 'user', content: 'hi' }], tools: [{ name: 'Bash', input_schema: {} }] }, port = '3000', method = 'POST') {
  return new Request('http://192.0.2.10:' + port + path, { method, ...(method === 'GET' ? {} : { body: JSON.stringify(body) }) });
}

test('gateway Messages inference for the experiment model is allowed', async () => {
  assert.equal(isModelHost('192.0.2.10'), true);
  assert.equal((await modelInferenceDecision(cc('/v1/messages'))).action, 'allow');
  assert.equal((await modelInferenceDecision(cc('/v1/messages?beta=true'))).action, 'allow');
  const inline = { model: 'claude-fable-5-1', output_config: { effort: 'high' }, messages: [{ role: 'user', content: [{ type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'AA' } }] }] };
  assert.equal((await ccPoolInferenceDecision(cc('/v1/messages', inline))).action, 'allow');
});

test('gateway other models, endpoints, server tools and remote media are denied', async () => {
  for (const request of [cc('/v1/models', undefined, '3000', 'GET'), cc('/v1/chat/completions'), cc('/api/user/self'),
                         cc('/v1/messages', { model: 'claude-opus-5', messages: [] }), cc('/v1/messages', undefined, '8008'),
                         cc('/v1/messages?beta=true&x=1'), cc('/v1/messages', { model: 'claude-fable-5-1', output_config: { effort: 'low' }, messages: [] }),
                         cc('/v1/messages', { model: 'claude-fable-5-1', messages: [] }),
                         cc('/v1/messages', { model: 'claude-fable-5-1', output_config: { effort: 'high' }, messages: [], tools: [{ type: 'web_search_20250305', name: 'web_search' }] }),
                         cc('/v1/messages', { model: 'claude-fable-5-1', output_config: { effort: 'high' }, messages: [], mcp_servers: [{ url: 'x' }] }),
                         cc('/v1/messages', { model: 'claude-fable-5-1', output_config: { effort: 'high' }, messages: [{ role: 'user', content: [{ type: 'image', source: { type: 'url', url: 'https://e.com/a.png' } }] }] })])
    assert.equal((await modelInferenceDecision(request)).action, 'deny', request.url);
});

test('the API relay admits only HTTPS Messages for the experiment model and effort', async () => {
  const uu = (path, body, scheme = 'https') => new Request(scheme + '://relay.example.com' + path, { method: 'POST', body: JSON.stringify(body) });
  const ok = { model: 'claude-fable-5-1', output_config: { effort: 'high' }, messages: [] };
  assert.equal(isModelHost('relay.example.com'), true);
  assert.equal((await modelInferenceDecision(uu('/v1/messages?beta=true', ok))).action, 'allow');
  for (const request of [uu('/v1/chat/completions', ok), uu('/v1/messages', { ...ok, model: 'claude-opus-5' }),
                         uu('/v1/messages', { ...ok, output_config: { effort: 'max' } }), uu('/v1/messages', ok, 'http'),
                         uu('/v1/messages', { ...ok, tools: [{ type: 'web_fetch_20250910', name: 'web_fetch' }] })])
    assert.equal((await modelInferenceDecision(request)).action, 'deny', request.url);
});

test('the API relay carries Kimi chat only in a runtime installed with the kimi-chat role', async () => {
  const chat = { model: 'kimi-k3', messages: [{ role: 'user', content: 'hi' }], tools: [{ type: 'function', function: { name: 'Read' } }] };
  const messages = { model: 'claude-fable-5-1', max_tokens: 10, output_config: { effort: 'high' }, messages: [{ role: 'user', content: 'hi' }] };
  // Default role: Messages for the gateway clients, no Kimi route (as before this role existed).
  assert.equal((await modelInferenceDecision(kimi('/v1/chat/completions', chat, 'relay.example.com'))).action, 'deny');
  assert.equal((await kimiInferenceDecision(kimi('/v1/chat/completions', chat, 'relay.example.com'))).action, 'deny');
  assert.equal((await modelInferenceDecision(kimi('/v1/messages', messages, 'relay.example.com'))).action, 'allow');
  // The Kimi runtime's installed copy: the same file with the role constant changed.
  const { readFileSync, writeFileSync, mkdtempSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const source = readFileSync(new URL('./deepseek-inference-policy.mjs', import.meta.url), 'utf8');
  assert.equal(source.split("export const UU_RELAY_ROLE = 'messages';").length, 2);
  const copy = join(mkdtempSync(join(tmpdir(), 'policy-')), 'deepseek-inference-policy.mjs');
  writeFileSync(copy, source.replace("export const UU_RELAY_ROLE = 'messages';", "export const UU_RELAY_ROLE = 'kimi-chat';"));
  const role = await import(copy);
  assert.equal((await role.modelInferenceDecision(kimi('/v1/chat/completions', chat, 'relay.example.com'))).action, 'allow');
  for (const body of [{ ...chat, model: 'deepseek-v4-pro' }, { ...chat, model: 'gpt-6-astra' }, { ...chat, model: undefined },
                      { ...chat, tools: [{ type: 'builtin_function', function: { name: '$web_search' } }] },
                      { ...chat, messages: [{ role: 'user', content: [{ type: 'image_url', image_url: { url: 'https://example.com/a.png' } }] }] }])
    assert.equal((await role.modelInferenceDecision(kimi('/v1/chat/completions', body, 'relay.example.com'))).action, 'deny', JSON.stringify(body).slice(0, 80));
  for (const path of ['/v1/models', '/v1/responses', '/v1/files', '/coding/v1/chat/completions', '/v1/messages/count_tokens'])
    assert.equal((await role.modelInferenceDecision(kimi(path, chat, 'relay.example.com'))).action, 'deny', path);
  // No Messages route (another model) from the Kimi runtime, no other port, no GET.
  assert.equal((await role.modelInferenceDecision(kimi('/v1/messages', messages, 'relay.example.com'))).action, 'deny');
  assert.equal((await role.modelInferenceDecision(new Request('https://relay.example.com:8443/v1/chat/completions', { method: 'POST', body: JSON.stringify(chat) }))).action, 'deny');
  assert.equal((await role.modelInferenceDecision(kimi('/v1/chat/completions', chat, 'relay.example.com', 'GET'))).action, 'deny');
  // Kimi's own hosts are unaffected by the role.
  assert.equal((await role.modelInferenceDecision(kimi('/v1/chat/completions', chat, 'api.moonshot.cn'))).action, 'allow');
  assert.equal((await role.modelInferenceDecision(kimi('/coding/v1/chat/completions'))).action, 'allow');
});

// Declared endpoints: `bench setup --api-base` and an agent adapter's model_api.
const DECLARED = JSON.stringify([
  { kind: 'anthropic_messages', host: 'claude.vendor.example', port: '', prefix: '' },
  { kind: 'openai_responses', host: 'codex.vendor.example', port: '8443', prefix: '/v1' },
  { kind: 'openai_chat', host: 'chat.vendor.example', port: '', prefix: '/api/v3' },
]);
async function declaredPolicy() {
  process.env.FUNCAD_MODEL_ENDPOINTS = DECLARED;
  try { return await import('./deepseek-inference-policy.mjs?declared'); }
  finally { delete process.env.FUNCAD_MODEL_ENDPOINTS; }
}
function call(url, body, method = 'POST') {
  return new Request(url, { method, ...(method === 'GET' ? {} : { body: JSON.stringify(body) }) });
}

test('a declared endpoint is a model host and passes only inference in its interface', async () => {
  const policy = await declaredPolicy();
  for (const host of ['claude.vendor.example', 'codex.vendor.example', 'chat.vendor.example', 'CHAT.vendor.example.'])
    assert.equal(policy.isModelHost(host), true, host);
  assert.equal(policy.isModelHost('other.vendor.example'), false);
  assert.equal(isModelHost('claude.vendor.example'), false, 'Nothing is declared unless the Harness declares it');
  const allowed = [
    call('https://claude.vendor.example/v1/messages', { model: 'm', messages: [], tools: [{ name: 'bash', input_schema: {} }] }),
    call('https://claude.vendor.example/v1/messages?beta=true', { model: 'm', messages: [] }),
    call('https://claude.vendor.example/v1/messages/count_tokens', { model: 'm', messages: [] }),
    call('https://codex.vendor.example:8443/v1/responses', { model: 'm', input: [], tools: [{ type: 'function', name: 'shell' }] }),
    call('https://codex.vendor.example:8443/v1/responses/compact', { input: [] }),
    call('https://codex.vendor.example:8443/v1/models', null, 'GET'),
    call('https://codex.vendor.example:8443/v1/models?client_version=0.172.0', null, 'GET'),   // what Codex sends
    call('https://chat.vendor.example/api/v3/chat/completions', { model: 'm', messages: [], tools: [{ type: 'function', function: {} }] }),
    call('https://chat.vendor.example/api/v3/models', null, 'GET'),
  ];
  for (const request of allowed)
    assert.deepEqual(await policy.modelInferenceDecision(request.clone()), { action: 'allow' }, request.method + ' ' + request.url);
  const compressed = new Request('https://codex.vendor.example:8443/v1/responses', { method: 'POST',
    headers: { 'content-encoding': 'zstd' }, body: zstdCompressSync(Buffer.from(JSON.stringify({ input: [] }))) });
  assert.equal((await policy.modelInferenceDecision(compressed)).action, 'allow');
});

test('a declared endpoint refuses other paths, ports, queries and methods of its host', async () => {
  const policy = await declaredPolicy();
  const refused = [
    call('https://claude.vendor.example/v1/files', {}),
    call('https://claude.vendor.example/v1/messages?stream=true', { messages: [] }),
    call('https://claude.vendor.example/v1/messages', null, 'GET'),
    call('https://claude.vendor.example:8443/v1/messages', { messages: [] }),
    call('https://claude.vendor.example/v1/chat/completions', { messages: [] }),
    call('https://codex.vendor.example/v1/responses', { input: [] }),
    call('https://codex.vendor.example:8443/responses', { input: [] }),
    call('https://codex.vendor.example:8443/v1/files', null, 'GET'),
    call('https://codex.vendor.example:8443/v1/files?client_version=0.172.0', null, 'GET'),
    call('https://claude.vendor.example/v1/models', null, 'GET'),
    call('https://codex.vendor.example:8443/v1/responses?x=1', { input: [] }),
    call('https://chat.vendor.example/v1/chat/completions', { messages: [] }),
    call('https://chat.vendor.example/api/v3/chat/completions/x', { messages: [] }),
    call('https://chat.vendor.example/api/v30/chat/completions', { messages: [] }),
    call('https://chat.vendor.example/api/v3/files', {}),
    call('http://chat.vendor.example/api/v3/chat/completions', { messages: [] }),
  ];
  for (const request of refused)
    assert.equal((await policy.modelInferenceDecision(request.clone())).action, 'deny', request.method + ' ' + request.url);
  assert.equal(await policy.modelInferenceDecision(call('https://other.vendor.example/v1/messages', {})), null);
});

test('a declared endpoint refuses provider-executed tools and remote or account media', async () => {
  const policy = await declaredPolicy();
  const refused = [
    ['https://claude.vendor.example/v1/messages', { messages: [], tools: [{ type: 'web_search_20250305', name: 'web_search' }] }],
    ['https://claude.vendor.example/v1/messages', { messages: [], mcp_servers: [{ url: 'https://example.com' }] }],
    ['https://claude.vendor.example/v1/messages', { messages: [{ content: [{ type: 'image', source: { type: 'url', url: 'https://example.com/a.png' } }] }] }],
    ['https://claude.vendor.example/v1/messages', { messages: [{ content: [{ type: 'document', source: { type: 'file', file_id: 'f' } }] }] }],
    ['https://codex.vendor.example:8443/v1/responses', { input: [], tools: [{ type: 'web_search' }] }],
    ['https://codex.vendor.example:8443/v1/responses', { input: [{ type: 'input_file', file_id: 'f' }] }],
    ['https://codex.vendor.example:8443/v1/responses', { input: [{ type: 'input_image', image_url: 'https://example.com/a.png' }] }],
    ['https://chat.vendor.example/api/v3/chat/completions', { messages: [], tools: [{ type: 'builtin_function', function: { name: '$web_search' } }] }],
    ['https://chat.vendor.example/api/v3/chat/completions', { messages: [{ content: [{ type: 'image_url', image_url: { url: 'https://example.com/a.png' } }] }] }],
    ['https://chat.vendor.example/api/v3/chat/completions', { messages: [{ content: [{ type: 'file', file_id: 'f' }] }] }],
    ['https://chat.vendor.example/api/v3/chat/completions', { prompt: 'no messages' }],
    ['https://chat.vendor.example/api/v3/chat/completions', null],
  ];
  for (const [url, body] of refused)
    assert.equal((await policy.modelInferenceDecision(call(url, body))).action, 'deny', url + ' ' + JSON.stringify(body));
  const inline = { messages: [{ content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } }] }] };
  assert.equal((await policy.modelInferenceDecision(call('https://chat.vendor.example/api/v3/chat/completions', inline))).action, 'allow');
  const broken = new Request('https://claude.vendor.example/v1/messages', { method: 'POST', body: 'not json' });
  assert.equal((await policy.modelInferenceDecision(broken)).action, 'deny');
});

test('a host with a fixed rule keeps it when it is also declared', async () => {
  process.env.FUNCAD_MODEL_ENDPOINTS = JSON.stringify([{ kind: 'openai_chat', host: 'api.anthropic.com', port: '', prefix: '/v1' }]);
  let policy;
  try { policy = await import('./deepseek-inference-policy.mjs?fixed'); }
  finally { delete process.env.FUNCAD_MODEL_ENDPOINTS; }
  const chat = call('https://api.anthropic.com/v1/chat/completions', { model: 'claude-fable-5-1', messages: [] });
  assert.equal((await policy.modelInferenceDecision(chat)).action, 'deny');
});

test('a malformed declaration is an error, not an endpoint without inspection', async () => {
  const { declaredEndpoints } = await import('./deepseek-inference-policy.mjs');
  assert.deepEqual(declaredEndpoints(undefined), []);
  for (const text of ['{', '{}', '[null]', '[{"kind":"openai_chat","host":"a.example","port":"","prefix":"v1"}]',
                      '[{"kind":"files","host":"a.example","port":"","prefix":""}]',
                      '[{"kind":"openai_chat","host":"*.example","port":"","prefix":""}]',
                      '[{"kind":"openai_chat","host":"a.example","port":"","prefix":"","extra":1}]',
                      '[{"kind":"openai_chat","host":"a.example","port":"","prefix":"/v1/"}]'])
    assert.throws(() => declaredEndpoints(text), undefined, text);
});
