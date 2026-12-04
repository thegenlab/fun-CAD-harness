// strict-deepseek-inference-only-v1: no account-scoped Files or external sources.
// The original DSH adapter falls back to inline images if Files is unavailable.
import { zstdDecompress } from 'node:zlib';
import { promisify } from 'node:util';

const decodeZstd = promisify(zstdDecompress);

async function codexJson(request) {
  const encoding = (request.headers.get('content-encoding') || 'identity').trim().toLowerCase();
  if (encoding === 'identity') return request.json();
  if (encoding !== 'zstd') throw new Error('Unsupported Codex request encoding');
  // Original Codex compresses ChatGPT requests. Inspect a decoded copy while
  // the proxy forwards the original compressed stream and headers unchanged.
  const decoded = await decodeZstd(Buffer.from(await request.arrayBuffer()), {
    maxOutputLength: 256 * 1024 * 1024,
  });
  return JSON.parse(decoded.toString('utf8'));
}

export function isModelHost(host) {
  const name = host.toLowerCase().replace(/\.$/, '');
  return ['api.deepseek.com', 'chatgpt.com', 'api.openai.com', 'auth.openai.com', 'api.kimi.com', 'auth.kimi.com', 'api.moonshot.cn',
    ...Object.keys(CCPOOL_GATEWAYS)].includes(name) || DECLARED.some(endpoint => endpoint.host === name);
}

export async function deepSeekInferenceDecision(request) {
  const url = new URL(request.url);
  if (url.hostname.replace(/\.$/, '') !== 'api.deepseek.com') return null;
  const deny = reason => ({ action: 'deny', reason });
  if (url.protocol !== 'https:' || request.method !== 'POST' || url.search ||
      url.pathname !== '/anthropic/v1/messages')
    return deny('Only DeepSeek Messages inference is allowed; account Files and other endpoints are unavailable');
  let body;
  try { body = await request.json(); }
  catch { return deny('DeepSeek inference requires a JSON request'); }
  function externalReference(value) {
    if (value === null || typeof value !== 'object') return false;
    if (Object.hasOwn(value, 'file_id')) return true;
    if ((value.type === 'image' || value.type === 'document') &&
        value.source?.type !== 'base64') return true;
    return Object.values(value).some(externalReference);
  }
  // Native DSH logs also contain its internal image/attachment event format.
  // Only model-visible Messages content is an external retrieval surface.
  if (externalReference(body?.messages) || externalReference(body?.system))
    return deny('Provider file IDs and remote image/document sources are unavailable; supply own inline images');
  return { action: 'allow' };
}

// strict-kimi-inference-only-v1: the Kimi login reaches only chat inference and its
// own token renewal. Web search/fetch share the inference host, so they are denied
// by path; server-side tools and remote/account media are denied in the body.
export const KIMI_RELAY_HOST = 'relay.example.com';
export const KIMI_RELAY_MODEL = 'kimi-k3';
// The relay host has one role per installed runtime, because the policy sees hosts, not clients: 'messages'
// (Claude Messages for the gateway clients; the default) or 'kimi-chat' (the Kimi runtime's copy sets this:
// only kimi-k3 chat completions, and no Messages route, so a Kimi turn cannot reach another model there).
export const UU_RELAY_ROLE = 'messages';
export async function kimiInferenceDecision(request) {
  const url = new URL(request.url);
  const host = url.hostname.replace(/\.$/, '');
  if (host !== 'api.kimi.com' && host !== 'auth.kimi.com' && host !== 'api.moonshot.cn' && host !== KIMI_RELAY_HOST) return null;
  const deny = reason => ({ action: 'deny', reason });
  if (host === KIMI_RELAY_HOST && UU_RELAY_ROLE !== 'kimi-chat')
    return deny('The relay carries no Kimi route in this runtime');
  if (url.protocol !== 'https:' || url.port !== '' || url.search || request.method !== 'POST')
    return deny('Kimi services require plain HTTPS POST requests');
  if (host === 'auth.kimi.com')
    return url.pathname === '/api/oauth/token' ? { action: 'allow' }
      : deny('Only Kimi OAuth token renewal is allowed on the account host');
  // Moonshot open platform (API key) and the API relay's OpenAI-compatible route: only chat completions.
  if (url.pathname !== (host === 'api.kimi.com' ? '/coding/v1/chat/completions' : '/v1/chat/completions'))
    return deny('Only Kimi chat inference is allowed; search, fetch, files and account endpoints are unavailable');
  let body;
  try { body = await request.json(); }
  catch { return deny('Kimi inference requires a JSON request'); }
  // The relay key also serves other models: only the experiment's Kimi model may be requested through it.
  if (host === KIMI_RELAY_HOST && body?.model !== KIMI_RELAY_MODEL)
    return deny('Only the experiment Kimi model is available through the relay');
  if (!Array.isArray(body?.messages)) return deny('Kimi inference requires chat messages');
  if (chatServerTools(body.tools))
    return deny('Server-side Kimi tools (for example $web_search) are unavailable');
  if (chatExternal(body.messages)) return deny('Remote or account media are unavailable; supply own inline media');
  return { action: 'allow' };
}
// Chat Completions: client tools are functions; a file reference or a media URL that is not inline data is
// fetched by the provider.
function chatServerTools(tools) {
  return tools !== undefined && (!Array.isArray(tools) || tools.some(tool => tool?.type !== 'function'));
}
function chatExternal(value) {
  if (value === null || typeof value !== 'object') return false;
  if (Object.hasOwn(value, 'file_id') || value.type === 'file') return true;
  for (const kind of ['image_url', 'video_url']) {
    const media = value[kind];
    if (value.type === kind && !String((typeof media === 'string' ? media : media?.url) ?? '').startsWith('data:'))
      return true;
  }
  return Object.values(value).some(chatExternal);
}

// strict-ccpool-inference-only-v1: the gateway gateway token reaches only Messages
// inference for the experiment's model, with no server-side tools (web search,
// fetch, code execution) or remote/account media.
// Experiment model gateways and their only port ('' = HTTPS default): gateway and the API relay.
export const CCPOOL_GATEWAYS = { '192.0.2.10': '3000', 'relay.example.com': '', 'api.anthropic.com': '', 'relay2.example.com': '' };
export const CCPOOL_MODELS = new Set(['claude-fable-5-1']);
export const CCPOOL_EFFORT = 'high';
export async function ccPoolInferenceDecision(request) {
  const url = new URL(request.url);
  const host = url.hostname.replace(/\.$/, '');
  if (!Object.hasOwn(CCPOOL_GATEWAYS, host)) return null;
  if (host === KIMI_RELAY_HOST && UU_RELAY_ROLE === 'kimi-chat') return kimiInferenceDecision(request);
  const deny = reason => ({ action: 'deny', reason });
  // Claude Code marks beta requests with exactly '?beta=true'; any other query is refused.
  if (url.port !== CCPOOL_GATEWAYS[host] || (host !== '192.0.2.10' && url.protocol !== 'https:') ||
      !['', '?beta=true'].includes(url.search) || request.method !== 'POST' ||
      !['/v1/messages', '/v1/messages/count_tokens'].includes(url.pathname))
    return deny('Only gateway Messages inference is allowed; other gateway endpoints are unavailable');
  let body;
  try { body = await request.json(); }
  catch { return deny('gateway inference requires a JSON request'); }
  if (!CCPOOL_MODELS.has(body?.model)) return deny('Only the experiment model is available through the gateway');
  // Inference must run at the experiment's effort; token counting carries no effort.
  if (url.pathname === '/v1/messages' && body.output_config?.effort !== CCPOOL_EFFORT)
    return deny('Only the experiment effort is available through the gateway');
  const issue = messagesIssue(body);
  return issue ? deny(issue) : { action: 'allow' };
}
// Messages: what a request must not carry whatever the model, or null.
function messagesIssue(body) {
  if (body.mcp_servers !== undefined || body.container !== undefined)
    return 'Server-side MCP and containers are unavailable';
  // Client tools have no type or 'custom'; typed tools are provider-executed (search, fetch, code).
  if (body.tools !== undefined && (!Array.isArray(body.tools) ||
      body.tools.some(tool => tool?.type !== undefined && tool.type !== 'custom')))
    return 'Server-side tools (web search, web fetch, code execution) are unavailable';
  function external(value) {
    if (value === null || typeof value !== 'object') return false;
    if (Object.hasOwn(value, 'file_id')) return true;
    if ((value.type === 'image' || value.type === 'document') && value.source?.type !== 'base64'
        && value.source?.type !== 'text' && value.source?.type !== 'content') return true;
    return Object.values(value).some(external);
  }
  if (external(body.messages) || external(body.system))
    return 'Provider files and remote media are unavailable; supply own inline media';
  return null;
}

// Codex OAuth grants must not become access to account conversation archives.
export async function modelInferenceDecision(request) {
  const ccpool = await ccPoolInferenceDecision(request.clone());
  if (ccpool !== null) return ccpool;
  const url = new URL(request.url);
  const host = url.hostname.replace(/\.$/, '');
  if (host === 'api.deepseek.com') return deepSeekInferenceDecision(request);
  if (host === 'api.kimi.com' || host === 'auth.kimi.com' || host === 'api.moonshot.cn') return kimiInferenceDecision(request);
  if (!['chatgpt.com', 'api.openai.com', 'auth.openai.com'].includes(host)) return declaredEndpointDecision(request);
  const deny = reason => ({ action: 'deny', reason });
  const path = url.pathname;
  const method = request.method;
  if (url.protocol !== 'https:') return deny('Model services require HTTPS');
  if (host === 'auth.openai.com' && path === '/oauth/token' && method === 'POST')
    return { action: 'allow' };
  const prefix = host === 'chatgpt.com' ? '/backend-api/codex' : host === 'api.openai.com' ? '/v1' : '';
  if (prefix && method === 'GET' && path === prefix + '/models') return { action: 'allow' };
  // Codex releases since 0.16x ask which backend serves the login's workspace before their first request
  // ("workspace routing discovery") and stop the turn when that is refused. It reads the account's
  // workspaces and plan, nothing of its conversations or files.
  if (host === 'chatgpt.com' && method === 'GET' && path === '/backend-api/wham/accounts/check')
    return { action: 'allow' };
  if (!prefix || method !== 'POST' || ![prefix + '/responses', prefix + '/responses/compact'].includes(path))
    return deny('Only Codex inference and model metadata are allowed; account archives and Files are unavailable');
  let body;
  try { body = await codexJson(request); }
  catch { return deny('Codex inference requires valid identity or zstd JSON within the inspection limit'); }
  if (responsesExternal(body))
    return deny('Codex external retrieval is unavailable; supply own inline inputs');
  return { action: 'allow' };
}
// Responses: provider files, remote images and provider-executed tools.
function responsesExternal(body) {
  function externalInput(value) {
    if (value === null || typeof value !== 'object') return false;
    if (Object.hasOwn(value, 'file_id') || value.type === 'input_file') return true;
    if (value.type === 'input_image' && !value.image_url?.startsWith('data:')) return true;
    return Object.values(value).some(externalInput);
  }
  function externalTools(tools) {
    return tools?.some(tool => !['function', 'custom', 'namespace'].includes(tool.type)
      || tool.type === 'namespace' && externalTools(tool.tools));
  }
  return externalInput(body?.input) || externalTools(body?.tools);
}

// strict-declared-endpoint-inference-only-v1: a model endpoint the owner of the installation named (bench
// setup --api-base, or an agent adapter's model_api) together with the interface it speaks. The Harness
// passes the declarations of a turn to this process in FUNCAD_MODEL_ENDPOINTS. Only inference in that
// interface passes: no other path of the host, no provider-executed tool, no remote or account media. The
// model is the owner's choice and is not pinned. A host with a fixed rule above keeps that rule.
const ENDPOINT_PATHS = {
  anthropic_messages: { POST: ['/v1/messages', '/v1/messages/count_tokens'], GET: [] },
  openai_responses: { POST: ['/responses', '/responses/compact'], GET: ['/models'] },
  openai_chat: { POST: ['/chat/completions'], GET: ['/models'] },
};
export function declaredEndpoints(text) {
  if (text === undefined || text === '') return [];
  const rows = JSON.parse(text);
  if (!Array.isArray(rows)) throw new Error('FUNCAD_MODEL_ENDPOINTS must be a list');
  return rows.map(row => {
    const { kind, host, port, prefix } = row ?? {};
    if (!Object.hasOwn(ENDPOINT_PATHS, kind) || typeof host !== 'string' || !/^[0-9a-z.-]+$/.test(host) ||
        typeof port !== 'string' || !/^[0-9]*$/.test(port) || typeof prefix !== 'string' ||
        !/^(\/[A-Za-z0-9._~-]+)*$/.test(prefix) || Object.keys(row).length !== 4)
      throw new Error('Invalid declared model endpoint');
    return { kind, host, port, prefix };
  });
}
// A malformed declaration stops the proxy at start: no turn runs with an endpoint that is not inspected.
const DECLARED = declaredEndpoints(process.env.FUNCAD_MODEL_ENDPOINTS);
export async function declaredEndpointDecision(request, endpoints = DECLARED) {
  const url = new URL(request.url);
  const host = url.hostname.replace(/\.$/, '');
  const endpoint = endpoints.find(row => row.host === host);
  if (endpoint === undefined) return null;
  const deny = reason => ({ action: 'deny', reason });
  const paths = ENDPOINT_PATHS[endpoint.kind];
  const path = url.pathname.startsWith(endpoint.prefix + '/') ? url.pathname.slice(endpoint.prefix.length) : null;
  // Claude Code marks beta requests with exactly '?beta=true'; any other query of an inference request is
  // refused. The model list carries no request content, and clients add their version to it (Codex:
  // ?client_version=...), as the fixed rules also let them.
  const queries = endpoint.kind === 'anthropic_messages' ? ['', '?beta=true'] : [''];
  if (url.protocol !== 'https:' || url.port !== endpoint.port || !(paths[request.method] ?? []).includes(path) ||
      (request.method !== 'GET' && !queries.includes(url.search)))
    return deny('Only model inference is allowed on a declared endpoint; its other paths are unavailable');
  if (request.method === 'GET') return { action: 'allow' };
  let body;
  try { body = endpoint.kind === 'openai_responses' ? await codexJson(request) : await request.json(); }
  catch { return deny('Model inference requires a JSON request'); }
  if (body === null || typeof body !== 'object') return deny('Model inference requires a JSON object');
  if (endpoint.kind === 'anthropic_messages') {
    const issue = messagesIssue(body);
    return issue ? deny(issue) : { action: 'allow' };
  }
  if (endpoint.kind === 'openai_responses')
    return responsesExternal(body) ? deny('External retrieval is unavailable; supply own inline inputs')
      : { action: 'allow' };
  if (!Array.isArray(body.messages)) return deny('Chat inference requires messages');
  if (chatServerTools(body.tools)) return deny('Server-side tools (for example web search) are unavailable');
  if (chatExternal(body.messages)) return deny('Remote or account media are unavailable; supply own inline media');
  return { action: 'allow' };
}
