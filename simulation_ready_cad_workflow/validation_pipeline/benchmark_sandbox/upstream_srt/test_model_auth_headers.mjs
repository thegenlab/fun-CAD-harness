// Fake-only, offline checks against the pinned upstream implementation.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { Readable } from 'node:stream';
import { test } from 'node:test';
import { pathToFileURL } from 'node:url';
import { createModelAuthHeaders, MODEL_AUTH_POLICY } from './model-auth-headers.mjs';

if (!process.argv[2]) throw new Error('Usage: node test_model_auth_headers.mjs <SRT-package>');
const packageRoot = resolve(process.argv[2]);
assert.equal(JSON.parse(readFileSync(resolve(packageRoot, 'package.json'))).version, '0.0.77');
const upstream = name => import(pathToFileURL(resolve(packageRoot, 'dist/sandbox', name)));
const { SentinelRegistry } = await upstream('credential-sentinel.js');
const { buildMaskedEnvVars } = await upstream('credential-mask-env.js');
const { matchesDomainPattern } = await upstream('domain-pattern.js');
const { prepareBodySubstitution } = await upstream('body-substitution.js');
const rawKey = 'unit-test-only-raw-key-do-not-use';
const rawClaim = 'unit-test-only-private-subject';
const rawJwt = [
  Buffer.from(JSON.stringify({ alg: 'HS256', typ: 'JWT' })).toString('base64url'),
  Buffer.from(JSON.stringify({ sub: rawClaim, exp: 4000000000 })).toString('base64url'),
  Buffer.from('unit-test-only-signature').toString('base64url'),
].join('.');

function fixture() {
  const registry = new SentinelRegistry();
  const calls = [];
  const guard = createModelAuthHeaders((headers, host) => {
    calls.push({ names: Object.keys(headers), host });
    registry.substituteInHeaders(headers, host, matchesDomainPattern);
  });
  const { setEnvVars } = buildMaskedEnvVars([
    { name: 'TEST_KEY', mode: 'mask', injectHosts: ['model.example.test'] },
    { name: 'TEST_JWT', mode: 'mask', decode: 'jwt', maskClaims: ['sub'], injectHosts: ['chat.example.test'] },
    { name: 'TEST_REFRESH', mode: 'mask', injectHosts: [] },
  ], [], registry, { TEST_KEY: rawKey, TEST_JWT: rawJwt, TEST_REFRESH: 'unit-test-only-refresh' });
  guard.registerMaskedEnv(setEnvVars);
  return { guard, registry, calls, ...setEnvVars };
}

test('only exact Bearer and x-api-key values reach the stock host gate', () => {
  const f = fixture();
  assert.equal(f.guard.getPolicy(), MODEL_AUTH_POLICY);
  const headers = { Authorization: `Bearer ${f.TEST_KEY}`, 'X-Api-Key': f.TEST_KEY, 'X-Untrusted': f.TEST_KEY };
  f.guard.mutateHeaders(headers, 'model.example.test');
  assert.deepEqual(headers, { Authorization: `Bearer ${rawKey}`, 'X-Api-Key': rawKey, 'X-Untrusted': f.TEST_KEY });
  assert.deepEqual(f.calls.map(call => call.names), [['Authorization'], ['X-Api-Key']]);
});

test('prefixes, suffixes, other schemes, arrays and claim/file aliases stay unchanged', () => {
  const f = fixture();
  const claim = JSON.parse(Buffer.from(f.TEST_JWT.split('.')[1], 'base64url')).sub;
  const fileAlias = f.registry.register('file:/fake-test-auth.json', 'unit-test-only-file-key', ['model.example.test']);
  for (const credential of [claim, fileAlias, `prefix${f.TEST_KEY}`, `${f.TEST_KEY}suffix`, `${f.TEST_KEY} ${f.TEST_KEY}`]) {
    const headers = { authorization: `Bearer ${credential}`, 'x-api-key': credential };
    const before = structuredClone(headers);
    f.guard.mutateHeaders(headers, 'model.example.test');
    assert.deepEqual(headers, before);
  }
  for (const value of [`Basic ${f.TEST_KEY}`, `bearer ${f.TEST_KEY}`, `Bearer  ${f.TEST_KEY}`, `Bearer ${f.TEST_KEY} `, [`Bearer ${f.TEST_KEY}`]]) {
    const headers = { authorization: value };
    const before = structuredClone(headers);
    f.guard.mutateHeaders(headers, 'model.example.test');
    assert.deepEqual(headers, before);
  }
  assert.deepEqual(f.calls, []);
});

test('whole JWT substitutes while its claim sentinel does not', () => {
  const f = fixture();
  const claim = JSON.parse(Buffer.from(f.TEST_JWT.split('.')[1], 'base64url')).sub;
  const headers = { authorization: `Bearer ${f.TEST_JWT}`, 'x-api-key': claim, 'x-untrusted': f.TEST_JWT };
  f.guard.mutateHeaders(headers, 'chat.example.test');
  assert.deepEqual(headers, { authorization: `Bearer ${rawJwt}`, 'x-api-key': claim, 'x-untrusted': f.TEST_JWT });
});

test('per-credential destination restrictions and empty injectHosts remain effective', () => {
  const f = fixture();
  for (const [credential, host] of [[f.TEST_KEY, 'chat.example.test'], [f.TEST_KEY, 'evil.example.test'], [f.TEST_JWT, 'model.example.test'], [f.TEST_REFRESH, 'model.example.test']]) {
    const headers = { authorization: `Bearer ${credential}`, 'x-api-key': credential, host: 'model.example.test' };
    const before = structuredClone(headers);
    f.guard.mutateHeaders(headers, host);
    assert.deepEqual(headers, before);
  }
});

test('prompt bodies retain exact bytes and framing, with no raw fake secret introduced', async () => {
  const f = fixture();
  const claim = JSON.parse(Buffer.from(f.TEST_JWT.split('.')[1], 'base64url')).sub;
  const body = Buffer.from(JSON.stringify({ input: `Echo ${f.TEST_KEY} ${f.TEST_JWT} ${claim} exactly.`, nested: [f.TEST_REFRESH] }));
  for (const host of ['model.example.test', 'chat.example.test']) {
    assert.deepEqual(f.guard.getBodySubstitutions(host), []);
    const headers = { 'content-length': String(body.length) };
    const transform = prepareBodySubstitution(f.guard.getBodySubstitutions, { method: 'POST', headers }, headers, host);
    assert.equal(transform, undefined);
    assert.deepEqual(headers, { 'content-length': String(body.length) });
    const stream = Readable.from([body.subarray(0, 21), body.subarray(21)]);
    const chunks = [];
    for await (const chunk of transform ? stream.pipe(transform) : stream) chunks.push(chunk);
    const forwarded = Buffer.concat(chunks);
    assert.deepEqual(forwarded, body);
    for (const raw of [rawKey, rawJwt, rawClaim, 'unit-test-only-refresh']) assert.equal(forwarded.includes(raw), false);
  }
});

test('registration replacement and reset revoke previously eligible masks', () => {
  const f = fixture();
  f.guard.registerMaskedEnv({ JWT: f.TEST_JWT });
  const old = { authorization: `Bearer ${f.TEST_KEY}` };
  f.guard.mutateHeaders(old, 'model.example.test');
  assert.equal(old.authorization, `Bearer ${f.TEST_KEY}`);
  f.guard.clear();
  const current = { authorization: `Bearer ${f.TEST_JWT}` };
  f.guard.mutateHeaders(current, 'chat.example.test');
  assert.equal(current.authorization, `Bearer ${f.TEST_JWT}`);
});

// Apply the reviewed patch in memory; never alter the supplied package.
function patchedManager() {
  const source = readFileSync(resolve(packageRoot, 'dist/sandbox/sandbox-manager.js'), 'utf8').replaceAll('\r\n', '\n');
  if (source.includes('getModelAuthPolicy: modelAuthHeaders.getPolicy')) return source;
  const patch = readFileSync(new URL('./model-auth-headers.patch', import.meta.url), 'utf8').replaceAll('\r\n', '\n');
  let output = source;
  for (const hunk of patch.split(/^@@[^\n]*\n/m).slice(1)) {
    const lines = hunk.trimEnd().split('\n');
    const before = lines.filter(line => line[0] === ' ' || line[0] === '-').map(line => line.slice(1)).join('\n');
    const after = lines.filter(line => line[0] === ' ' || line[0] === '+').map(line => line.slice(1)).join('\n');
    assert.equal(output.split(before).length, 2, 'Each patch hunk must match once');
    output = output.replace(before, after);
  }
  return output;
}

test('shared manager mux disables plaintext, body and SigV4 injection even if opted in', async () => {
  const source = patchedManager();
  const start = source.indexOf('async function startMuxProxyServer(');
  const end = source.indexOf('// ============================================================================', start);
  const f = fixture();
  let options;
  const stop = new Error('captured before opening any socket');
  const bindings = {
    createHttpProxyServer: value => { options = value; throw stop; },
    modelAuthHeaders: f.guard,
    config: { credentials: { allowPlaintextInject: true }, network: {} },
    getMitmSocketPath: undefined, mitmCA: undefined, shouldTerminateTLSForHost: undefined,
    parentProxy: undefined, directLookup: undefined, proxyAuthToken: undefined,
  };
  const startMux = new Function(...Object.keys(bindings), `${source.slice(start, end)}; return startMuxProxyServer;`)(...Object.values(bindings));
  await assert.rejects(startMux(), error => error === stop);
  assert.equal(options.mutateHeaders, f.guard.mutateHeaders);
  assert.equal(options.mutateHeadersPlaintext, undefined);
  assert.equal(options.getBodySubstitutionsPlaintext, undefined);
  assert.deepEqual(options.getBodySubstitutions('model.example.test'), []);
  assert.equal(options.planSigv4, undefined);
  assert.match(source, /getModelAuthPolicy: modelAuthHeaders\.getPolicy/);
  assert.match(source, /modelAuthHeaders\.registerMaskedEnv\(setEnvVars\)/);
});
