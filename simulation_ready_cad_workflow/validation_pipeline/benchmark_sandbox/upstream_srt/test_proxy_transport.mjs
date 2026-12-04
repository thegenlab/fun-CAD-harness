// Synthetic configuration and loopback-only transport checks. No model calls.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as http from 'node:http';
import * as net from 'node:net';
import { resolve } from 'node:path';
import { test } from 'node:test';
import { pathToFileURL } from 'node:url';
import { runInNewContext } from 'node:vm';
import { proxyTlsMode } from './proxy_bridge.mjs';

if (!process.argv[2]) throw new Error('Usage: node test_proxy_transport.mjs <SRT-package>');
const packageRoot = resolve(process.argv[2]);
assert.equal(JSON.parse(readFileSync(resolve(packageRoot, 'package.json'))).version, '0.0.77');
const base = { enableWeakerNestedSandbox: false,
  network: { strictAllowlist: true, allowedDomains: ['approved.invalid'], deniedDomains: [] } };

test('unmasked and deny-only clients keep opaque TLS; masking requires termination', () => {
  assert.equal(proxyTlsMode(base), false);
  assert.equal(proxyTlsMode({ ...base, credentials: { envVars: [{ name: 'UNUSED', mode: 'deny' }] } }), false);
  for (const group of ['envVars', 'files']) {
    const credentials = { [group]: [{ mode: 'mask' }] };
    assert.throws(() => proxyTlsMode({ ...base, credentials }), /TLS termination/);
    assert.equal(proxyTlsMode({ ...base, credentials, network: { ...base.network, tlsTerminate: {} } }), true);
  }
});

test('opaque transport retains strict allowlisting and refuses plaintext substitution', () => {
  for (const config of [
    { ...base, enableWeakerNestedSandbox: true },
    { ...base, network: { ...base.network, strictAllowlist: false } },
    { ...base, credentials: { allowPlaintextInject: true } },
    { ...base, network: { ...base.network, tlsTerminate: { excludeDomains: ['approved.invalid'] } } },
  ]) assert.throws(() => proxyTlsMode(config));
});

test('the installed initializer skips CA creation only for unmasked opaque transport', async () => {
  const source = readFileSync(resolve(packageRoot, 'dist/sandbox/sandbox-manager.js'), 'utf8');
  const start = source.indexOf('async function initializeProxyOnly(');
  const end = source.indexOf('function prepareExternalSandboxCredentials(', start);
  assert.ok(start > 0 && end > start);
  function fixture() {
    let caCalls = 0;
    const context = { config: undefined, initializationPromise: undefined,
      getPlatform: () => 'linux', whichSync: () => '/synthetic/socat',
      fs: { constants: { X_OK: 1 }, accessSync() {} }, registerCleanup() {},
      resolveParentProxy: () => undefined, createResolvedAddressGuard: () => ({}),
      createMitmCA: () => { caCalls += 1; return { trustBundlePath: '/synthetic/ca.pem' }; },
      randomBytes: () => ({ toString: () => 'synthetic-session-token' }),
      startMuxProxyServer: async () => 12345, reset: async () => {},
    };
    const initialize = runInNewContext(source.slice(start, end) + '\ninitializeProxyOnly', context);
    return { initialize, context, caCalls: () => caCalls };
  }
  const opaque = fixture();
  await opaque.initialize(base);
  assert.equal(opaque.caCalls(), 0);
  assert.equal(opaque.context.mitmCA, undefined);
  assert.equal(opaque.context.managerContext.httpProxyPort, 12345);
  const maskedConfig = { ...base, credentials: { envVars: [{ mode: 'mask' }] } };
  await assert.rejects(fixture().initialize(maskedConfig), /TLS for masked/);
  const masked = fixture();
  await masked.initialize({ ...maskedConfig, network: { ...base.network, tlsTerminate: {} } });
  assert.equal(masked.caCalls(), 1);
});

test('stock opaque CONNECT preserves binary bytes and enforces destination and session token', async t => {
  const { createHttpProxyServer } = await import(pathToFileURL(resolve(packageRoot, 'dist/sandbox/http-proxy.js')));
  const sockets = new Set();
  const track = socket => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); };
  const sink = net.createServer(socket => { track(socket); socket.pipe(socket); });
  await new Promise(resolve => sink.listen(0, '127.0.0.1', resolve));
  const destinationPort = sink.address().port;
  const proxy = createHttpProxyServer({
    proxyAuthToken: 'synthetic-session-token',
    filter: (port, host) => port === destinationPort && host === 'approved.invalid',
    lookupFor: () => (_host, options, callback) => {
      if (typeof options === 'function') { callback = options; options = {}; }
      callback(null, options?.all ? [{ address: '127.0.0.1', family: 4 }] : '127.0.0.1', 4);
    },
  });
  proxy.on('connection', track);
  await new Promise(resolve => proxy.listen(0, '127.0.0.1', resolve));
  t.after(async () => {
    for (const socket of sockets) socket.destroy();
    await Promise.all([proxy, sink].map(server => new Promise(resolve => server.close(resolve))));
  });
  async function connect(host, authenticate = true) {
    return new Promise((resolve, reject) => {
      const request = http.request({ host: '127.0.0.1', port: proxy.address().port,
        method: 'CONNECT', path: `${host}:${destinationPort}`,
        headers: authenticate ? { 'Proxy-Authorization': 'Basic ' +
          Buffer.from('srt:synthetic-session-token').toString('base64') } : {} });
      request.once('connect', (response, socket, head) => { track(socket); resolve({ response, socket, head }); });
      request.once('error', reject);
      request.setTimeout(2000, () => request.destroy(new Error('Synthetic CONNECT timed out')));
      request.end();
    });
  }
  const allowed = await connect('approved.invalid');
  assert.equal(allowed.response.statusCode, 200);
  assert.equal(allowed.head.length, 0);
  // TLS-like binary bytes, HTTP/2 preface and WebSocket-like bytes must stay opaque.
  const payload = Buffer.concat([Buffer.from([22, 3, 3, 0, 4, 0, 255, 128, 1]),
    Buffer.from('PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n'), Buffer.from([0x82, 2, 0, 255])]);
  const echoed = new Promise((resolve, reject) => {
    let data = Buffer.alloc(0);
    allowed.socket.on('data', chunk => { data = Buffer.concat([data, chunk]); if (data.length >= payload.length) resolve(data); });
    allowed.socket.once('error', reject);
    allowed.socket.setTimeout(2000, () => reject(new Error('Synthetic byte echo timed out')));
  });
  allowed.socket.write(payload);
  assert.deepEqual(await echoed, payload);
  allowed.socket.destroy();
  const denied = await connect('unapproved.invalid');
  assert.equal(denied.response.statusCode, 403); denied.socket.destroy();
  const unauthenticated = await connect('approved.invalid', false);
  assert.equal(unauthenticated.response.statusCode, 407); unauthenticated.socket.destroy();
});
