// Real loopback TLS and CONNECT, synthetic credentials only; no model requests.
import assert from 'node:assert/strict';
import * as http from 'node:http';
import * as https from 'node:https';
import * as net from 'node:net';
import * as tls from 'node:tls';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { test } from 'node:test';

const root = resolve(process.argv[2]);
const moduleAt = name => import(pathToFileURL(resolve(root, 'dist/sandbox', name)));
const { createHttpProxyServer } = await moduleAt('http-proxy.js');
const { createMitmCA, disposeMitmCA } = await moduleAt('mitm-ca.js');
const { mintLeafCert } = await moduleAt('mitm-leaf.js');
const { resolveParentProxy } = await moduleAt('parent-proxy.js');
const { createModelAuthHeaders } = await moduleAt('model-auth-headers.mjs');

for (const trustedUpstream of [true, false]) test(`masked TLS uses parent CONNECT; trusted upstream=${trustedUpstream}`, { timeout: 15000 }, async t => {
  const ca = createMitmCA({});
  const otherCa = createMitmCA({});
  const leaf = mintLeafCert(ca, 'approved.invalid');
  const sockets = new Set();
  const track = socket => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); };
  let connects = 0, seen;
  const origin = https.createServer({ cert: leaf.certPem, key: leaf.keyPem }, (req, res) => {
    const chunks = [];
    req.on('data', chunk => chunks.push(chunk));
    req.on('end', () => { seen = { auth: req.headers['x-api-key'], body: Buffer.concat(chunks).toString() }; res.end('UPSTREAM_OK'); });
  });
  const parent = http.createServer();
  parent.on('connect', (req, socket, head) => {
    connects++;
    assert.equal(req.url, `approved.invalid:${origin.address().port}`);
    const upstream = net.connect(origin.address().port, '127.0.0.1');
    track(upstream);
    upstream.on('error', () => socket.destroy());
    upstream.once('connect', () => {
      socket.write('HTTP/1.1 200 Connection Established\r\n\r\n');
      if (head.length) upstream.write(head);
      socket.pipe(upstream).pipe(socket);
    });
    socket.on('close', () => upstream.destroy());
  });
  const listen = server => new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  await listen(origin); await listen(parent);
  const auth = createModelAuthHeaders(headers => { if (headers['x-api-key'] === 'fake_value_test') headers['x-api-key'] = 'synthetic-real-key'; });
  auth.registerMaskedEnv({ KEY: 'fake_value_test' });
  const proxy = createHttpProxyServer({ proxyAuthToken: 'test-session',
    filter: (port, host) => port === origin.address().port && host === 'approved.invalid',
    mitmCA: ca, tlsTerminateUpstreamCA: (trustedUpstream ? ca : otherCa).certPem,
    mutateHeaders: auth.mutateHeaders, getBodySubstitutions: auth.getBodySubstitutions,
    parentProxy: resolveParentProxy({ http: `http://127.0.0.1:${parent.address().port}`, https: `http://127.0.0.1:${parent.address().port}`, noProxy: '' }) });
  for (const server of [origin, parent, proxy]) server.on('connection', track);
  await listen(proxy);
  t.after(async () => {
    for (const socket of sockets) socket.destroy();
    for (const server of [proxy, parent, origin]) await new Promise(resolve => server.close(resolve));
    await disposeMitmCA(ca); await disposeMitmCA(otherCa);
  });
  const body = 'literal fake_value_test stays unchanged';
  const response = await new Promise((resolve, reject) => {
    const req = http.request({ hostname: '127.0.0.1', port: proxy.address().port,
      method: 'CONNECT', path: `approved.invalid:${origin.address().port}`,
      headers: { 'Proxy-Authorization': 'Basic ' + Buffer.from('srt:test-session').toString('base64') } });
    req.on('error', reject);
    req.once('connect', (res, socket, head) => {
      assert.equal(res.statusCode, 200);
      if (head.length) socket.unshift(head);
      const secure = tls.connect({ socket, servername: 'approved.invalid', ca: ca.certPem });
      track(secure);
      let text = '';
      secure.on('error', reject); secure.on('data', chunk => { text += chunk; });
      secure.on('end', () => resolve(text));
      secure.once('secureConnect', () => secure.write(`POST /test HTTP/1.1\r\nHost: approved.invalid\r\nx-api-key: fake_value_test\r\nContent-Length: ${Buffer.byteLength(body)}\r\nConnection: close\r\n\r\n${body}`));
    });
    req.end();
  });
  assert.equal(connects, 1);
  if (trustedUpstream) {
    assert.match(response, /200 OK/); assert.match(response, /UPSTREAM_OK/);
    assert.deepEqual(seen, { auth: 'synthetic-real-key', body });
  } else {
    assert.match(response, /502 Bad Gateway/); assert.equal(seen, undefined);
  }
});
