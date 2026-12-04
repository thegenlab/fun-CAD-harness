// Fake-only component probe. This does not claim an end-to-end online agent run.
import * as fs from 'node:fs';
import * as path from 'node:path';
import { pathToFileURL } from 'node:url';
import { startProxyBridge } from './proxy_bridge.mjs';

const packageDirectory = process.argv[2];
if (!packageDirectory) throw new Error('Pass the reviewed patched SRT package directory');
const name = 'FAKE_PROXY_ONLY_PROBE_KEY';
const value = 'FAKE_PROXY_ONLY_PROBE_VALUE';
const previous = process.env[name];
const checks = {};
const broker = await startProxyBridge({ packageDirectory,
  settings: {
    filesystem: { denyRead: ['/'], allowRead: [], allowWrite: [], denyWrite: [] },
    network: { allowedDomains: ['example.invalid'], deniedDomains: [], strictAllowlist: true, tlsTerminate: {} },
    credentials: { envVars: [{ name, mode: 'mask', injectHosts: ['example.invalid'] }], allowPlaintextInject: false },
    enableWeakerNestedSandbox: false,
    ...(process.argv[3] ? { socatPath: process.argv[3] } : {}),
  }, credentialEnvironment: { [name]: value },
});
try {
  const { descriptor } = broker;
  checks.masked_environment = Boolean(descriptor.masked_environment[name]) && descriptor.masked_environment[name] !== value;
  checks.no_raw_value_in_descriptor = !JSON.stringify(descriptor).includes(value);
  checks.public_ca_exists = fs.statSync(descriptor.ca_cert_path).isFile();
  checks.tls_termination_explicit = descriptor.tls_terminated === true;
  checks.single_mux_port = descriptor.http_proxy_port === descriptor.socks_proxy_port;
  checks.protocol_limits_explicit = descriptor.protocols.tls_http2 === false && descriptor.protocols.tls_websocket === false;
  const { SandboxManager } = await import(pathToFileURL(path.join(packageDirectory, 'dist/index.js')).href);
  const { matchesDomainPattern } = await import(pathToFileURL(path.join(packageDirectory, 'dist/sandbox/domain-pattern.js')).href);
  const allowed = { authorization: 'Bearer ' + descriptor.masked_environment[name] };
  const denied = { ...allowed };
  SandboxManager.getSentinelRegistry().substituteInHeaders(allowed, 'example.invalid', matchesDomainPattern);
  SandboxManager.getSentinelRegistry().substituteInHeaders(denied, 'elsewhere.invalid', matchesDomainPattern);
  checks.stock_injector_approved_host = allowed.authorization === 'Bearer ' + value;
  checks.stock_injector_other_host_keeps_sentinel = denied.authorization !== allowed.authorization;
  checks.no_filesystem_claim = SandboxManager.isSandboxingEnabled() === false;
  try { await SandboxManager.wrapWithSandbox('true'); checks.wrapper_refused = false; }
  catch { checks.wrapper_refused = true; }
} finally {
  await broker.stop();
}
checks.credential_environment_restored = process.env[name] === previous;
const passed = Object.values(checks).every(Boolean);
console.log(JSON.stringify({ schema_version: 1, scope: 'fake-only stock-component probe; no outbound request', passed, checks }));
process.exitCode = passed ? 0 : 1;
