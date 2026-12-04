// Explicit host-side reuse of pinned SRT proxy/credential components.
// This process never launches a workload or supplies a filesystem sandbox.
import * as fs from 'node:fs';
import * as path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const VERSION = '0.0.77';
const CONTROL_NAMES = new Set([
  'HOME', 'PATH', 'SHELL', 'TMPDIR', 'TMP', 'TEMP', 'NODE_OPTIONS', 'NODE_PATH',
  'LD_PRELOAD', 'LD_LIBRARY_PATH', 'BASH_ENV', 'ENV', 'PYTHONPATH', 'PYTHONHOME',
  'SRT_DEBUG', 'NODE_EXTRA_CA_CERTS', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY',
  'NO_PROXY', 'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy',
]);

export function proxyTlsMode(config) {
  const hasMask = [...(config.credentials?.envVars ?? []), ...(config.credentials?.files ?? [])]
    .some(entry => entry.mode === 'mask');
  const tlsTerminated = config.network.tlsTerminate !== undefined;
  if (config.enableWeakerNestedSandbox !== false || config.network.strictAllowlist !== true ||
      config.credentials?.allowPlaintextInject || config.network.tlsTerminate?.excludeDomains?.length ||
      (hasMask && !tlsTerminated))
    throw new Error('The bridge requires strict allowlisting and TLS termination for masked credentials');
  return tlsTerminated;
}

function explicitCredentials(config, supplied) {
  if (!supplied || typeof supplied !== 'object' || Array.isArray(supplied))
    throw new Error('Credential input must be an explicit string map');
  const declared = new Set();
  for (const entry of config.credentials?.envVars ?? []) {
    if (declared.has(entry.name) || CONTROL_NAMES.has(entry.name))
      throw new Error('Credential environment name is duplicated or controls the broker');
    declared.add(entry.name);
    if (entry.mode === 'mask' && !Object.hasOwn(supplied, entry.name))
      throw new Error('A masked environment credential has no explicit input');
  }
  for (const [name, value] of Object.entries(supplied)) {
    if (!declared.has(name) || typeof value !== 'string' || value.includes('\0'))
      throw new Error('Credential input includes an undeclared or malformed value');
  }
  for (const group of [config.credentials?.files ?? [], config.credentials?.envVars ?? []]) {
    for (const entry of group) {
      if (entry.mode === 'mask' && (entry.extract !== undefined || entry.decode !== undefined)) {
        if (entry.onExtractNoMatch !== undefined && entry.onExtractNoMatch !== 'error')
          throw new Error('Structured masking requires onExtractNoMatch=error');
        entry.onExtractNoMatch = 'error';
      }
    }
  }
  for (const entry of config.credentials?.files ?? []) {
    if (entry.mode === 'mask') {
      if (!path.isAbsolute(entry.path) || !fs.statSync(entry.path).isFile())
        throw new Error('Every masked credential file must be an existing absolute regular file');
      fs.accessSync(entry.path, fs.constants.R_OK);
    }
  }
  const previous = new Map(Object.keys(supplied).map(name => [name, process.env[name]]));
  for (const [name, value] of Object.entries(supplied)) process.env[name] = value;
  let restored = false;
  return () => {
    if (restored) return;
    restored = true;
    for (const [name, value] of previous) {
      if (value === undefined) delete process.env[name];
      else process.env[name] = value;
    }
  };
}

export async function startProxyBridge({ packageDirectory, settings, credentialEnvironment = {},
  guestProxyPort = 3128, guestCaPath = '/run/cadharness/proxy-ca.pem' }) {
  if (process.platform !== 'linux') throw new Error('External sandbox proxy bridge requires Linux');
  if (process.env.SRT_DEBUG) throw new Error('Broker debug logging must be disabled');
  if (!Number.isInteger(guestProxyPort) || guestProxyPort < 1 || guestProxyPort > 65535)
    throw new Error('Guest proxy port is invalid');
  if (!path.posix.isAbsolute(guestCaPath) || guestCaPath.includes('\0'))
    throw new Error('Guest CA path must be absolute');
  const directory = fs.realpathSync(packageDirectory);
  const metadata = JSON.parse(fs.readFileSync(path.join(directory, 'package.json'), 'utf8'));
  if (metadata.name !== '@anthropic-ai/sandbox-runtime' || metadata.version !== VERSION)
    throw new Error('The bridge requires exactly @anthropic-ai/sandbox-runtime 0.0.77');
  const sdk = await import(pathToFileURL(path.join(directory, 'dist/index.js')).href);
  const manager = sdk.SandboxManager;
  if (manager.getModelAuthPolicy?.() !== 'strict-model-auth-headers-v1')
    throw new Error('The reviewed model authentication-header policy is not installed');
  if (typeof manager.initializeProxyOnly !== 'function' ||
      typeof manager.prepareExternalSandboxCredentials !== 'function')
    throw new Error('The reviewed explicit proxy-only patch is not installed');
  const config = sdk.SandboxRuntimeConfigSchema.parse(structuredClone(settings));
  const tlsTerminated = proxyTlsMode(config);
  const { generateProxyEnvVars } = await import(
    pathToFileURL(path.join(directory, 'dist/sandbox/sandbox-utils.js')).href);
  const restoreEnvironment = explicitCredentials(config, credentialEnvironment);
  try {
    await manager.initializeProxyOnly(config);
    const restrictions = manager.prepareExternalSandboxCredentials();
    for (const entry of config.credentials?.envVars ?? []) {
      if (entry.mode === 'mask' && (typeof restrictions.setEnvVars[entry.name] !== 'string' ||
          restrictions.setEnvVars[entry.name] === credentialEnvironment[entry.name]))
        throw new Error('A declared environment credential was not masked');
    }
    for (const entry of config.credentials?.files ?? []) {
      if (entry.mode === 'mask' && !restrictions.maskedFileBinds.some(
          bind => bind.realPath === fs.realpathSync(entry.path)))
        throw new Error('A declared credential file has no masked shadow');
    }
    const ca = manager.getMitmCA();
    const token = manager.getProxyAuthToken();
    const port = manager.getProxyPort();
    if ((tlsTerminated ? !ca?.trustBundlePath : Boolean(ca)) ||
        !token || !Number.isInteger(port) || manager.isSandboxingEnabled())
      throw new Error('Explicit proxy-only broker initialization did not establish the expected state');
    const proxyEnvironment = Object.fromEntries(generateProxyEnvVars(
      guestProxyPort, guestProxyPort, tlsTerminated ? guestCaPath : undefined, token, true,
    ).map(value => {
      const separator = value.indexOf('=');
      return [value.slice(0, separator), value.slice(separator + 1)];
    }));
    const descriptor = {
      schema_version: 1, ready: true, upstream_version: VERSION,
      component_mode: 'proxy_only_external_sandbox',
      credential_injection_policy: manager.getModelAuthPolicy(),
      http_proxy_port: port, socks_proxy_port: manager.getSocksProxyPort(),
      proxy_auth_token: token, tls_terminated: tlsTerminated,
      ca_cert_path: tlsTerminated ? ca.trustBundlePath : null,
      guest_ca_path: tlsTerminated ? guestCaPath : null,
      proxy_environment: proxyEnvironment,
      masked_environment: restrictions.setEnvVars,
      unset_environment: restrictions.unsetEnvVars,
      masked_files: restrictions.maskedFileBinds.map(bind => ({ target: bind.realPath, source: bind.fakePath })),
      deny_read_paths: restrictions.denyReadPaths,
      protocols: tlsTerminated
        ? { mode: 'tls_terminated', tls_alpn: ['http/1.1'], tls_http2: false, tls_websocket: false }
        : { mode: 'opaque_connect', tls_alpn: null, tls_http2: 'passthrough', tls_websocket: 'passthrough' },
    };
    return { descriptor, stop: async () => {
      try { await manager.reset(); } finally { restoreEnvironment(); }
    } };
  } catch (error) {
    try { await manager.reset(); } finally { restoreEnvironment(); }
    throw error;
  }
}

function options(argv) {
  const result = {};
  const supported = new Set(['--package', '--settings', '--descriptor', '--credential-fd',
    '--guest-proxy-port', '--guest-ca-path']);
  for (let i = 0; i < argv.length; i += 2) {
    if (!supported.has(argv[i]) || !argv[i + 1] || Object.hasOwn(result, argv[i]))
      throw new Error('Invalid or repeated bridge option');
    result[argv[i]] = argv[i + 1];
  }
  for (const name of ['--package', '--settings', '--descriptor'])
    if (!result[name]) throw new Error('Required bridge option is missing');
  return result;
}

async function main() {
  const args = options(process.argv.slice(2));
  let supplied = {};
  if (args['--credential-fd'] !== undefined) {
    const fd = Number(args['--credential-fd']);
    if (!Number.isInteger(fd) || fd < 3) throw new Error('Credential descriptor must be >=3');
    try { supplied = JSON.parse(fs.readFileSync(fd, 'utf8')); }
    finally { fs.closeSync(fd); }
  }
  const broker = await startProxyBridge({
    packageDirectory: args['--package'],
    settings: JSON.parse(fs.readFileSync(args['--settings'], 'utf8')),
    credentialEnvironment: supplied,
    guestProxyPort: args['--guest-proxy-port'] ? Number(args['--guest-proxy-port']) : 3128,
    guestCaPath: args['--guest-ca-path'] ?? '/run/cadharness/proxy-ca.pem',
  });
  let stopping = false;
  const stop = async () => {
    if (stopping) return;
    stopping = true;
    const deadline = setTimeout(() => process.exit(1), 3000);
    try { await broker.stop(); clearTimeout(deadline); process.exit(0); }
    catch { process.exit(1); }
  };
  process.stdin.on('end', stop);
  process.stdin.on('error', stop);
  process.once('SIGTERM', stop);
  process.once('SIGINT', stop);
  process.stdin.resume();
  try {
    fs.writeFileSync(args['--descriptor'], JSON.stringify(broker.descriptor, null, 2) + '\n',
      { encoding: 'utf8', flag: 'wx', mode: 0o600 });
  } catch (error) {
    await broker.stop();
    throw error;
  }
  // Descriptor is a private controller capability, never ordinary stdout/logs.
  process.stdout.write('{"ready":true,"component_mode":"proxy_only_external_sandbox"}\n');
}

if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url))) {
  main().catch(error => {
    process.stderr.write(JSON.stringify({ status: 'failed', error_type: error?.name ?? 'Error' }) + '\n');
    process.exit(1);
  });
}
