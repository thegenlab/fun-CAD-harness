# Explicit SRT proxy components for an external sandbox

Where requests leave through a parent proxy, also apply `tls-parent-proxy.patch`
after the existing patches below. Stock 0.0.77's terminated TLS leg does not honor its parent
proxy. The patch adds that route without changing authentication-header/body
policy or TLS verification. `test_tls_parent_proxy.mjs` exercises a real loopback
TLS origin through parent CONNECT, including invalid-certificate rejection.

Apply `model-connect-tls.patch` last (it edits lines `tls-parent-proxy.patch` leaves
in `http-proxy.js`). Stock 0.0.77 passes a CONNECT stream that does not start with a
TLS hello it recognises as an opaque tunnel; for a model host that would be an
uninspected route (plain HTTP on another port, an unusual record version). The patch
closes such a stream for every host the inference policy knows. The launcher refuses
a runtime without it. `install_runtime.py` holds the whole recipe in order.

This adapter reuses the pinned `@anthropic-ai/sandbox-runtime` **0.0.77** HTTP/SOCKS
multiplexer, domain filtering, resolved-address guard, TLS termination, credential
sentinels and masked-file store. It supplies no filesystem or process sandbox and
cannot launch a command. The external NsJail adapter must establish those boundaries
before exposing its private proxy relay to a workload.

`manager-proxy-only.patch` adds named `initializeProxyOnly` and
`prepareExternalSandboxCredentials` entry points. It calls the existing upstream
implementations and skips the filesystem-wrapper dependency check only for this
explicit component mode. Linux, Node and a real executable `socat` remain required.
Calls to the ordinary command-wrapping methods are rejected in proxy-only mode;
`isSandboxingEnabled()` returns false. No fake bubblewrap or weaker sandbox option
is used. Review and apply the patch only to a verified 0.0.77 installation or a
task-owned copy. The bridge refuses an unpatched or differently versioned package.

Start the broker outside the jail with a clean controller environment:

```sh
node proxy_bridge.mjs --package /trusted/srt-package \
  --settings /trusted/session/settings.json \
  --descriptor /trusted/session/new-descriptor.json \
  --credential-fd 3 --guest-proxy-port 3128 \
  --guest-ca-path /__sandbox/proxy-ca.pem
```

FD 3 is a controller-created anonymous input containing one JSON string map of
explicitly declared environment credentials; close its writer after sending it.
Keep stdin open as a lifetime pipe. EOF or termination requests reset the stock
broker and exit. No default credentials are imported. File credentials are read
only from explicit `credentials.files` rules. Structured masking requires
`onExtractNoMatch: "error"`; missing masked inputs prevent readiness.

The new descriptor is created with mode `0600`, without overwriting an existing
file. It contains the host mux port and session proxy token, stock proxy environment,
masked environment values, unset-variable names, public CA bundle path, masked
file mappings and deny paths. It never includes CA private-key material or raw
credential values. Treat the descriptor as a private controller capability, not
ordinary logs. Stdout reports only readiness; CLI failures report only error type.

Without explicit `mode: "mask"` credential rules, the NsJail adapter uses the
stock opaque CONNECT path. It does not generate a CA, decrypt client TLS, or
rewrite authentication. The descriptor then records `tls_terminated: false`,
null CA paths and `protocols.mode: "opaque_connect"`; the normal client trust
store remains in use. Approved destination filtering, resolved-address checks,
the per-session proxy token and the isolated network namespace still apply.
HTTP/2 and WebSocket bytes can pass through this tunnel without translation;
each complete client still requires its own live compatibility test.

Explicit masking selects TLS termination and records `tls_terminated: true`.
Masking without termination, plaintext injection, and TLS exclusion domains are
rejected. The controller rejects a descriptor whose TLS mode differs from its
configuration and copies a public CA only for the terminated mode. This mode
selection does not expose any original authentication files to the workload.

The external sandbox controller must:

- Copy only the public CA bundle and masked shadows into immutable guest paths;
  keep the broker's private CA key, real credentials and masked-file store outside.
- Enforce declared deny paths and remove denied environment variables. Never copy
  original credential files into a snapshot before replacing them.
- Provide only its explicitly approved loopback relay. The stock mux serves HTTP
  CONNECT and SOCKS on the same TCP port, so a transparent byte relay needs one port.
- Apply proxy and masked variables without overwriting them with untrusted workload
  settings; retain fresh guest HOME/TMP separately from the broker's private state.
- Verify the jail's network, process and filesystem boundaries independently.

`generateProxyEnvVars` uses `localhost` for the guest endpoint. A guest lacking NSS
configuration can deliberately rewrite only that proxy URL host to `127.0.0.1`, or
provide an appropriate immutable hosts file. Destination allowlists are unchanged.

After review and patch application, this fake-only component probe starts the
broker, checks stock host-scoped substitution and wrapper refusal, then resets it:

```sh
node probe_proxy_bridge.mjs /trusted/srt-package /trusted/bin/socat
```

The probe sends no outbound request. It is not end-to-end agent acceptance. Stock
0.0.77 TLS termination advertises **HTTP/1.1 only** and refuses TLS WebSocket upgrades.
These termination limits do not apply to the opaque CONNECT byte tunnel. Do not
report complete Codex/Cursor support from broker readiness or either probe alone.

The synthetic transport regression uses only local loopback sockets and fake
values. It checks mode selection, the installed initializer's CA behavior, opaque
binary byte preservation, destination denial and proxy-session authentication:

```sh
node test_proxy_transport.mjs /trusted/srt-package
```

It does not perform a real TLS handshake, model call, or full agent run.

## Strict model authentication headers

Apply `model-auth-headers.patch` **after** `manager-proxy-only.patch` to the pinned
0.0.77 package, and copy `model-auth-headers.mjs` into its `dist/sandbox/` directory.
This policy modifies the shared manager mux, so ordinary SRT command wrapping and
the external proxy mode use the same restriction. Preflight must require
`SandboxManager.getModelAuthPolicy()` to return `strict-model-auth-headers-v1`.

The proxy substitutes only an exact `Authorization: Bearer <masked value>` or an
exact `x-api-key: <masked value>` on the TLS-terminated path. Eligible values are
the complete `setEnvVars` values produced during credential preparation; each
still passes the upstream sentinel registry's per-credential destination check.
JWT claim sentinels, header fragments, other headers and array values are not
eligible. All request bodies retain their original bytes. Plaintext substitution
and SigV4 rewriting are disabled, including when `allowPlaintextInject` is set.

Masked credential files alone do not authorize header substitution. A client
requiring file-based authentication needs an explicitly prepared whole masked
environment credential counterpart in its private client configuration. Arbitrary
file formats, body-based login and refresh flows are not supported by this policy;
their placeholders remain unchanged and authentication fails closed. Keep ID and
refresh credentials at `injectHosts: []`; give each usable access credential only
its intended provider host. Preparing credentials registers eligible values before
the command starts; a new registration replaces the eligible set and reset clears it.

Run the offline fake-credential tests against the pinned package:

```sh
node test_model_auth_headers.mjs /trusted/srt-package
```

The tests cover exact authentication headers, host scoping, whole JWT versus claim
aliases, file aliases, fragments, body byte preservation, and shared-manager hook
wiring without opening sockets. They do not establish full Codex/Cursor client
compatibility or make a provider request.
