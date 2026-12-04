"""Strict explicit-policy adapter for the pinned upstream Sandbox Runtime.

Upstream SRT owns the filesystem, network, PID and syscall boundaries. This
adapter prepares policy inputs, bounds captured output and records lifecycle
evidence; it never substitutes a custom security backend.
"""

import copy
import json
import os
from pathlib import Path
import platform
import selectors
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from urllib.parse import urlsplit

from .policy import Policy, parse_policy, validate_mount_contents, _overlap, reject_credential_sources
from .runner import MAX_CAPTURE_BYTES, _contained_output, _process_identity, validate_capture_limit
from .execution import (command_deadline, poll_seconds, require_offline_if_unbounded,
                        stop_status, wait_for_exit, timer_owner)


SRT_VERSION = "0.0.77"
PARENT_PROXY_NAMES = frozenset(("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"))
_PRIVATE_ENV = frozenset(("HOME", "TMPDIR", "TMP", "TEMP", "CLAUDE_CODE_TMPDIR",
                          "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"))
_CONTROL_ENV = frozenset(("PATH", "SHELL", "NODE_OPTIONS", "NODE_PATH", "LD_PRELOAD", "LD_LIBRARY_PATH",
                          "DYLD_INSERT_LIBRARIES", "BASH_ENV", "ENV", "PYTHONPATH", "PYTHONHOME", "SRT_DEBUG",
                          "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
                          "http_proxy", "https_proxy", "all_proxy", "no_proxy"))
_BOOTSTRAP = """import json,os,sys
from pathlib import Path
with open(sys.argv[1],encoding='utf-8') as stream: overlay=json.load(stream)
os.write(1,sys.argv[2].encode('ascii')+b'\\n')
if os.read(0,1)!=b'1': raise SystemExit(125)
auth_template=overlay.pop('__CADHARNESS_CODEX_AUTH_TEMPLATE',None)
environment=dict(os.environ); environment.update(overlay)
if auth_template is not None:
    template=json.loads(auth_template)
    tokens={}
    for field,name in template['token_env'].items():
        value=environment.pop(name)
        if field in ('id_token','access_token'):
            if value.split('.')[-1]!='c3J0LWZha2U': raise RuntimeError('JWT credential was not masked')
        elif not value.startswith('fake_value_'): raise RuntimeError('Opaque credential was not masked')
        tokens[field]=value
    tokens['account_id']=template['account_id']
    auth_home=Path(environment['HOME'])/'.codex'
    auth_home.mkdir(mode=0o700,parents=True,exist_ok=True)
    with os.fdopen(os.open(auth_home/'auth.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'w') as stream:
        json.dump({'auth_mode':'chatgpt','OPENAI_API_KEY':None,'tokens':tokens,'last_refresh':template['last_refresh']},stream)
    environment['CODEX_HOME']=str(auth_home)
os.execvpe(sys.argv[3],sys.argv[3:],environment)
"""


SHARED_PROC = "shared-proc"


def shared_proc(srt_entrypoint):
    """Whether this runtime was installed for a container that refuses a sandbox a /proc of its own.

    `bench setup` writes the marker beside the runtime when a new /proc cannot be mounted and everything else
    the sandbox needs can (bench_setup.sandbox_proc). The sandbox then keeps the container's /proc: files and
    network are isolated as before, and the kernel still refuses the files, memory and environment of processes
    outside it, but their names and command lines can be read. Every result records which it was (`proc`)."""
    return (Path(srt_entrypoint).resolve().parent.parent / SHARED_PROC).is_file()


def parse_srt_policy(data, base_dir):
    """Use the shared schema with SRT-specific reserved host paths."""
    return parse_policy(data, base_dir, reserved_targets=("/proc", "/dev", "/sys"))


def _identity_policy(policy):
    if not isinstance(policy, Policy):
        raise TypeError("Use a validated Policy")
    for mount in policy.mounts:
        if Path(mount.target) != mount.source:
            raise ValueError("SRT uses actual host paths; source and target must be identical: " + str(mount.source))
        if mount.source.resolve(strict=True) != mount.source:
            raise ValueError("Policy source changed after validation: " + str(mount.source))
    if not Path(policy.cwd).is_dir():
        raise ValueError("SRT cwd must be an existing allowed host directory")


def _include_transport_runtime(settings, policy, controller_path):
    """The upstream network relay runs inside the read-restricted namespace too."""
    candidate = shutil.which("socat", path=":".join(controller_path))
    if not candidate:
        raise RuntimeError("The explicit controller path has no socat executable")
    executable = Path(candidate).resolve(strict=True)
    if not executable.is_file() or any(mount.access == "write" and _overlap(mount.source, executable)
                                       for mount in policy.mounts):
        raise ValueError("The trusted socat executable cannot be covered by a writable grant")
    settings["socatPath"] = str(executable)
    settings["filesystem"]["allowRead"].append(str(executable))
    return executable


def _credential_configuration(rules, values, allowed_domains, policy_env):
    if rules is None:
        rules = {}
    if values is None:
        values = {}
    if not isinstance(rules, dict) or set(rules) - {"files", "envVars"}:
        raise ValueError("credential_rules accepts explicit files and envVars only")
    if not isinstance(values, dict) or any(not isinstance(k, str) or not isinstance(v, str)
                                           or not k or "=" in k or "\0" in k or "\0" in v
                                           for k, v in values.items()):
        raise ValueError("credential_environment must be an explicit string map")
    configuration = copy.deepcopy(rules)
    declared_names = set()
    has_mask = False
    for group in ("files", "envVars"):
        entries = configuration.get(group, [])
        if not isinstance(entries, list):
            raise ValueError("Credential rule groups must be arrays")
        seen = set()
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("mode") not in ("deny", "mask"):
                raise ValueError("Credentials require an explicit deny or mask mode")
            key = "path" if group == "files" else "name"
            identity = entry.get(key)
            if not isinstance(identity, str) or not identity or "\0" in identity or identity in seen:
                raise ValueError("Credential rule identity is invalid or duplicated")
            seen.add(identity)
            if group == "envVars":
                if "=" in identity or identity in _PRIVATE_ENV or identity in _CONTROL_ENV:
                    raise ValueError("Credential environment name conflicts with controller configuration")
                declared_names.add(identity)
                if identity in policy_env:
                    raise ValueError("Declared credentials belong in credential_environment, not policy.env")
                if entry["mode"] == "mask" and identity not in values:
                    raise ValueError("Masked environment credential has no explicit value: " + identity)
            elif not Path(identity).is_absolute():
                raise ValueError("Credential file paths must be absolute")
            if entry["mode"] == "mask":
                has_mask = True
                hosts = entry.get("injectHosts", [])
                if (not isinstance(hosts, list) or (allowed_domains and "injectHosts" not in entry)
                        or any(not isinstance(host, str) for host in hosts)
                        or not set(hosts).issubset(allowed_domains)):
                    raise ValueError("Every masked credential needs explicit injectHosts also listed in allowed_domains")
                if "extract" in entry or "decode" in entry:
                    if entry.get("onExtractNoMatch", "error") != "error":
                        raise ValueError("Structured credential masking requires onExtractNoMatch=error")
                    entry["onExtractNoMatch"] = "error"
    if set(values) - declared_names:
        raise ValueError("credential_environment contains undeclared credential names")
    if configuration:
        configuration["allowPlaintextInject"] = False
    return configuration, dict(values), has_mask


def _settings_and_environment(policy, output, vendor, allowed_domains, credential_rules, credential_environment,
                              controller_path=("/usr/bin", "/bin"), private_scratch=None, controller_scratch=None,
                              model_endpoints=(), shared_proc=False):
    _identity_policy(policy)
    _contained_output(policy, output)
    if not isinstance(allowed_domains, (list, tuple)) or any(
            not isinstance(domain, str) or not domain or "\0" in domain for domain in allowed_domains):
        raise ValueError("allowed_domains must be an explicit sequence of domain strings")
    if set(policy.env) & _PRIVATE_ENV:
        raise ValueError("Policy environment cannot replace the per-run private directories")
    private_home = output / "private-home"
    private_scratch = private_scratch if private_scratch is not None else output / "private-scratch"
    configuration, credentials, has_mask = _credential_configuration(
        credential_rules, credential_environment, allowed_domains, policy.env)
    reject_credential_sources(policy, [rule["path"] for rule in configuration.get("files", [])],
                              allow_unreadable_readonly=True)
    read_paths = [str(mount.source) for mount in policy.mounts]
    read_paths.extend((str(vendor), str(private_home), str(private_scratch)))
    # Upstream binds these relay endpoints before applying denyRead. A root
    # read deny then hides their /tmp parent. Restore only the two public relay
    # socket patterns, after upstream creates them; never expose the controller
    # scratch directory (which may also contain private CA material).
    relay_scratch = controller_scratch if controller_scratch is not None else output / "controller-scratch"
    read_paths.extend(str(relay_scratch / name) for name in
                      ("claude-http-*.sock", "claude-socks-*.sock"))
    write_paths = [str(mount.source) for mount in policy.mounts if mount.access == "write"]
    write_paths.extend((str(private_home), str(private_scratch)))
    settings = {
        "filesystem": {"denyRead": ["/", "/tmp/claude", "/private/tmp/claude"],
                       "allowRead": list(dict.fromkeys(read_paths)), "allowWrite": write_paths,
                       "denyWrite": ["/tmp/claude", "/private/tmp/claude"]},
        "network": {"allowedDomains": list(allowed_domains), "deniedDomains": [],
                    "strictAllowlist": True, "allowAllUnixSockets": False,
                    "allowUnixSockets": [], "allowLocalBinding": False},
        # Upstream's name for keeping the container's /proc; only an installation marked for it (shared_proc).
        "enableWeakerNestedSandbox": bool(shared_proc),
    }
    # Native Codex delivers its own account file, without mask rules. Its model
    # requests still require inspection; opaque CONNECT would bypass the policy.
    # A declared endpoint is inspected in the same way: the proxy reads the declarations from its environment.
    from .model_endpoints import declared, environment as endpoint_environment
    endpoints = declared(model_endpoints, allowed_domains)
    # Every HTTPS host the policy has a fixed rule for (isModelHost), so that none of them is an opaque tunnel.
    model_tls = bool(endpoints) or bool(set(allowed_domains) & {
        'api.deepseek.com', 'chatgpt.com', 'api.openai.com', 'auth.openai.com', 'api.kimi.com', 'auth.kimi.com', 'relay.example.com',
        'api.moonshot.cn', 'api.anthropic.com', 'relay2.example.com'})
    if has_mask or model_tls:
        settings["network"]["tlsTerminate"] = {}
    if configuration:
        settings["credentials"] = configuration
    workload_environment = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
                   "HOME": str(private_home), "TMPDIR": str(private_scratch),
                   "TMP": str(private_scratch), "TEMP": str(private_scratch),
                   "CLAUDE_CODE_TMPDIR": str(private_scratch),
                   "XDG_CONFIG_HOME": str(private_home / ".config"),
                   "XDG_CACHE_HOME": str(private_home / ".cache"),
                   "XDG_DATA_HOME": str(private_home / ".local" / "share"),
                   "XDG_STATE_HOME": str(private_home / ".local" / "state")}
    workload_environment.update(policy.env)
    if model_tls:
        # The upstream runtime supplies its generated trust bundle. A native
        # profile's ordinary public CA file must not overwrite that bundle.
        workload_environment.pop('SSL_CERT_FILE', None)
    controller_home = output / "controller-home"
    controller_scratch = controller_scratch if controller_scratch is not None else output / "controller-scratch"
    controller_environment = {"PATH": ":".join(str(path) for path in controller_path),
                              "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
                              "HOME": str(controller_home), "TMPDIR": str(controller_scratch),
                              "CLAUDE_CODE_TMPDIR": str(private_scratch)}
    controller_environment.update(credentials)
    controller_environment.update(endpoint_environment(endpoints))
    return settings, controller_environment, workload_environment, (
        private_home, private_scratch, controller_home, controller_scratch)


def _upstream_paths(node_executable, srt_entrypoint, tini_executable):
    node = Path(node_executable).resolve(strict=True)
    entrypoint = Path(srt_entrypoint).resolve(strict=True)
    tini = Path(tini_executable).resolve(strict=True)
    if not node.is_file() or not os.access(node, os.X_OK) or not tini.is_file() or not os.access(tini, os.X_OK):
        raise ValueError("Explicit Node and tini executables must be executable files")
    package = entrypoint.parent.parent
    metadata = json.loads((package / "package.json").read_text(encoding="utf-8"))
    if (metadata.get("name") != "@anthropic-ai/sandbox-runtime" or metadata.get("version") != SRT_VERSION
            or entrypoint != package / "dist" / "cli.js" or not entrypoint.is_file()):
        raise ValueError("Explicit SRT entrypoint must be the pinned @anthropic-ai/sandbox-runtime " + SRT_VERSION)
    vendor = package / "vendor"
    if not vendor.is_dir():
        raise ValueError("Pinned upstream vendor runtime directory is missing")
    manager = package / "dist/sandbox/sandbox-manager.js"
    guard = package / "dist/sandbox/model-auth-headers.mjs"
    if (not manager.is_file() or not guard.is_file()
            or "getModelAuthPolicy: modelAuthHeaders.getPolicy" not in manager.read_text(encoding="utf-8")
            or "strict-model-auth-headers-v1" not in guard.read_text(encoding="utf-8")):
        raise ValueError("Install the reviewed strict model authentication-header patch before launching SRT")
    linux = package / "dist/sandbox/linux-sandbox-utils.js"
    if not linux.is_file() or "bwrapArgs.push('--unshare-pid', '--unshare-ipc')" not in linux.read_text(encoding='utf-8'):
        raise ValueError("Install the reviewed IPC namespace patch before launching any SRT workload")
    inference = package / 'dist/sandbox/deepseek-inference-policy.mjs'
    if (not inference.is_file() or 'strict-deepseek-inference-only-v1' not in inference.read_text(encoding='utf-8')
            or 'modelInferenceDecision(request.clone())' not in manager.read_text(encoding='utf-8')
            or 'Model services require the inspected HTTP proxy' not in manager.read_text(encoding='utf-8')):
        raise ValueError('Install the reviewed model inference-only policy before launching SRT')
    proxy = package / 'dist/sandbox/http-proxy.js'
    if not proxy.is_file() or 'strict-model-connect-tls-v1' not in proxy.read_text(encoding='utf-8'):
        # Without it, bytes the proxy does not take for a TLS hello reach a model host as an opaque tunnel.
        raise ValueError('Install the reviewed model TLS-only tunnel patch (upstream_srt/model-connect-tls.patch) '
                         'before launching SRT: run `bench setup` again, or rebuild a hand-built runtime with '
                         'benchmark_sandbox/install_runtime.py')
    return node, entrypoint, tini, vendor


def _protect_runtime(policy, node, entrypoint, tini):
    dependency_root = next((path for path in entrypoint.parents if path.name == "node_modules"), entrypoint.parent.parent)
    protected = (node, tini, entrypoint.parent.parent, dependency_root, Path(__file__).resolve().parent)
    for mount in policy.mounts:
        if mount.access == "write" and any(_overlap(mount.source, path) for path in protected):
            raise ValueError("Writable grant overlaps trusted controller or upstream runtime; relocate runtime dependencies: "
                             + str(mount.source))


def _controller_path(policy, paths):
    if not isinstance(paths, (tuple, list)) or not paths:
        raise ValueError("controller_path must explicitly list trusted executable directories")
    directories = []
    for raw in paths:
        path = Path(raw).resolve(strict=True)
        if not path.is_dir():
            raise ValueError("Controller PATH entries must be existing directories")
        if any(m.access == "write" and _overlap(m.source, path) for m in policy.mounts):
            raise ValueError("Controller PATH overlaps a writable grant: " + str(path))
        directories.append(str(path))
    return tuple(dict.fromkeys(directories))


def _socket_path_budget(path):
    # SRT creates srt-mux-PID-SEQUENCE.sock and srt-tt-PID-SEQUENCE.sock here.
    # A short ASCII /tmp basename leaves ample room under Linux sockaddr_un.
    if len(os.fsencode(str(path))) > 40:
        raise ValueError("SRT private scratch path is too long for upstream Unix sockets")


def _remove_owned_scratch(path):
    resolved = path.resolve()
    if resolved.parent != Path("/tmp").resolve() or not resolved.name.startswith(("bsrt-", "bsrtw-")):
        raise ValueError("Refusing to remove a scratch path outside the adapter's private /tmp names")
    shutil.rmtree(path)


def _parent_proxy_environment(values):
    if values is None:
        return {}
    if not isinstance(values, dict) or set(values) - PARENT_PROXY_NAMES:
        raise ValueError("Parent proxy environment accepts only HTTP_PROXY, HTTPS_PROXY and NO_PROXY")
    if any(not isinstance(value, str) or "\0" in value for value in values.values()):
        raise ValueError("Parent proxy environment values must be strings")
    for name in ("HTTP_PROXY", "HTTPS_PROXY"):
        if name in values:
            parsed = urlsplit(values[name])
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise ValueError("The explicitly inherited parent proxy must be HTTP or HTTPS")
    return dict(values)


def _namespace_inits(supervisor_pid):
    """Inspect only the known supervisor tree while the trusted launcher waits."""
    own_status = Path("/proc/self/status").read_text()
    controller_depth = len(next(line.split()[1:] for line in own_status.splitlines() if line.startswith("NSpid:")))
    pending, seen, recorded = [supervisor_pid], set(), []
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        process_root = Path("/proc") / str(pid)
        try:
            status = (process_root / "status").read_text()
            nspid = next(line.split()[1:] for line in status.splitlines() if line.startswith("NSpid:"))
            identity = _process_identity(pid)
            if len(nspid) > controller_depth and nspid[-1] == "1" and identity is not None:
                try:
                    namespace = os.readlink(str(process_root / "ns" / "pid"))
                except OSError:
                    namespace = None
                recorded.append({"pid": pid, "starttime": identity[1], "pid_namespace": namespace,
                                 "nspid_depth": len(nspid)})
        except (OSError, StopIteration):
            pass
        try:
            for thread in (process_root / "task").iterdir():
                try:
                    pending.extend(int(child) for child in (thread / "children").read_text().split())
                except OSError:
                    pass
        except OSError:
            pass
    return recorded


def _inits_finished(recorded, timeout=2):
    deadline = time.monotonic() + timeout
    while True:
        remaining = []
        for item in recorded:
            identity = _process_identity(item["pid"])
            if identity is not None and identity[1] == item["starttime"] and identity[0] not in ("Z", "X"):
                remaining.append(item)
        if not remaining:
            return bool(recorded)
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)


def run_srt(policy, command, output_dir, *, node_executable, srt_entrypoint, tini_executable,
            allowed_domains=(), credential_rules=None, credential_environment=None, input_data=None,
            controller_path=("/usr/bin", "/bin"), parent_proxy_environment=None, cancel_event=None,
            input_release_event=None, harness_control=None, startup_guard=None,
            capture_limit_bytes=MAX_CAPTURE_BYTES, model_endpoints=()):
    """Run the pinned upstream runtime; lifecycle evidence is never inferred from exit code alone.

    `model_endpoints` are `model_endpoints.declare` rows for allowed domains that have no fixed inspection
    rule: the proxy then passes only inference in the declared interface on those hosts."""
    capture_limit_bytes = validate_capture_limit(capture_limit_bytes)
    _identity_policy(policy)
    require_offline_if_unbounded(policy, allowed_domains=allowed_domains, credential_rules=credential_rules,
                                credential_environment=credential_environment,
                                parent_proxy_environment=parent_proxy_environment,
                                harness_control=harness_control, cancel_event=cancel_event)
    if not isinstance(command, (list, tuple)) or not command or any(
            not isinstance(argument, str) or "\0" in argument for argument in command):
        raise ValueError("command must be a nonempty argv sequence without NUL")
    if input_data is not None and not isinstance(input_data, bytes):
        raise TypeError("input_data must be bytes or None")
    from .execution import StdinDelivery
    delivery = StdinDelivery(input_data, input_release_event)
    output = Path(output_dir).resolve()
    _contained_output(policy, output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    started = time.monotonic()
    result = {"schema_version": 1, "backend": "srt", "upstream_version": SRT_VERSION,
              "boundary": "anthropic_sandbox_runtime", "status": "launch_failed", "returncode": None,
              "cleanup_confirmed": False, "command": list(command), "cwd": policy.cwd,
              "allowed_domains": list(allowed_domains), "inspected_endpoints": list(model_endpoints),
              "wall_seconds": 0.0,
              "timeout_seconds": policy.timeout_seconds,
              "capture_limit_bytes": capture_limit_bytes,
              "timer_owner": timer_owner(policy.timeout_seconds, harness_control),
              "resource_scope": "captured_output_only" if policy.timeout_seconds is None else "wall_time_and_captured_output_only"}
    process = selector = None
    recorded_inits = []
    interrupted = None
    owned_scratch = []
    try:
        if platform.system() != "Linux":
            raise RuntimeError("This SRT adapter requires Linux, including an explicitly selected WSL guest")
        effective_uid = getattr(os, "geteuid", lambda: None)()
        if effective_uid is None or effective_uid == 0:
            raise RuntimeError("SRT adapter requires a non-root Linux caller; do not broaden host permissions")
        node, entrypoint, tini, vendor = _upstream_paths(node_executable, srt_entrypoint, tini_executable)
        _protect_runtime(policy, node, entrypoint, tini)
        shared = shared_proc(entrypoint)
        result["proc"] = "shared" if shared else "own"
        trusted_path = _controller_path(policy, controller_path)
        for prefix in ("bsrt-", "bsrtw-"):
            scratch = Path(tempfile.mkdtemp(prefix=prefix, dir="/tmp"))
            owned_scratch.append(scratch)
            _socket_path_budget(scratch)
        result["controller_scratch"] = str(owned_scratch[0])
        result["workload_scratch"] = str(owned_scratch[1])
        result["scratch_semantics"] = "Private ephemeral directories removed only after confirmed stop"
        settings, environment, workload_environment, private_directories = _settings_and_environment(
            policy, output, vendor, allowed_domains, credential_rules, credential_environment,
            controller_path=trusted_path, controller_scratch=owned_scratch[0], private_scratch=owned_scratch[1],
            model_endpoints=model_endpoints, shared_proc=shared)
        result["transport_executable"] = str(_include_transport_runtime(settings, policy, trusted_path))
        environment.update(_parent_proxy_environment(parent_proxy_environment))
        validate_mount_contents(policy, allow_unreadable_readonly=True)
        for directory in private_directories:
            if directory not in owned_scratch:
                directory.mkdir(mode=0o700)
        launch_directory = output / "trusted-launch"
        launch_directory.mkdir(mode=0o755)
        bootstrap = launch_directory / "bootstrap.py"
        bootstrap.write_text(_BOOTSTRAP, encoding="utf-8")
        bootstrap.chmod(0o444)
        workload_env_path = launch_directory / "environment.json"
        workload_env_path.write_text(json.dumps(workload_environment), encoding="utf-8")
        workload_env_path.chmod(0o444)
        settings["filesystem"]["allowRead"].append(str(launch_directory))
        settings_path = output / "settings.json"
        settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        result["environment_keys"] = sorted(environment)
        result["workload_environment_keys"] = sorted(workload_environment)
        result["credential_environment_keys"] = sorted(credential_environment or {})
        result["lifecycle"] = "tini_subreaper_parent_death_signal_then_upstream_pid_namespace"
        marker = ("BENCHMARK_SRT_READY_" + uuid.uuid4().hex).encode("ascii") + b"\n"
        arguments = [str(tini), "-s", "-p", "SIGTERM", "--", str(node), str(entrypoint),
                     "--settings", str(settings_path), "--", "/usr/bin/python3", "-I", str(bootstrap),
                     str(workload_env_path), marker[:-1].decode("ascii"), *command]
        result["preflight_seconds"] = time.monotonic() - started
        if stop_status(None, cancel_event) == "cancelled":
            result.update(status="cancelled", cleanup_confirmed=True)
            return result
        with (output / "stdout.log").open("wb") as stdout, \
                (output / "stderr.log").open("wb") as stderr:
            _identity_policy(policy)
            process = subprocess.Popen(arguments, cwd=policy.cwd, env=environment, stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       close_fds=True, start_new_session=True)
            result["supervisor_pid"] = process.pid
            result["supervisor_identity"] = _process_identity(process.pid)
            selector = selectors.DefaultSelector()
            selector.register(process.stdout, selectors.EVENT_READ, stdout)
            selector.register(process.stderr, selectors.EVENT_READ, stderr)
            deadline = command_deadline(policy.timeout_seconds)
            if startup_guard is not None:
                startup_guard.start()
            captured = 0
            ready = False
            stdout_pending = b""
            result["status"] = "completed"
            while selector.get_map() or (ready and not process.stdin.closed and process.poll() is None):
                status = stop_status(deadline, cancel_event, startup_guard=startup_guard)
                if status is not None:
                    result["status"] = status
                    break
                if ready:
                    delivery.sync(selector, process.stdin)
                for key, _ in selector.select(poll_seconds(deadline)):
                    if key.data == "stdin":
                        delivery.write(selector, key.fileobj)
                        continue
                    data = os.read(key.fileobj.fileno(), 65536)
                    if not data:
                        selector.unregister(key.fileobj)
                        continue
                    if key.data is stdout and not ready:
                        stdout_pending += data
                        if marker not in stdout_pending:
                            if len(stdout_pending) + captured > capture_limit_bytes:
                                result["status"] = "output_limit"
                                break
                            continue
                        before, _, after = stdout_pending.partition(marker)
                        recorded_inits = _namespace_inits(process.pid)
                        result["namespace_inits"] = recorded_inits
                        if not recorded_inits:
                            raise RuntimeError("Trusted launch barrier could not identify an upstream PID namespace init")
                        (output / "launch.json").write_text(json.dumps({
                            "schema_version": 1, "backend": "srt", "supervisor_pid": process.pid,
                            "namespace_inits": recorded_inits,
                        }, indent=2), encoding="utf-8")
                        ready = True
                        result["launch_barrier_confirmed"] = True
                        data = before + after
                        os.set_blocking(process.stdin.fileno(), False)
                        selector.register(process.stdin, selectors.EVENT_WRITE, "stdin")
                    key.data.write(data[:max(0, capture_limit_bytes - captured)])
                    if key.data is stdout:
                        stdout.flush()
                    captured += len(data)
                    if captured > capture_limit_bytes:
                        result["status"] = "output_limit"
                        break
                    if startup_guard is not None:
                        startup_guard.observe("stdout" if key.data is stdout else "stderr", data)
                if result["status"] == "output_limit":
                    break
            if result["status"] == "completed":
                result["status"] = wait_for_exit(process, deadline, cancel_event, startup_guard=startup_guard) or "completed"
            if startup_guard is not None and not startup_guard.ready and result["status"] == "completed":
                result["status"] = "launch_failed"
                result["error"] = {"type": "StartupReadinessFailure", "message": "Trusted startup readiness was not reached"}
            if not ready and result["status"] == "completed":
                result["status"] = "launch_failed"
                result["error"] = {"type": "UpstreamLaunchFailure", "message": "Trusted launch barrier was not reached"}
            if not ready and stdout_pending:
                remaining_output = stdout_pending[:max(0, capture_limit_bytes - captured)]
                stdout.write(remaining_output)
                captured += len(remaining_output)
            result["captured_bytes"] = min(captured, capture_limit_bytes)
    except (OSError, ValueError, RuntimeError) as exc:
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
        result["status"] = "launch_failed"
    except BaseException as exc:
        interrupted = exc
        result["status"] = "interrupted"
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if startup_guard is not None:
            result["startup_guard"] = startup_guard.snapshot()
        result["input_released"] = delivery.released
        if process is not None:
            try:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired) as exc:
                result["cleanup_error"] = "{}: {}".format(type(exc).__name__, exc)
            result["returncode"] = process.poll()
            result["cleanup_confirmed"] = result["returncode"] is not None and _inits_finished(recorded_inits)
            result["cleanup_evidence"] = "Host procfs checked recorded upstream namespace-init identities"
            if recorded_inits and not result["cleanup_confirmed"]:
                result["execution_status"] = result["status"]
                result["status"] = "cleanup_failed"
            elif result["status"] == "completed" and result["returncode"] != 0:
                result["status"] = "command_failed"
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
        if selector is not None:
            selector.close()
        result["scratch_cleanup"] = "retained"
        if process is None or result["cleanup_confirmed"]:
            try:
                for directory in owned_scratch:
                    _remove_owned_scratch(directory)
                result["scratch_cleanup"] = "removed"
            except (OSError, ValueError) as exc:
                result["scratch_cleanup_error"] = "{}: {}".format(type(exc).__name__, exc)
        result["wall_seconds"] = round(time.monotonic() - started, 6)
        (output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if interrupted is not None:
        raise interrupted
    return result
