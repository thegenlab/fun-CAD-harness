"""Explicit snapshot adapter for pinned upstream NsJail and trusted tini.

NsJail and tini establish the security and process-lifetime boundaries. This
module copies declared inputs, prepares their configuration and records evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import selectors
import shutil
import signal
import subprocess
import tempfile
import time
from urllib.parse import urlsplit, urlunsplit
import uuid

from .policy import Policy, _overlap, _posix_path, validate_mount_contents, reject_credential_sources
from .runner import MAX_CAPTURE_BYTES, _DEFAULT_ENV, _contained_output, _process_identity, validate_capture_limit
from .snapshot import _prepare_snapshot, _validate_sources
from .srt import (_BOOTSTRAP, _namespace_inits, _inits_finished,
                  _credential_configuration, _upstream_paths, SRT_VERSION, _parent_proxy_environment)
from .execution import (command_deadline, poll_seconds, require_offline_if_unbounded,
                        stop_status, wait_for_exit, timer_owner)


NSJAIL_VERSION = "3.6"
NSJAIL_COMMIT = "f78475530b46d0186111a9096b30725f816b55fe"
RESERVED_ROOT = "/__sandbox"
SECCOMP_POLICY = """POLICY benchmark {
 ERRNO(1) { socket, connect, bind, ptrace, process_vm_readv, process_vm_writev, kcmp,
 pidfd_getfd, mount, umount, pivot_root, chroot, setns, unshare, open_tree, move_mount,
 fsopen, fsconfig, fsmount, fspick, mount_setattr, bpf, perf_event_open, userfaultfd,
 add_key, request_key, keyctl, reboot, kexec_load, kexec_file_load, init_module,
 finit_module, delete_module, io_uring_setup,
 clone(flags) { (flags & 0x7e020080) != 0 } },
 ERRNO(38) { clone3 }
} USE benchmark DEFAULT ALLOW
"""
PROXY_SECCOMP_POLICY = SECCOMP_POLICY.replace("socket, connect, bind,",
    "socket(domain,type,protocol) { (domain != 1 && domain != 2) || (type & 15) != 1 || (protocol != 0 && protocol != 6) },")
_PROXY_BOOTSTRAP = """import json,os,socket,subprocess,sys,time
with open(sys.argv[1],encoding='utf-8') as stream: overlay=json.load(stream)
relay_environment=dict(os.environ);relay_environment['LD_LIBRARY_PATH']='/__sandbox/relay-lib'
relay=subprocess.Popen(['/__sandbox/bin/socat','TCP4-LISTEN:3128,bind=127.0.0.1,reuseaddr,fork',
    'UNIX-CONNECT:/__sandbox/proxy.sock'],env=relay_environment,stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,close_fds=True)
deadline=time.monotonic()+10
while True:
    try:
        with socket.create_connection(('127.0.0.1',3128),timeout=.2): pass
        break
    except OSError:
        if relay.poll() is not None or time.monotonic()>=deadline: raise SystemExit(125)
        time.sleep(.03)
os.write(1,sys.argv[2].encode('ascii')+b'\\n')
if os.read(0,1)!=b'1': raise SystemExit(125)
environment=dict(os.environ);environment.update(overlay)
os.execvpe(sys.argv[3],sys.argv[3:],environment)
"""


def _digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _protect_runtime(policy, paths):
    for mount in policy.mounts:
        if mount.access == "write" and any(_overlap(mount.source, path) for path in paths):
            raise ValueError("Writable source overlaps the trusted upstream runtime: " + str(mount.source))


def _runtime(policy, nsjail_executable, tini_executable):
    nsjail = Path(nsjail_executable).resolve(strict=True)
    tini = Path(tini_executable).resolve(strict=True)
    for executable in (nsjail, tini):
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise ValueError("Explicit upstream executables must be executable files")
    manifest = nsjail.parent / "nsjail-build.json"
    protected = (nsjail.parent, tini, manifest, Path(__file__).resolve().parent)
    _protect_runtime(policy, protected)
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("nsjail-build.json must be a JSON object")
    if (metadata.get("version") != NSJAIL_VERSION or metadata.get("source_commit") != NSJAIL_COMMIT
            or not re.fullmatch(r"[a-f0-9]{64}", str(metadata.get("binary_sha256", "")))):
        raise ValueError("nsjail-build.json must bind the audited upstream 3.6 commit and executable SHA256")
    if _digest(nsjail) != metadata["binary_sha256"]:
        raise ValueError("NsJail executable differs from its audited build manifest")
    raw_roots = metadata.get("dependency_roots")
    if not isinstance(raw_roots, list) or any(not isinstance(path, str) or not Path(path).is_absolute() for path in raw_roots):
        raise ValueError("Build manifest must explicitly list absolute dependency_roots")
    dependency_roots = tuple(Path(path).resolve(strict=True) for path in raw_roots)
    if any(not path.is_dir() for path in dependency_roots):
        raise ValueError("Upstream dependency roots must be existing directories")
    _protect_runtime(policy, protected + dependency_roots)
    outer_environment = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}
    if dependency_roots:
        outer_environment["LD_LIBRARY_PATH"] = os.pathsep.join(str(path) for path in dependency_roots)
    checked = subprocess.run([str(tini), "--version"], env=outer_environment,
                             capture_output=True, text=True, timeout=5)
    version = re.search(r"\btini version ([0-9]+\.[0-9]+\.[0-9]+)\b", checked.stdout + checked.stderr)
    if checked.returncode or version is None:
        raise ValueError("The explicit tini executable did not identify its upstream version")
    pins = {"nsjail_version": NSJAIL_VERSION, "nsjail_source_commit": NSJAIL_COMMIT,
            "nsjail_binary_sha256": metadata["binary_sha256"], "tini_version": version.group(1),
            "tini_binary_sha256": _digest(tini), "manifest": str(manifest),
            "dependency_roots": [str(path) for path in dependency_roots]}
    return nsjail, tini, outer_environment, pins


def _check_policy(policy):
    if not isinstance(policy, Policy):
        raise TypeError("Use a validated Policy")
    _validate_sources(policy)
    if any(_overlap(PurePosixPath(mount.target), PurePosixPath(RESERVED_ROOT)) for mount in policy.mounts):
        raise ValueError("Policy targets must not overlap reserved /__sandbox")
    # The launch barrier must use an immutable interpreter. Runtime contents
    # remain explicit policy inputs; no interpreter is imported from the host.
    interpreter = PurePosixPath("/usr/bin/python3")
    if any(mount.access == "write" and _overlap(PurePosixPath(mount.target), interpreter)
           for mount in policy.mounts):
        raise ValueError("The trusted launch interpreter cannot be in a writable target")


def _online_configuration(policy, allowed_domains, credential_rules, credential_environment, proxy_runtime, tini):
    requested = bool(allowed_domains or credential_rules or credential_environment) or proxy_runtime is not None
    if not requested:
        return None
    required = {"node_executable", "srt_entrypoint", "proxy_bridge_script", "socat_executable"}
    if not isinstance(proxy_runtime, dict) or set(proxy_runtime) != required:
        raise ValueError("Approved networking requires the complete explicit proxy_runtime")
    if not isinstance(allowed_domains, (list, tuple)) or any(
            not isinstance(domain, str) or not domain or "\0" in domain for domain in allowed_domains):
        raise ValueError("allowed_domains must explicitly list approved domain strings")
    node, entrypoint, _, _ = _upstream_paths(proxy_runtime["node_executable"], proxy_runtime["srt_entrypoint"], tini)
    bridge = Path(proxy_runtime["proxy_bridge_script"]).resolve(strict=True)
    socat = Path(proxy_runtime["socat_executable"]).resolve(strict=True)
    if not bridge.is_file() or not socat.is_file() or not os.access(socat, os.X_OK):
        raise ValueError("Explicit proxy bridge and socat runtime files are missing")
    package = entrypoint.parent.parent
    dependencies = next((path for path in entrypoint.parents if path.name == "node_modules"), package)
    _protect_runtime(policy, (node, package, dependencies, bridge, socat, Path("/usr/bin/ldd")))
    configuration, credentials, has_mask = _credential_configuration(
        credential_rules, credential_environment, allowed_domains, policy.env)
    reject_credential_sources(policy, [rule["path"] for rule in configuration.get("files", [])])
    declared_files, file_modes = set(), {}
    for rule in configuration.get("files", []):
        source = Path(rule["path"]).resolve(strict=rule["mode"] == "mask")
        declared_files.add(os.path.abspath(rule["path"]))
        declared_files.add(str(source))
        file_modes[os.path.abspath(rule["path"])] = rule["mode"]
        file_modes[str(source)] = rule["mode"]
    settings = {"network": {"allowedDomains": list(allowed_domains), "deniedDomains": [],
        "strictAllowlist": True, "allowAllUnixSockets": False, "allowUnixSockets": [],
        "allowLocalBinding": False},
        "filesystem": {"denyRead": ["/"], "allowRead": [], "allowWrite": [], "denyWrite": []}}
    # Ordinary client authentication keeps TLS end to end. Decryption is needed
    # only when the trusted controller explicitly requests credential masking.
    if has_mask:
        settings["network"]["tlsTerminate"] = {}
    settings["socatPath"] = str(socat)
    settings["enableWeakerNestedSandbox"] = False
    if configuration:
        settings["credentials"] = configuration
    return {"node": node, "package": package, "bridge": bridge, "socat": socat,
        "settings": settings, "credentials": credentials, "declared_files": declared_files, "file_modes": file_modes}


def _safe_proxy_data(data, credentials):
    encoded = data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
    if any(value and value.encode("utf-8") in encoded for value in credentials.values()):
        raise ValueError("Proxy output contained a declared plaintext credential")


def _proxy_descendants(root_pid):
    pending, seen, identities = [root_pid], set(), []
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        identity = _process_identity(pid)
        if identity is not None:
            identities.append({"pid": pid, "starttime": identity[1]})
        try:
            for thread in (Path("/proc") / str(pid) / "task").iterdir():
                pending.extend(int(child) for child in (thread / "children").read_text().split())
        except OSError:
            pass
    return identities


def _start_broker(configuration, output, tini, environment, owned):
    directory = output / "proxy-controller"
    directory.mkdir(mode=0o700)
    settings = directory / "settings.json"
    _safe_proxy_data(configuration["settings"], configuration["credentials"])
    settings.write_text(json.dumps(configuration["settings"]), encoding="utf-8")
    descriptor_path = directory / "descriptor.json"
    with tempfile.TemporaryFile() as secrets:
        secrets.write(json.dumps(configuration["credentials"]).encode("utf-8")); secrets.seek(0)
        command = [str(tini), "-g", "-s", "-p", "SIGTERM", "--", str(configuration["node"]),
            str(configuration["bridge"]), "--package", str(configuration["package"]),
            "--settings", str(settings), "--descriptor", str(descriptor_path),
            "--credential-fd", str(secrets.fileno()), "--guest-proxy-port", "3128",
            "--guest-ca-path", RESERVED_ROOT + "/proxy-ca.pem"]
        process = subprocess.Popen(command, cwd="/", env=environment, stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True,
            pass_fds=(secrets.fileno(),), start_new_session=True)
    owned.append({"process": process, "identities": [], "identity": _process_identity(process.pid)})
    deadline = time.monotonic() + 30
    descriptor = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Trusted proxy exited before readiness")
        try:
            descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
            if isinstance(descriptor, dict) and descriptor.get("ready") is True:
                break
        except (OSError, ValueError):
            pass
        time.sleep(.03)
    if not isinstance(descriptor, dict) or descriptor.get("ready") is not True:
        raise RuntimeError("Trusted proxy did not become ready")
    port = descriptor.get("http_proxy_port")
    if (descriptor.get("schema_version") != 1 or descriptor.get("upstream_version") != SRT_VERSION
            or descriptor.get("component_mode") != "proxy_only_external_sandbox"
            or descriptor.get("credential_injection_policy") != "strict-model-auth-headers-v1"
            or type(port) is not int or not 0 < port < 65536 or descriptor.get("socks_proxy_port") != port):
        raise ValueError("Trusted proxy descriptor does not match the required upstream mux")
    _safe_proxy_data(descriptor, configuration["credentials"])
    owned[-1]["identities"] = _proxy_descendants(process.pid)
    if not owned[-1]["identities"]:
        raise RuntimeError("Cannot record the trusted proxy process identity")
    return descriptor


def _guest_file(rootfs, target):
    path = PurePosixPath(_posix_path(target, "Credential file target"))
    if _overlap(path, PurePosixPath(RESERVED_ROOT)):
        raise ValueError("Credential file target must be an explicit nonreserved absolute guest path")
    destination = rootfs / target.lstrip("/")
    current = rootfs
    for part in path.parts[1:-1]:
        current = current / part
        if current.is_symlink():
            raise ValueError("Credential file parents cannot be symlinks")
        if not current.exists():
            current.mkdir()
            writable = True
        else:
            writable = current.stat().st_uid == 65534 or bool(current.stat().st_mode & 0o022)
        if writable:
            # Sticky root ownership protects the masked file while allowing
            # the guest group to create and update its own agent state files.
            os.chown(current, 0, 65534); current.chmod(0o1770)
    if destination.is_symlink() or destination.is_dir():
        raise ValueError("Credential file cannot replace a symlink or directory")
    return destination


def _proxy_overlay(policy, descriptor, configuration, rootfs):
    tls_terminated = configuration["settings"]["network"].get("tlsTerminate") is not None
    if descriptor.get("tls_terminated") is not tls_terminated:
        raise ValueError("Proxy TLS mode differs from the explicit credential configuration")
    if not tls_terminated and (descriptor.get("ca_cert_path") is not None
            or descriptor.get("guest_ca_path") is not None
            or descriptor.get("masked_environment") or descriptor.get("masked_files")):
        raise ValueError("Opaque proxy transport cannot provide a CA or masked credentials")
    overlay = {name: value for name, value in policy.env.items()
               if name.lower() not in {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}}
    masked = descriptor.get("masked_environment", {})
    proxy = descriptor.get("proxy_environment", {})
    unset = descriptor.get("unset_environment", [])
    if (not isinstance(masked, dict) or not isinstance(proxy, dict)
            or any(not isinstance(k, str) or not isinstance(v, str) for values in (masked, proxy) for k, v in values.items())
            or not isinstance(unset, list) or any(not isinstance(k, str) for k in unset)):
        raise ValueError("Invalid masked proxy environment")
    overlay.update(masked)
    for name in unset:
        overlay.pop(name, None)
    for name, value in proxy.items():
        if name.lower() in {"http_proxy", "https_proxy", "all_proxy"}:
            parsed = urlsplit(value)
            if parsed.hostname not in {"localhost", "127.0.0.1"} or parsed.port != 3128:
                raise ValueError("Proxy environment must address the dedicated guest endpoint")
            authority = parsed.netloc.rsplit("@", 1)[0] + "@" if "@" in parsed.netloc else ""
            value = urlunsplit((parsed.scheme, authority + "127.0.0.1:3128", parsed.path, parsed.query, parsed.fragment))
        overlay[name] = value
    if not any(name.lower() == "https_proxy" for name in proxy):
        raise ValueError("Trusted proxy descriptor lacks the HTTPS proxy environment")
    _safe_proxy_data(overlay, configuration["credentials"])
    if tls_terminated:
        ca = Path(descriptor["ca_cert_path"]).read_bytes()
        if b"PRIVATE KEY" in ca or b"BEGIN CERTIFICATE" not in ca:
            raise ValueError("The proxy trust bundle must contain public certificates only")
        ca_target = rootfs / RESERVED_ROOT.lstrip("/") / "proxy-ca.pem"
        ca_target.write_bytes(ca); os.chown(ca_target, 0, 0); ca_target.chmod(0o444)
    files = descriptor.get("masked_files", [])
    if not isinstance(files, list):
        raise ValueError("Invalid masked credential file list")
    for item in files:
        if not isinstance(item, dict) or configuration["file_modes"].get(item.get("target")) != "mask":
            raise ValueError("Proxy attempted to stage an undeclared credential file")
        source = Path(item["source"])
        if Path(item["target"]).exists() and os.path.samefile(source, item["target"]):
            raise ValueError("Masked credentials cannot alias the original credential file")
        data = source.read_bytes()
        _safe_proxy_data(data, configuration["credentials"])
        target = _guest_file(rootfs, item["target"])
        target.write_bytes(data); os.chown(target, 0, 65534); target.chmod(0o440)
    for target_name, mode in configuration["file_modes"].items():
        if mode == "deny":
            target = _guest_file(rootfs, target_name)
            target.write_bytes(b""); os.chown(target, 0, 65534); target.chmod(0)
    return overlay


def _stage_relay(policy, configuration, rootfs, environment):
    socat = configuration["socat"]
    checked = subprocess.run(["/usr/bin/ldd", str(socat)], env=environment, capture_output=True, text=True, timeout=5)
    if checked.returncode or "not found" in checked.stdout:
        raise ValueError("Cannot resolve the explicit socat runtime libraries")
    directory = rootfs / RESERVED_ROOT.lstrip("/")
    libraries = directory / "relay-lib"; libraries.mkdir()
    shutil.copy2(socat, directory / "bin/socat")
    os.chown(directory / "bin/socat", 0, 0)
    (directory / "bin/socat").chmod(0o555)
    for line in checked.stdout.splitlines():
        if "=>" not in line:
            continue
        name = line.split()[0]
        source = Path(line.split("=>", 1)[1].strip().split()[0]).resolve(strict=True)
        if "/" in name or not source.is_file():
            raise ValueError("Invalid socat library resolution")
        _protect_runtime(policy, (source,))
        shutil.copy2(source, libraries / name)
        os.chown(libraries / name, 0, 0); (libraries / name).chmod(0o444)
    os.chown(libraries, 0, 0)
    libraries.chmod(0o555)


def _start_relay(configuration, descriptor, rootfs, tini, environment, owned):
    endpoint = rootfs / RESERVED_ROOT.lstrip("/") / "proxy.sock"
    # A relative bind name avoids AF_UNIX's short pathname limit while the
    # jailed client reaches the same inode through its short absolute path.
    command = [str(tini), "-g", "-s", "-p", "SIGTERM", "--", str(configuration["socat"]),
        "UNIX-LISTEN:proxy.sock,fork,mode=0600",
        "TCP4:127.0.0.1:" + str(descriptor["http_proxy_port"])]
    process = subprocess.Popen(command, cwd=str(endpoint.parent), env=environment, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True, start_new_session=True)
    owned.append({"process": process, "identities": [], "identity": _process_identity(process.pid)})
    deadline = time.monotonic() + 5
    while not endpoint.exists() and time.monotonic() < deadline and process.poll() is None:
        time.sleep(.02)
    if not endpoint.exists() or process.poll() is not None:
        raise RuntimeError("The dedicated proxy relay failed to start")
    os.chown(endpoint, 65534, 65534)
    owned[-1]["identities"] = _proxy_descendants(process.pid)
    if not owned[-1]["identities"]:
        raise RuntimeError("Cannot record the host relay process identity")


def _stop_proxy_processes(owned):
    stopped = True
    for item in reversed(owned):
        process = item["process"]
        recorded = {entry["pid"]: entry for entry in item["identities"]}
        if item.get("identity") is not None:
            recorded[process.pid] = {"pid": process.pid, "starttime": item["identity"][1]}
        elif process.poll() is None:
            identity = _process_identity(process.pid)
            if identity is not None:
                recorded[process.pid] = {"pid": process.pid, "starttime": identity[1]}
        for root, entry in list(recorded.items()):
            identity = _process_identity(root)
            if identity is not None and identity[1] == entry["starttime"]:
                recorded.update((child["pid"], child) for child in _proxy_descendants(root))
        if process.stdin is not None and not process.stdin.closed:
            process.stdin.close()
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL); process.wait(timeout=2)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    stopped = False
        # A wrapper exit does not prove its already-forked connections exited.
        for entry in recorded.values():
            identity = _process_identity(entry["pid"])
            if identity is not None and identity[1] == entry["starttime"] and identity[0] not in ("Z", "X"):
                try:
                    os.kill(entry["pid"], signal.SIGKILL)
                except ProcessLookupError:
                    pass
        stopped = stopped and process.poll() is not None and (not recorded or _inits_finished(list(recorded.values())))
        item["identities"] = list(recorded.values())
    return stopped


def _stage_launch(rootfs, tini, policy):
    directory = rootfs / RESERVED_ROOT.lstrip("/")
    (directory / "bin").mkdir(parents=True)
    shutil.copy2(tini, directory / "bin/tini")
    (directory / "bootstrap.py").write_text(_BOOTSTRAP, encoding="utf-8")
    (directory / "environment.json").write_text(json.dumps(dict(policy.env)), encoding="utf-8")
    for path in (directory, directory / "bin", directory / "bin/tini", directory / "bootstrap.py", directory / "environment.json"):
        os.chown(path, 0, 0)
        path.chmod(0o555 if path.is_dir() or path.name == "tini" else 0o444)


def _arguments(policy, command, nsjail, tini, rootfs, policy_file, marker):
    arguments = [str(tini), "-s", "-p", "SIGTERM", "--", str(nsjail), "-Mo",
        "--disable_clone_newns", "--disable_proc", "--disable_rlimits", "--nice_level", "0",
        # The trusted parent enters rootfs before NsJail drops host identity.
        # Relative chroot preserves private (0700) evidence ancestors; upstream
        # immediately chdirs to / after chroot, then to the declared guest cwd.
        "--chroot", ".", "--user", "1000:65534:1", "--group", "1000:65534:1",
        "--cwd", policy.cwd, "--time_limit",
        "0" if policy.timeout_seconds is None else str(max(1, math.ceil(policy.timeout_seconds) + 1)),
        "--seccomp_policy", str(policy_file)]
    # Policy environment values are applied after the trusted barrier, so
    # loader settings cannot replace tini or execute code before PID capture.
    for name, value in sorted(_DEFAULT_ENV.items()):
        arguments.extend(["--env", name + "=" + value])
    arguments.extend(["--", RESERVED_ROOT + "/bin/tini", "-p", "SIGKILL", "--",
        "/usr/bin/python3", "-I", RESERVED_ROOT + "/bootstrap.py",
        RESERVED_ROOT + "/environment.json", marker.decode("ascii").rstrip("\n"), *command])
    return arguments


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _finished_status(status, returncode, *, namespace_observed, cleanup_confirmed):
    if status == "completed" and not namespace_observed:
        return "launch_failed"
    if namespace_observed and not cleanup_confirmed:
        return "cleanup_failed"
    if status == "completed" and returncode != 0:
        return "command_failed"
    return status


def run_nsjail(policy, command, output_dir, *, nsjail_executable, tini_executable, input_data=None,
               allowed_domains=(), credential_rules=None, credential_environment=None, proxy_runtime=None,
               parent_proxy_environment=None, cancel_event=None, input_release_event=None,
               harness_control=None, startup_guard=None, capture_limit_bytes=MAX_CAPTURE_BYTES):
    """Run the explicitly selected upstream build; no fallback or source writeback."""
    capture_limit_bytes = validate_capture_limit(capture_limit_bytes)
    _check_policy(policy)
    require_offline_if_unbounded(policy, allowed_domains=allowed_domains, credential_rules=credential_rules,
                                credential_environment=credential_environment,
                                parent_proxy_environment=parent_proxy_environment, proxy_runtime=proxy_runtime,
                                harness_control=harness_control, cancel_event=cancel_event)
    if not isinstance(command, (list, tuple)) or not command or any(
            not isinstance(argument, str) or "\0" in argument for argument in command):
        raise ValueError("command must be a nonempty argv sequence without NUL")
    if input_data is not None and not isinstance(input_data, bytes):
        raise TypeError("input_data must be bytes or None")
    from .execution import StdinDelivery
    delivery = StdinDelivery(input_data, input_release_event)
    if not isinstance(allowed_domains, (list, tuple)):
        raise ValueError("allowed_domains must be an explicit sequence")
    output = Path(output_dir).resolve()
    _contained_output(policy, output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    started = time.monotonic()
    rootfs = output / "rootfs"
    result = {"schema_version": 1, "backend": "nsjail", "boundary": "upstream_nsjail_snapshot",
        "status": "launch_failed", "returncode": None, "cleanup_confirmed": False,
        "command": list(command), "cwd": policy.cwd, "timeout_seconds": policy.timeout_seconds,
        "capture_limit_bytes": capture_limit_bytes,
        "timer_owner": timer_owner(policy.timeout_seconds, harness_control),
        "snapshot_root": str(rootfs), "source_writeback": False, "procfs": "absent", "network": "none",
        "allowed_domains": list(allowed_domains),
        "resource_scope": "captured_output_only" if policy.timeout_seconds is None else "wall_time_and_captured_output_only",
        "wall_seconds": 0.0,
        "launch_barrier_confirmed": False, "environment_keys": sorted({**_DEFAULT_ENV, **dict(policy.env)})}
    process = selector = None
    recorded_inits = []
    proxy_processes = []
    interrupted = None
    try:
        if os.name != "posix" or platform.system() != "Linux" or os.geteuid() != 0:
            raise RuntimeError("NsJail snapshot preparation requires Linux root; no host fallback is available")
        nsjail, tini, environment, pins = _runtime(policy, nsjail_executable, tini_executable)
        environment.update(_parent_proxy_environment(parent_proxy_environment))
        result["native_version_pins"] = pins
        online = _online_configuration(policy, allowed_domains, credential_rules, credential_environment,
                                       proxy_runtime, tini)
        if online:
            _safe_proxy_data(dict(policy.env), online["credentials"])
        validate_mount_contents(policy)
        _prepare_snapshot(policy, rootfs)
        _stage_launch(rootfs, tini, policy)
        policy_file = output / "seccomp.policy"
        if online:
            descriptor = _start_broker(online, output, tini, environment, proxy_processes)
            overlay = _proxy_overlay(policy, descriptor, online, rootfs)
            _stage_relay(policy, online, rootfs, environment)
            directory = rootfs / RESERVED_ROOT.lstrip("/")
            (directory / "environment.json").write_text(json.dumps(overlay), encoding="utf-8")
            (directory / "bootstrap.py").write_text(_PROXY_BOOTSTRAP, encoding="utf-8")
            _start_relay(online, descriptor, rootfs, tini, environment, proxy_processes)
            result.update(network="approved_upstream_proxy", proxy_upstream_version=SRT_VERSION,
                proxy_component_mode=descriptor["component_mode"], proxy_protocols=descriptor.get("protocols", {}),
                masked_file_count=len(descriptor.get("masked_files", [])), environment_keys=sorted({**_DEFAULT_ENV, **overlay}))
            result["proxy_processes"] = [{"supervisor_pid": item["process"].pid,
                "identity": item["identity"], "descendants": item["identities"]} for item in proxy_processes]
        policy_file.write_text(PROXY_SECCOMP_POLICY if online else SECCOMP_POLICY, encoding="utf-8")
        marker = ("BENCHMARK_NSJAIL_READY_" + uuid.uuid4().hex).encode("ascii") + b"\n"
        arguments = _arguments(policy, command, nsjail, tini, rootfs, policy_file, marker)
        result["preparation_seconds"] = time.monotonic() - started
        result["lifecycle"] = "outer_tini_parent_death_then_nsjail_and_inner_tini_pid1"
        if stop_status(None, cancel_event) == "cancelled":
            result.update(status="cancelled", cleanup_confirmed=True)
            return result
        with (output / "stdout.log").open("wb") as stdout, (output / "stderr.log").open("wb") as stderr:
            process = subprocess.Popen(arguments, cwd=str(rootfs), env=environment, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, close_fds=True, start_new_session=True)
            result["supervisor_pid"] = process.pid
            result["supervisor_identity"] = _process_identity(process.pid)
            selector = selectors.DefaultSelector()
            selector.register(process.stdout, selectors.EVENT_READ, stdout)
            selector.register(process.stderr, selectors.EVENT_READ, stderr)
            deadline = command_deadline(policy.timeout_seconds)
            if startup_guard is not None:
                startup_guard.start()
            captured, ready, stdout_pending = 0, False, b""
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
                    data = os.read(key.fd, 65536)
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
                        if not recorded_inits:
                            raise RuntimeError("Trusted barrier could not identify the upstream PID namespace init")
                        result["namespace_inits"] = recorded_inits
                        result["launch_barrier_confirmed"] = ready = True
                        _write_json(output / "launch.json", result)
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
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        result["status"] = "launch_failed"
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
    except BaseException as exc:
        interrupted = exc
        result["status"] = "interrupted"
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if startup_guard is not None:
            result["startup_guard"] = startup_guard.snapshot()
        result["input_released"] = delivery.released
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=2)
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        pass
            result["returncode"] = process.poll()
            result["cleanup_confirmed"] = process.poll() is not None and _inits_finished(recorded_inits)
            result["status"] = _finished_status(result["status"], result["returncode"],
                namespace_observed=bool(recorded_inits), cleanup_confirmed=result["cleanup_confirmed"])
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None and not stream.closed:
                    stream.close()
        else:
            result["cleanup_confirmed"] = True
        if selector is not None:
            selector.close()
        if proxy_processes:
            result["proxy_cleanup_confirmed"] = _stop_proxy_processes(proxy_processes)
            result["proxy_processes"] = [{"supervisor_pid": item["process"].pid,
                "identity": item["identity"], "descendants": item["identities"]} for item in proxy_processes]
            result["cleanup_confirmed"] = result["cleanup_confirmed"] and result["proxy_cleanup_confirmed"]
            if not result["proxy_cleanup_confirmed"]:
                result["status"] = "cleanup_failed"
        result["wall_seconds"] = time.monotonic() - started
        _write_json(output / "result.json", result)
    if interrupted is not None:
        raise interrupted
    return result
