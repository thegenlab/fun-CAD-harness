"""Explicit root-only snapshot prototype for hosts that cannot create mounts.

This backend copies inputs and retains its output tree. It never writes back to
source folders and is never selected as a fallback by the normal mount runner.
The controller is trusted; the executed command and its descendants are not.
"""
from __future__ import annotations

import ctypes
import errno
import json
import os
from pathlib import Path
import platform
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time


GUEST_ID = 1000
GUEST_HOST_ID = 65534
IMMUTABLE_HOST_ID = 0
CLONE_NEWUSER = 0x10000000
CHILD_NAMESPACES = 0x20000000 | 0x40000000 | 0x08000000 | 0x04000000


def _inside(path, parent):
    try:
        Path(path).relative_to(parent)
        return True
    except ValueError:
        return False


def _normalize_tree(root, *, writable):
    """Change staged copies; the workload uses a nonprivileged host identity."""
    owner = GUEST_HOST_ID if writable else IMMUTABLE_HOST_ID

    def normalize(path):
        info = path.lstat()
        os.chown(path, owner, owner, follow_symlinks=False)
        if stat.S_ISLNK(info.st_mode):
            return
        if stat.S_ISDIR(info.st_mode):
            mode = 0o700 if writable else 0o555
        elif stat.S_ISREG(info.st_mode):
            mode = (0o700 if writable else 0o555) if info.st_mode & 0o111 else (0o600 if writable else 0o444)
        else:
            raise ValueError("Snapshot source contains a special entry: " + str(path))
        os.chmod(path, mode)

    normalize(root)
    for folder, directories, files in os.walk(root, followlinks=False):
        for name in directories + files:
            normalize(Path(folder) / name)


def _validate_sources(policy):
    for mount in policy.mounts:
        if mount.source.resolve(strict=True) != mount.source or not mount.source.is_dir():
            raise ValueError("Mount source changed after policy validation: " + str(mount.source))


def _prepare_snapshot(policy, rootfs):
    _validate_sources(policy)
    rootfs.mkdir()
    for mount in policy.mounts:
        target = rootfs / mount.target.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(mount.source, target, symlinks=True, copy_function=shutil.copy2)
    _normalize_tree(rootfs, writable=False)
    for mount in policy.mounts:
        if mount.access == "write":
            _normalize_tree(rootfs / mount.target.lstrip("/"), writable=True)
    # These are private ordinary directories, not tmpfs or procfs mounts.
    for relative in ("home/agent", "tmp", "run", "dev/shm"):
        target = rootfs / relative
        target.mkdir(parents=True, exist_ok=True)
        os.chown(target, GUEST_HOST_ID, GUEST_HOST_ID)
        os.chmod(target, 0o700)
    for relative in ("home", "dev"):
        os.chown(rootfs / relative, IMMUTABLE_HOST_ID, IMMUTABLE_HOST_ID)
        os.chmod(rootfs / relative, 0o555)
    for name, minor in (("null", 3), ("zero", 5), ("random", 8), ("urandom", 9)):
        target = rootfs / "dev" / name
        os.mknod(target, stat.S_IFCHR | 0o666, os.makedev(1, minor))
        os.chown(target, IMMUTABLE_HOST_ID, IMMUTABLE_HOST_ID)
        os.chmod(target, 0o666)
    if (rootfs / "proc").exists():
        raise ValueError("Snapshot prototype must not expose procfs")
    cwd = rootfs / policy.cwd.lstrip("/")
    if not cwd.is_dir() or not _inside(cwd.resolve(), rootfs):
        raise ValueError("Snapshot cwd must exist within the staged filesystem")


class _CapHeader(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]


class _CapData(ctypes.Structure):
    _fields_ = [("effective", ctypes.c_uint32), ("permitted", ctypes.c_uint32),
                ("inheritable", ctypes.c_uint32)]


class _SockFilter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte),
                ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint32)]


class _SockProgram(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ushort), ("filter", ctypes.POINTER(_SockFilter))]


def _checked(libc, name, *arguments):
    result = getattr(libc, name)(*arguments)
    if result < 0:
        number = ctypes.get_errno()
        raise OSError(number, name + ": " + os.strerror(number))
    return result


def _prctl(libc, operation, argument=0, extra=0):
    return _checked(libc, "prctl", ctypes.c_int(operation), ctypes.c_ulong(argument),
                    ctypes.c_ulong(extra), ctypes.c_ulong(0), ctypes.c_ulong(0))


def _close_other_fds(keep):
    # Run before chroot, while the helper can enumerate its own descriptors.
    for entry in Path("/proc/self/fd").iterdir():
        descriptor = int(entry.name)
        if descriptor not in keep:
            try:
                os.close(descriptor)
            except OSError as exc:
                if exc.errno != errno.EBADF:
                    raise


def _status_code(status):
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    return 128 + os.WTERMSIG(status)


def _drop_privileges(libc, filter_bytes, cap_last, lifeline_read):
    # New user namespaces start with full capabilities. Clear every set before
    # an untrusted executable is reached; UID 1000 alone would not do this.
    _prctl(libc, 47, 4)  # PR_CAP_AMBIENT / PR_CAP_AMBIENT_CLEAR_ALL
    for capability in range(cap_last + 1):
        _prctl(libc, 24, capability)  # PR_CAPBSET_DROP
    os.setresgid(GUEST_ID, GUEST_ID, GUEST_ID)
    os.setresuid(GUEST_ID, GUEST_ID, GUEST_ID)
    # A UID transition clears PDEATHSIG. Restore it before proceeding, and
    # close the race using a pipe owned only by the trusted helper parent.
    _prctl(libc, 1, signal.SIGKILL)
    try:
        if os.read(lifeline_read, 1) == b"":
            raise RuntimeError("Snapshot supervisor exited during privilege drop")
    except BlockingIOError:
        pass
    os.close(lifeline_read)
    header = _CapHeader(0x20080522, 0)
    empty = (_CapData * 2)()
    _checked(libc, "capset", ctypes.byref(header), ctypes.byref(empty))
    _prctl(libc, 38, 1)  # PR_SET_NO_NEW_PRIVS
    if not filter_bytes or len(filter_bytes) % ctypes.sizeof(_SockFilter):
        raise ValueError("Invalid exported seccomp filter")
    instructions = (_SockFilter * (len(filter_bytes) // ctypes.sizeof(_SockFilter))).from_buffer_copy(filter_bytes)
    program = _SockProgram(len(instructions), instructions)
    _checked(libc, "prctl", ctypes.c_int(22), ctypes.c_ulong(2), ctypes.byref(program),
             ctypes.c_ulong(0), ctypes.c_ulong(0))
    observed = (_CapData * 2)()
    _checked(libc, "capget", ctypes.byref(header), ctypes.byref(observed))
    caps = {name: [getattr(item, name) for item in observed]
            for name in ("effective", "permitted", "inheritable")}
    if any(any(values) for values in caps.values()):
        raise RuntimeError("Capability clearing did not take effect")
    if any(_prctl(libc, 23, capability) for capability in range(cap_last + 1)):
        raise RuntimeError("Capability bounding set is not empty")
    if any(_prctl(libc, 47, 1, capability) for capability in range(cap_last + 1)):
        raise RuntimeError("Ambient capabilities are not empty")
    return caps


def _host_identity():
    record = Path("/proc/self/stat").read_text()
    fields = record.rsplit(")", 1)[1].split()
    return {"namespace_host_pid": int(record.split(" ", 1)[0]),
            "namespace_starttime": fields[19], "namespace_process_state": fields[0]}


def _namespace_init(libc, config, filter_bytes, attestation_fd, acknowledge_fd, lifeline_read, lifeline_write, cap_last):
    os.close(lifeline_write)
    _prctl(libc, 1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    try:
        if os.read(lifeline_read, 1) == b"":
            raise RuntimeError("Snapshot supervisor exited before child initialization")
    except BlockingIOError:
        pass
    identity = _host_identity()
    os.write(attestation_fd, (json.dumps({"stage": "namespace_started", **identity}) + "\n").encode("utf-8"))
    namespaces = {name: os.readlink("/proc/self/ns/" + name)
                  for name in ("user", "pid", "net", "ipc", "uts")}
    _close_other_fds({0, 1, 2, attestation_fd, acknowledge_fd, lifeline_read})
    os.chroot(config["rootfs"])
    os.chdir("/")
    os.chdir(config["cwd"])
    caps = _drop_privileges(libc, filter_bytes, cap_last, lifeline_read)
    attestation = {"uid": os.getuid(), "euid": os.geteuid(), "gid": os.getgid(),
        "egid": os.getegid(), "groups": os.getgroups(), "caps": caps,
        "bounding_caps_empty": True, "ambient_caps_empty": True,
        "no_new_privs": _prctl(libc, 39), "seccomp": _prctl(libc, 21),
        "namespaces": namespaces, "proc_present": os.path.exists("/proc"),
        "stage": "kernel_ready", **identity}
    if not (attestation["uid"] == attestation["euid"] == GUEST_ID
            and attestation["gid"] == attestation["egid"] == GUEST_ID
            and not attestation["groups"] and attestation["no_new_privs"] == 1
            and attestation["seccomp"] == 2 and not attestation["proc_present"]):
        raise RuntimeError("Snapshot kernel state did not match the required boundary")
    for mount in config["mounts"]:
        expected = GUEST_ID if mount["access"] == "write" else IMMUTABLE_HOST_ID
        if os.stat(mount["target"]).st_uid != expected:
            raise RuntimeError("Snapshot ownership mapping is incorrect")
    attestation["mount_owners_verified"] = True
    os.write(attestation_fd, (json.dumps(attestation) + "\n").encode("utf-8"))
    os.close(attestation_fd)
    acknowledged = os.read(acknowledge_fd, 1)
    os.close(acknowledge_fd)
    if acknowledged != b"1":
        raise RuntimeError("Controller did not persist and approve the kernel attestation")
    # The trusted PID 1 remains until the main command exits. Its exit then
    # kills every namespace member, including setsid/double-fork descendants.
    command_pid = os.fork()
    if command_pid == 0:
        try:
            os.execvpe(config["command"][0], config["command"], config["env"])
        except BaseException as exc:
            os.write(2, ("Snapshot command failed to start: " + str(exc) + "\n").encode())
            os._exit(127)
    _, status = os.waitpid(command_pid, 0)
    os._exit(_status_code(status))


def _enter(config_fd, filter_fd, attestation_fd, acknowledge_fd, controller_pid):
    """Trusted helper path. No workload code runs until all checks succeed."""
    libc = ctypes.CDLL(None, use_errno=True)
    _prctl(libc, 1, signal.SIGKILL)
    if os.getppid() != controller_pid:
        raise RuntimeError("Snapshot controller exited before helper initialization")
    with os.fdopen(config_fd, "rb") as stream:
        config = json.load(stream)
    with os.fdopen(filter_fd, "rb") as stream:
        filter_bytes = stream.read()
    cap_last = int(Path("/proc/sys/kernel/cap_last_cap").read_text())
    if not 0 <= cap_last <= 255:
        raise RuntimeError("Unexpected kernel capability range")
    os.setgroups([])
    _checked(libc, "unshare", ctypes.c_int(CLONE_NEWUSER))
    os.write(attestation_fd, (json.dumps({"stage": "user_mapping_required",
        "helper_host_pid": os.getpid()}) + "\n").encode("utf-8"))
    if os.read(acknowledge_fd, 1) != b"M":
        raise RuntimeError("Controller did not install the required user mappings")
    if os.getuid() != 0 or os.getgid() != 0:
        raise RuntimeError("Trusted namespace setup requires mapped root")
    _checked(libc, "unshare", ctypes.c_int(CHILD_NAMESPACES))
    _prctl(libc, 1, signal.SIGKILL)
    if os.getppid() != controller_pid:
        raise RuntimeError("Snapshot controller exited during namespace setup")
    lifeline_read, lifeline_write = os.pipe2(os.O_CLOEXEC | os.O_NONBLOCK)
    child = os.fork()
    if child == 0:
        try:
            _namespace_init(libc, config, filter_bytes, attestation_fd, acknowledge_fd,
                            lifeline_read, lifeline_write, cap_last)
        except BaseException as exc:
            os.write(2, ("Snapshot boundary setup failed: " + str(exc) + "\n").encode())
            os._exit(125)
    os.close(lifeline_read)
    os.close(attestation_fd)
    os.close(acknowledge_fd)
    _, status = os.waitpid(child, 0)
    os.close(lifeline_write)
    return _status_code(status)


def _valid_attestation(value, expected_namespaces):
    if not isinstance(value, dict):
        return False
    namespaces = value.get("namespaces", {})
    caps = value.get("caps", {})
    return (value.get("uid") == value.get("euid") == GUEST_ID
        and value.get("gid") == value.get("egid") == GUEST_ID
        and value.get("groups") == [] and value.get("no_new_privs") == 1
        and value.get("seccomp") == 2 and value.get("proc_present") is False
        and value.get("mount_owners_verified") is True
        and value.get("host_uids") == [GUEST_HOST_ID] * 4
        and value.get("host_gids") == [GUEST_HOST_ID] * 4
        and value.get("uid_map") == [[0, 0, 1], [GUEST_ID, GUEST_HOST_ID, 1]]
        and value.get("gid_map") == [[0, 0, 1], [GUEST_ID, GUEST_HOST_ID, 1]]
        and type(value.get("namespace_host_pid")) is int and value["namespace_host_pid"] > 0
        and isinstance(value.get("namespace_starttime"), str) and value["namespace_starttime"].isdigit()
        and value.get("bounding_caps_empty") is True and value.get("ambient_caps_empty") is True
        and set(caps) == {"effective", "permitted", "inheritable"}
        and all(caps[name] == [0, 0] for name in caps)
        and set(namespaces) == set(expected_namespaces)
        and all(namespaces[name] != expected_namespaces[name] for name in namespaces))


def _persist_attestation(output, value, expected_namespaces):
    if not _valid_attestation(value, expected_namespaces):
        raise ValueError("Required kernel attestation is invalid")
    temporary = output / "kernel-attestation.pending.json"
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, output / "kernel-attestation.json")


def _install_id_maps(helper_pid):
    """Only the trusted controller retains parent-namespace mapping rights."""
    base = Path("/proc") / str(helper_pid)
    mapping = f"0 0 1\n{GUEST_ID} {GUEST_HOST_ID} 1\n"
    (base / "uid_map").write_text(mapping)
    (base / "setgroups").write_text("deny\n")
    (base / "gid_map").write_text(mapping)


def _host_credentials(pid):
    base = Path("/proc") / str(pid)
    fields = {}
    for line in (base / "status").read_text().splitlines():
        if line.startswith(("Uid:", "Gid:")):
            name, values = line.split(":", 1)
            fields["host_uids" if name == "Uid" else "host_gids"] = [int(value) for value in values.split()]
    for name in ("uid_map", "gid_map"):
        fields[name] = [[int(value) for value in line.split()]
                        for line in (base / name).read_text().splitlines()]
    return fields


def _authorize_attestation(output, value, expected_namespaces, acknowledge_fd):
    _persist_attestation(output, value, expected_namespaces)
    os.write(acknowledge_fd, b"1")
    os.close(acknowledge_fd)


def _confirmed_namespace_exit(info, identity, helper_returncode):
    from .runner import _namespace_finished
    if info is not None:
        return _namespace_finished(info, identity)
    # A normal helper setup failure may precede namespace creation. A killed
    # helper without a namespace identity does not establish cleanup.
    return helper_returncode == 125


def run_snapshot(policy, command, output_dir, input_data=None):
    """Run an explicit copied snapshot; source folders are never updated."""
    from .policy import Policy, validate_mount_contents
    from .runner import MAX_CAPTURE_BYTES, _DEFAULT_ENV, _contained_output, _seccomp_filter, SandboxUnavailable
    if not isinstance(policy, Policy):
        raise TypeError("Use a validated Policy")
    if policy.timeout_seconds is None:
        raise ValueError("Prototype backends require a finite timeout_seconds; use launch with an offline SRT or NsJail profile")
    if not isinstance(command, (list, tuple)) or not command or any(
            not isinstance(argument, str) or "\0" in argument for argument in command):
        raise ValueError("command must be a nonempty argv array without NUL")
    if input_data is not None and not isinstance(input_data, bytes):
        raise TypeError("input_data must be bytes or None")
    output = Path(output_dir).resolve()
    _contained_output(policy, output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    rootfs = output / "rootfs"
    environment = {**_DEFAULT_ENV, **dict(policy.env)}
    mounts = [{"source": str(m.source), "target": m.target, "access": m.access} for m in policy.mounts]
    result = {"schema_version": 1, "status": "launch_failed", "returncode": None,
        "cleanup_confirmed": False, "wall_seconds": 0.0, "command": list(command),
        "network": "none", "boundary": "linux_snapshot_chroot_namespaces_seccomp",
        "mounts": mounts, "cwd": policy.cwd, "timeout_seconds": policy.timeout_seconds,
        "environment_keys": sorted(environment), "resource_scope": "wall_time_and_captured_output_only",
        "snapshot_root": str(rootfs), "source_writeback": False, "procfs": "absent",
        "kernel_attestation_valid": False, "prototype": True}
    process = selector = filter_file = None
    attestation_read = attestation_write = None
    acknowledge_read = acknowledge_write = None
    namespace_info = namespace_identity = None
    attestation_buffer = b""
    expected_namespaces = {}
    interrupted = None

    def consume_attestation(chunk, *, authorize):
        nonlocal attestation_buffer, namespace_info, namespace_identity, acknowledge_write
        attestation_buffer += chunk
        if len(attestation_buffer) > 65536:
            raise ValueError("Kernel attestation exceeded its expected size")
        while b"\n" in attestation_buffer:
            line, attestation_buffer = attestation_buffer.split(b"\n", 1)
            observed = json.loads(line)
            if observed.get("stage") == "user_mapping_required":
                if not authorize or process is None or observed.get("helper_host_pid") != process.pid:
                    raise ValueError("Unexpected namespace mapping request")
                _install_id_maps(process.pid)
                os.write(acknowledge_write, b"M")
                continue
            pid = observed.get("namespace_host_pid")
            starttime = observed.get("namespace_starttime")
            if type(pid) is not int or pid <= 0 or not isinstance(starttime, str) or not starttime.isdigit():
                raise ValueError("Kernel namespace identity is invalid")
            namespace_info = {"child-pid": pid}
            namespace_identity = (observed.get("namespace_process_state", "S"), starttime)
            if observed.get("stage") == "kernel_ready":
                observed.update(_host_credentials(pid))
                if authorize and acknowledge_write is not None:
                    _authorize_attestation(output, observed, expected_namespaces, acknowledge_write)
                    acknowledge_write = None
                else:
                    _persist_attestation(output, observed, expected_namespaces)
                result["kernel_attestation_valid"] = True
            elif observed.get("stage") != "namespace_started":
                raise ValueError("Unknown kernel attestation stage")
    try:
        if os.name != "posix" or platform.system() != "Linux" or os.geteuid() != 0:
            raise SandboxUnavailable("Snapshot prototype requires Linux root with chroot, chown and user namespace support")
        _validate_sources(policy)
        validate_mount_contents(policy)
        _prepare_snapshot(policy, rootfs)
        result["preparation_seconds"] = time.monotonic() - started
        expected_namespaces = {name: os.readlink("/proc/self/ns/" + name)
                               for name in ("user", "pid", "net", "ipc", "uts")}
        filter_file = _seccomp_filter()
        attestation_read, attestation_write = os.pipe2(os.O_CLOEXEC | os.O_NONBLOCK)
        acknowledge_read, acknowledge_write = os.pipe2(os.O_CLOEXEC)
        with tempfile.TemporaryFile() as configuration, tempfile.TemporaryFile() as stdin, \
                (output / "stdout.log").open("wb") as stdout, (output / "stderr.log").open("wb") as stderr:
            config = {"rootfs": str(rootfs), "cwd": policy.cwd, "command": list(command),
                      "env": environment, "mounts": mounts}
            configuration.write(json.dumps(config).encode("utf-8"))
            configuration.seek(0)
            if input_data:
                stdin.write(input_data)
                stdin.seek(0)
            arguments = [sys.executable, "-I", str(Path(__file__).resolve()), "--_enter",
                         str(configuration.fileno()), str(filter_file.fileno()), str(attestation_write),
                         str(acknowledge_read), str(os.getpid())]
            process = subprocess.Popen(arguments, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env={}, cwd="/", close_fds=True,
                pass_fds=(configuration.fileno(), filter_file.fileno(), attestation_write, acknowledge_read), start_new_session=True)
            os.close(attestation_write)
            attestation_write = None
            os.close(acknowledge_read)
            acknowledge_read = None
            result["supervisor_pid"] = process.pid
            selector = selectors.DefaultSelector()
            selector.register(process.stdout, selectors.EVENT_READ, stdout)
            selector.register(process.stderr, selectors.EVENT_READ, stderr)
            selector.register(attestation_read, selectors.EVENT_READ, "attestation")
            captured = 0
            deadline = time.monotonic() + policy.timeout_seconds
            result["status"] = "completed"
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    result["status"] = "timeout"
                    break
                for key, _ in selector.select(min(0.1, remaining)):
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    if key.data == "attestation":
                        consume_attestation(chunk, authorize=True)
                        continue
                    key.data.write(chunk[:max(0, MAX_CAPTURE_BYTES - captured)])
                    captured += len(chunk)
                    if captured > MAX_CAPTURE_BYTES:
                        result["status"] = "output_limit"
                        break
                if result["status"] == "output_limit":
                    break
            if result["status"] == "completed":
                try:
                    process.wait(timeout=max(0.01, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    result["status"] = "timeout"
            result["captured_bytes"] = min(captured, MAX_CAPTURE_BYTES)
        if not result["kernel_attestation_valid"] and result["status"] == "completed":
            result["status"] = "launch_failed"
            result["error"] = {"type": "SandboxUnavailable", "message": "Required kernel attestation is missing or invalid"}
    except (OSError, ValueError, SandboxUnavailable) as exc:
        result["status"] = "launch_failed"
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
    except BaseException as exc:
        interrupted = exc
        result["status"] = "interrupted"
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if process is not None:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                process.wait(timeout=5)
                result["supervisor_reaped"] = True
                if attestation_read is not None:
                    try:
                        consume_attestation(os.read(attestation_read, 65536), authorize=False)
                    except (BlockingIOError, ValueError, OSError) as exc:
                        result["attestation_cleanup_error"] = str(exc)
                if namespace_info is not None:
                    result["namespace_pid"] = namespace_info["child-pid"]
                result["cleanup_confirmed"] = _confirmed_namespace_exit(namespace_info, namespace_identity, process.returncode)
                if not result["cleanup_confirmed"]:
                    result["status"] = "cleanup_failed"
            except subprocess.TimeoutExpired:
                result["status"] = "cleanup_failed"
            result["returncode"] = process.poll()
            for stream in (process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
        else:
            result["cleanup_confirmed"] = True
        if selector is not None:
            selector.close()
        if filter_file is not None:
            filter_file.close()
        for descriptor in (attestation_read, attestation_write, acknowledge_read, acknowledge_write):
            if descriptor is not None:
                os.close(descriptor)
        if result["status"] == "completed" and result["returncode"] != 0:
            result["status"] = "command_failed"
        result["wall_seconds"] = time.monotonic() - started
        (output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if interrupted is not None:
        raise interrupted
    return result


if __name__ == "__main__":
    if len(sys.argv) != 7 or sys.argv[1] != "--_enter":
        raise SystemExit("Use the explicit run_snapshot API; this helper has no automatic fallback")
    try:
        raise SystemExit(_enter(*(int(value) for value in sys.argv[2:])))
    except Exception as exc:
        os.write(2, ("Snapshot helper failed: " + str(exc) + "\n").encode())
        raise SystemExit(125)
