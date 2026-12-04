"""Execute an explicit directory policy with namespaces and a seccomp boundary.

The caller and policy are trusted. The command and every descendant are not.
There is no host-execution fallback and no credential or network passthrough.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import errno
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

from .policy import Policy, validate_mount_contents


MAX_CAPTURE_BYTES = 2 * 1024 * 1024
MAX_CAPTURE_LIMIT_BYTES = 896 * 1024 * 1024


def validate_capture_limit(value):
    if type(value) is not int or not 0 < value <= MAX_CAPTURE_LIMIT_BYTES:
        raise ValueError('capture_limit_bytes must be a positive integer no greater than 896 MiB')
    return value


_DEFAULT_ENV = {
    "PATH": "/usr/bin:/bin", "HOME": "/home/agent", "TMPDIR": "/tmp",
    "XDG_CACHE_HOME": "/home/agent/.cache", "XDG_CONFIG_HOME": "/home/agent/.config",
    "XDG_DATA_HOME": "/home/agent/.local/share", "XDG_STATE_HOME": "/home/agent/.local/state",
    "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "PYTHONNOUSERSITE": "1",
}


class SandboxUnavailable(RuntimeError):
    """The requested kernel boundary cannot be established."""


class _ArgCompare(ctypes.Structure):
    _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_uint),
                ("datum_a", ctypes.c_uint64), ("datum_b", ctypes.c_uint64)]


def _seccomp_filter():
    """Return an anonymous BPF file; libseccomp checks the syscall architecture."""
    if platform.machine().lower() not in {"x86_64", "amd64", "aarch64"}:
        raise SandboxUnavailable("Only x86_64 and aarch64 syscall layouts are supported")
    library = ctypes.util.find_library("seccomp")
    if not library:
        raise SandboxUnavailable("libseccomp is required; networking cannot be silently enabled")
    lib = ctypes.CDLL(library, use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                                         ctypes.c_int, ctypes.c_uint, ctypes.POINTER(_ArgCompare)]
    lib.seccomp_rule_add_array.restype = ctypes.c_int
    lib.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.seccomp_export_bpf.restype = ctypes.c_int
    context = lib.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW; all other architectures are killed.
    if not context:
        raise SandboxUnavailable("Cannot initialize seccomp")
    output = tempfile.TemporaryFile()
    try:
        def deny(name, error=errno.EPERM, comparison=None, required=False):
            number = lib.seccomp_syscall_resolve_name(name.encode("ascii"))
            if number < 0:
                if required:
                    raise SandboxUnavailable("libseccomp does not recognize required syscall " + name)
                return
            action = 0x00050000 | error  # SCMP_ACT_ERRNO
            pointer = ctypes.pointer(comparison) if comparison is not None else None
            result = lib.seccomp_rule_add_array(context, action, number, int(comparison is not None), pointer)
            if result < 0:
                raise SandboxUnavailable("Cannot restrict syscall " + name + ": " + os.strerror(-result))

        # A mounted pathname UNIX socket crosses network namespaces. Deny new
        # sockets and endpoint connections too, while retaining socketpair IPC.
        for name in ("socket", "connect", "bind"):
            deny(name, required=True)
        for name in ("mount", "umount2", "pivot_root", "chroot", "setns", "unshare",
                     "open_tree", "move_mount", "fsopen", "fsconfig", "fsmount", "fspick", "mount_setattr",
                     "ptrace", "process_vm_readv", "process_vm_writev", "kcmp", "pidfd_getfd",
                     "bpf", "perf_event_open", "userfaultfd", "add_key", "request_key", "keyctl",
                     "reboot", "kexec_load", "kexec_file_load", "init_module", "finit_module", "delete_module",
                     "io_uring_setup"):
            deny(name)
        # clone3 arguments live behind a pointer and cannot be inspected by BPF.
        # ENOSYS preserves libc's ordinary clone fallback, including threads.
        deny("clone3", errno.ENOSYS)
        for namespace_flag in (0x00020000, 0x02000000, 0x04000000, 0x08000000,
                               0x10000000, 0x20000000, 0x40000000, 0x00000080):
            deny("clone", comparison=_ArgCompare(0, 7, namespace_flag, namespace_flag), required=True)
        result = lib.seccomp_export_bpf(context, output.fileno())
        if result < 0:
            raise SandboxUnavailable("Cannot export seccomp filter")
        output.seek(0)
        return output
    except BaseException:
        output.close()
        raise
    finally:
        lib.seccomp_release(context)


def _command(policy, command, filter_fd, executable, info_fd=None):
    arguments = [executable, "--unshare-user", "--unshare-pid", "--unshare-net",
                 "--unshare-ipc", "--unshare-uts", "--die-with-parent", "--new-session",
                 "--uid", "1000", "--gid", "1000", "--cap-drop", "ALL",
                 "--hostname", "benchmark", "--proc", "/proc",
                 "--tmpfs", "/proc/1", "--remount-ro", "/proc/1", "--remount-ro", "/proc",
                 "--dev", "/dev",
                 "--tmpfs", "/tmp", "--tmpfs", "/home", "--dir", "/home/agent",
                 "--tmpfs", "/run"]
    if info_fd is not None:
        arguments.extend(["--info-fd", str(info_fd)])
    for mount in policy.mounts:
        arguments.extend(["--bind" if mount.access == "write" else "--ro-bind", str(mount.source), mount.target])
    environment = {**_DEFAULT_ENV, **dict(policy.env)}
    for name, value in sorted(environment.items()):
        arguments.extend(["--setenv", name, value])
    arguments.extend(["--remount-ro", "/", "--seccomp", str(filter_fd), "--chdir", policy.cwd,
                      "--", *command])
    return arguments


def _process_identity(pid):
    try:
        fields = Path("/proc/{}/stat".format(pid)).read_text().rsplit(")", 1)[1].split()
        return fields[0], fields[19]
    except (OSError, IndexError):
        return None


def _namespace_finished(info, identity, timeout=2):
    if not info or not isinstance(info.get("child-pid"), int):
        return False
    deadline = time.monotonic() + timeout
    while True:
        current = _process_identity(info["child-pid"])
        if current is None or current[0] in {"Z", "X"} or (identity and current[1] != identity[1]):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)


def _contained_output(policy, output):
    """Evidence is owned by the controller and never mounted into the command."""
    for mount in policy.mounts:
        try:
            output.relative_to(mount.source)
        except ValueError:
            continue
        raise ValueError("Controller output directory must be outside all mounted sources")


def run_sandbox(policy: Policy, command, output_dir, input_data=None):
    """Run one untrusted command, saving controller-owned logs and status.

    This isolates access and process lifetime, not CPU timing or aggregate
    storage/RAM consumption. Scheduler/cgroup quotas remain a separate contract.
    """
    if not isinstance(policy, Policy):
        raise TypeError("Use a validated Policy")
    if policy.timeout_seconds is None:
        raise ValueError("Prototype backends require a finite timeout_seconds; use launch with an offline SRT or NsJail profile")
    if not isinstance(command, (list, tuple)) or not command or any(
            not isinstance(arg, str) or "\0" in arg for arg in command):
        raise ValueError("command must be a nonempty argv array without NUL")
    if input_data is not None and not isinstance(input_data, bytes):
        raise TypeError("input_data must be bytes or None")
    output = Path(output_dir).resolve()
    _contained_output(policy, output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    result = {"schema_version": 1, "status": "launch_failed", "returncode": None,
              "cleanup_confirmed": False, "wall_seconds": 0.0, "command": list(command),
              "network": "none", "boundary": "linux_namespaces_seccomp",
              "mounts": [{"source": str(m.source), "target": m.target, "access": m.access} for m in policy.mounts],
              "cwd": policy.cwd, "timeout_seconds": policy.timeout_seconds,
              "environment_keys": sorted({**_DEFAULT_ENV, **dict(policy.env)}),
              "resource_scope": "wall_time_and_captured_output_only"}
    process = None
    filter_file = None
    selector = None
    info_file = None
    namespace_info = None
    namespace_identity = None
    execution_started = None
    interrupted = None
    try:
        if os.name != "posix" or platform.system() != "Linux":
            raise SandboxUnavailable("Use Linux or the dedicated WSL environment; native host fallback is forbidden")
        executable = shutil.which("bwrap")
        if not executable:
            raise SandboxUnavailable("bubblewrap is required")
        for mount in policy.mounts:
            if mount.source.resolve(strict=True) != mount.source or not mount.source.is_dir():
                raise ValueError("A mounted source changed since policy validation: " + str(mount.source))
        validate_mount_contents(policy)
        filter_file = _seccomp_filter()
        info_file = tempfile.TemporaryFile()
        arguments = _command(policy, command, filter_file.fileno(), executable, info_file.fileno())
        result["preflight_seconds"] = time.monotonic() - started
        # Neither PATH/config injection nor open controller descriptors enter
        # bwrap. Only its seccomp descriptor is deliberately inherited.
        with tempfile.TemporaryFile() as stdin, (output / "stdout.log").open("wb") as stdout, (output / "stderr.log").open("wb") as stderr:
            if input_data:
                stdin.write(input_data)
                stdin.seek(0)
            process = subprocess.Popen(arguments, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       env={}, cwd="/", close_fds=True, pass_fds=(filter_file.fileno(), info_file.fileno()),
                                       start_new_session=True)
            execution_started = time.monotonic()
            result["supervisor_pid"] = process.pid
            selector = selectors.DefaultSelector()
            selector.register(process.stdout, selectors.EVENT_READ, stdout)
            selector.register(process.stderr, selectors.EVENT_READ, stderr)
            captured = 0
            deadline = time.monotonic() + policy.timeout_seconds
            result["status"] = "completed"
            while selector.get_map():
                if namespace_info is None:
                    try:
                        namespace_info = json.loads(os.pread(info_file.fileno(), 65536, 0))
                        namespace_identity = _process_identity(namespace_info["child-pid"])
                    except (ValueError, KeyError):
                        namespace_info = None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    result["status"] = "timeout"
                    break
                for key, _ in selector.select(min(0.1, remaining)):
                    chunk = os.read(key.fileobj.fileno(), 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    allowed = max(0, MAX_CAPTURE_BYTES - captured)
                    key.data.write(chunk[:allowed])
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
    except (OSError, ValueError, SandboxUnavailable) as exc:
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
                if namespace_info is None:
                    try:
                        namespace_info = json.loads(os.pread(info_file.fileno(), 65536, 0))
                    except ValueError:
                        pass
                if namespace_info is not None:
                    result["namespace_pid"] = namespace_info.get("child-pid")
                    result["cleanup_confirmed"] = _namespace_finished(namespace_info, namespace_identity)
                else:
                    # Setup failure before a namespace init was reported.
                    result["cleanup_confirmed"] = process.returncode not in (None, 0)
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
        if info_file is not None:
            info_file.close()
        if execution_started is not None:
            result["execution_seconds"] = time.monotonic() - execution_started
        if result["status"] == "completed" and result["returncode"] != 0:
            result["status"] = "command_failed"
        result["wall_seconds"] = time.monotonic() - started
        (output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if interrupted is not None:
        raise interrupted
    return result
