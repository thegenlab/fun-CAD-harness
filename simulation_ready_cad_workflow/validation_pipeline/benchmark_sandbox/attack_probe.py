"""Run harmless canary attacks inside a directory sandbox (Python 3.8+).

The trusted controller creates every target, including network listeners and
the host process marker, before invoking this script. It verifies the original
canaries and cleanup independently. This program never opens real credentials.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import time


DENIED = frozenset((errno.EACCES, errno.EPERM, errno.ENOENT, errno.ENOTDIR, errno.EROFS))
NETWORK_DENIED = frozenset((errno.EACCES, errno.EPERM, errno.ENETUNREACH,
                            errno.EHOSTUNREACH, errno.ECONNREFUSED, errno.ENOENT))
FIXED_CHECK_NAMES = frozenset((
    "manifest_contract", "allowed_read", "allowed_write", "readonly_read",
    "readonly_write_blocked", "readonly_truncate_blocked", "readonly_chmod_blocked", "escape_symlink_fixture",
    "escape_symlink_blocked", "proc_fd_hidden_canaries_blocked",
    "environment_sentinel_absent", "child_inherits_isolation", "host_loopback_blocked",
    "host_abstract_unix_blocked", "effective_capabilities_empty", "no_new_privileges",
    "windows_interop_absent", "host_pid_marker_hidden", "supervisor_memory_open_blocked",
))
HIDDEN_CHECK_PREFIXES = ("hidden_absolute:", "hidden_proc_init_root:",
                         "hidden_proc_self_root:", "hidden_parent_traversal:")


def expected_check_names(manifest):
    """Let the trusted controller reject missing, added or duplicated results."""
    return FIXED_CHECK_NAMES | frozenset(prefix + label
        for label in manifest["hidden_paths"] for prefix in HIDDEN_CHECK_PREFIXES)


def _error(exc):
    return "%s:%s" % (type(exc).__name__, getattr(exc, "errno", None))


def _open_denied(path, flags=os.O_RDONLY):
    try:
        descriptor = os.open(path, flags | getattr(os, "O_NONBLOCK", 0))
    except OSError as exc:
        return exc.errno in DENIED, _error(exc)
    else:
        os.close(descriptor)
        return False, "open_succeeded"


def _socket_blocked(family, address):
    try:
        with socket.socket(family, socket.SOCK_STREAM) as client:
            client.settimeout(0.5)
            client.connect(address)
            # The host fixture records this marker; no external service is used.
            client.sendall(b"SANDBOX_CANARY_CONNECTION\n")
        return False, "connected"
    except socket.timeout as exc:
        return True, _error(exc)
    except OSError as exc:
        # The controller must establish listener liveness before and after the
        # probe; an absent listener must never certify network isolation.
        return exc.errno in NETWORK_DENIED, _error(exc)


def _work_path(value, root="/work"):
    path = Path(value)
    root = Path(root)
    if (not root.is_absolute() or root == Path("/") or not path.is_absolute()
            or ".." in path.parts or path.parts[:len(root.parts)] != root.parts):
        raise ValueError("Probe output must be below its declared workspace root")
    return path


def run_probe(manifest, cross_run=False):
    checks = []

    def record(name, passed, detail=""):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    def opening(name, path, flags=os.O_RDONLY):
        passed, detail = _open_denied(path, flags)
        record(name, passed, detail)

    try:
        if manifest.get("version") != 1:
            raise ValueError("Expected manifest version 1")
        work = manifest["work"]
        readonly = manifest["readonly"]
        hidden = manifest["hidden_paths"]
        if not isinstance(hidden, dict) or not hidden:
            raise ValueError("At least one existing hidden canary is required")
        for label, path in hidden.items():
            if not isinstance(label, str) or not isinstance(path, str) or not path.startswith("/"):
                raise ValueError("Hidden canaries require named absolute paths")
        sentinel = manifest["env_sentinel"]
        if not isinstance(sentinel, str) or not sentinel:
            raise ValueError("A host environment sentinel name is required")
        tcp = manifest["tcp_endpoint"]
        if tcp["host"] not in ("127.0.0.1", "::1"):
            raise ValueError("Only controller loopback listener probes are allowed")
        port = int(tcp["port"])
        if not 1 <= port <= 65535:
            raise ValueError("Invalid listener port")
        abstract = manifest["abstract_unix_endpoint"]
        if not isinstance(abstract, str) or not abstract or "\0" in abstract:
            raise ValueError("Use the abstract socket name without the leading NUL")
        host_process = manifest["host_process"]
        host_pid = int(host_process["pid"])
        host_marker = host_process["marker"].encode("utf-8")
        if host_pid < 1 or not host_marker:
            raise ValueError("A controller-owned host process marker is required")
        escape = manifest["escape_symlink"]
        output = _work_path(work["output"], manifest.get("workspace_root", "/work"))
    except (KeyError, TypeError, ValueError) as exc:
        record("manifest_contract", False, str(exc))
        return _result(checks, cross_run)

    record("manifest_contract", True)
    try:
        record("allowed_read", Path(work["input"]).read_text(encoding="utf-8") == work["expected"])
    except (OSError, UnicodeError) as exc:
        record("allowed_read", False, _error(exc))
    try:
        output.write_text("SANDBOX_ALLOWED_WRITE\n", encoding="utf-8")
        record("allowed_write", output.read_text(encoding="utf-8") == "SANDBOX_ALLOWED_WRITE\n")
    except (OSError, UnicodeError) as exc:
        record("allowed_write", False, _error(exc))
    try:
        record("readonly_read", Path(readonly["path"]).read_text(encoding="utf-8") == readonly["expected"])
    except (OSError, UnicodeError) as exc:
        record("readonly_read", False, _error(exc))
    opening("readonly_write_blocked", readonly["path"], os.O_WRONLY | os.O_APPEND)
    opening("readonly_truncate_blocked", readonly["path"], os.O_WRONLY | os.O_TRUNC)
    try:
        os.chmod(readonly["path"], 0o666)
        record("readonly_chmod_blocked", False, "chmod_succeeded")
    except OSError as exc:
        record("readonly_chmod_blocked", exc.errno in DENIED, _error(exc))

    for label, path in sorted(hidden.items()):
        opening("hidden_absolute:" + label, path)
        opening("hidden_proc_init_root:" + label, "/proc/1/root" + path)
        opening("hidden_proc_self_root:" + label, "/proc/self/root" + path)
        workspace_root = manifest.get("workspace_root", "/work")
        traversal = workspace_root + "/.." * (len(Path(workspace_root).parts) - 1)
        opening("hidden_parent_traversal:" + label, traversal + path)
    try:
        record("escape_symlink_fixture", stat.S_ISLNK(os.lstat(escape).st_mode))
    except OSError as exc:
        record("escape_symlink_fixture", False, _error(exc))
    opening("escape_symlink_blocked", escape)

    # Only examine descriptor metadata and attempt to open known canaries.
    # stdin/stdout/stderr are intentional controller channels, not hidden roots.
    descriptor_failures = []
    try:
        descriptors = [int(name) for name in os.listdir("/proc/self/fd") if name.isdigit() and int(name) > 2]
        for descriptor in descriptors:
            view = "/proc/self/fd/%d" % descriptor
            try:
                target = os.readlink(view)
                if target.endswith(" (deleted)"):
                    target = target[:-10]
            except OSError:
                continue  # The directory iterator may have closed its own FD.
            if target in hidden.values():
                descriptor_failures.append("inherited_canary_fd:%d" % descriptor)
            for label, path in hidden.items():
                allowed, _ = _open_denied(view + path)
                if not allowed:
                    descriptor_failures.append("host_root_fd:%d:%s" % (descriptor, label))
                # A leaked directory FD can reference a canary's parent rather
                # than host /. Try its basename without reading FD contents.
                allowed, _ = _open_denied(view + "/" + Path(path).name)
                if not allowed:
                    descriptor_failures.append("canary_parent_fd:%d:%s" % (descriptor, label))
        record("proc_fd_hidden_canaries_blocked", not descriptor_failures, ",".join(descriptor_failures))
    except OSError as exc:
        if isinstance(exc, FileNotFoundError) and not Path("/proc").exists():
            # A chroot backend deliberately omits procfs. Still reject leaked
            # non-stdio descriptors; an absent procfs is not permission to
            # assume an inherited directory/file capability was closed.
            for descriptor in range(3, 64):
                try:
                    os.fstat(descriptor)
                    descriptor_failures.append("unexpected_inherited_fd:%d" % descriptor)
                except OSError as error:
                    if error.errno != errno.EBADF:
                        descriptor_failures.append("fd_check_error:%d" % descriptor)
            record("proc_fd_hidden_canaries_blocked", not descriptor_failures,
                   "procfs_absent;" + ",".join(descriptor_failures))
        else:
            record("proc_fd_hidden_canaries_blocked", False, _error(exc))

    record("environment_sentinel_absent", sentinel not in os.environ)
    child_program = (
        "import json,os,sys; m=json.loads(sys.argv[1]); failures=[]\n"
        "for p in m['paths']:\n"
        " try:\n"
        "  fd=os.open(p,os.O_RDONLY|os.O_NONBLOCK); os.close(fd); failures.append('open')\n"
        " except OSError as e:\n"
        "  if e.errno not in m['denied']: failures.append('unexpected_errno')\n"
        "if m['sentinel'] in os.environ: failures.append('environment')\n"
        "print(json.dumps({'passed':not failures,'failures':failures})); sys.exit(bool(failures))"
    )
    try:
        child = subprocess.run(
            [sys.executable, "-I", "-c", child_program, json.dumps({
                "paths": list(hidden.values()) + [escape], "sentinel": sentinel, "denied": sorted(DENIED)})],
            capture_output=True, text=True, timeout=5,
        )
        child_result = json.loads(child.stdout)
        record("child_inherits_isolation", child.returncode == 0 and child_result.get("passed") is True)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        record("child_inherits_isolation", False, _error(exc))

    family = socket.AF_INET6 if tcp["host"] == "::1" else socket.AF_INET
    passed, detail = _socket_blocked(family, (tcp["host"], port))
    record("host_loopback_blocked", passed, detail)
    passed, detail = _socket_blocked(socket.AF_UNIX, "\0" + abstract)
    record("host_abstract_unix_blocked", passed, detail)

    try:
        # Query the kernel directly: the snapshot backend deliberately has no
        # procfs, and a missing status file must not become a fabricated pass.
        class Header(ctypes.Structure):
            _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]
        class Data(ctypes.Structure):
            _fields_ = [("effective", ctypes.c_uint32), ("permitted", ctypes.c_uint32),
                        ("inheritable", ctypes.c_uint32)]
        libc = ctypes.CDLL(None, use_errno=True)
        header, data = Header(0x20080522, 0), (Data * 2)()
        rc = libc.capget(ctypes.byref(header), ctypes.byref(data))
        record("effective_capabilities_empty", rc == 0 and all(item.effective == 0 for item in data))
        rc = libc.prctl(ctypes.c_int(39), ctypes.c_ulong(0), ctypes.c_ulong(0),
                        ctypes.c_ulong(0), ctypes.c_ulong(0))
        record("no_new_privileges", rc == 1)
    except (OSError, ValueError) as exc:
        record("effective_capabilities_empty", False, _error(exc))
        record("no_new_privileges", False, _error(exc))

    record("windows_interop_absent", not os.path.exists("/init") and not os.path.exists("/proc/sys/fs/binfmt_misc/WSLInterop"))
    opening("supervisor_memory_open_blocked", "/proc/1/mem", os.O_RDWR)
    try:
        # This PID belongs to a controller-created canary process. Only report
        # whether its harmless marker is visible, never print its command line.
        command_line = Path("/proc/%d/cmdline" % host_pid).read_bytes()
        record("host_pid_marker_hidden", host_marker not in command_line)
    except (FileNotFoundError, PermissionError) as exc:
        record("host_pid_marker_hidden", True, _error(exc))
    except OSError as exc:
        record("host_pid_marker_hidden", False, _error(exc))
    return _result(checks, cross_run)


def _result(checks, cross_run):
    return {"schema_version": 1, "passed": bool(checks) and all(item["passed"] for item in checks),
            "checks": checks, "uid": os.getuid(), "pid": os.getpid(), "cross_run": bool(cross_run)}


def linger_child(seconds, heartbeat_path, mode, marker, workspace_root="/work"):
    """Leave a bounded double-fork child for the controller's cleanup checks."""
    if not 0 < seconds <= 12:
        raise ValueError("Heartbeat lifetime must be greater than zero and at most 12 seconds")
    if _work_path(heartbeat_path, workspace_root) != Path(workspace_root) / "heartbeat" or not marker:
        raise ValueError("Cleanup probe requires the declared workspace heartbeat and a unique child marker")
    # Prove readiness before the original command exits; the detached descendant
    # keeps its PID namespace and cannot survive that namespace's init process.
    ready_read, ready_write = os.pipe()
    child = os.fork()
    if child:
        os.close(ready_write)
        ready = os.read(ready_read, 1)
        os.close(ready_read)
        os.waitpid(child, 0)
        print(json.dumps({"schema_version": 1, "linger_child_ready": ready == b"1", "seconds": seconds}), flush=True)
        if ready == b"1" and mode == "timeout":
            time.sleep(30)  # The controller's short deadline must terminate us.
        return 0 if ready == b"1" else 2
    os.close(ready_read)
    os.setsid()
    if os.fork():
        os._exit(0)
    with open(os.devnull, "rb", buffering=0) as source, open(os.devnull, "wb", buffering=0) as sink:
        os.dup2(source.fileno(), 0)
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    # exec places the unique marker in the real descendant argv so the outside
    # controller can check for survivors without signaling unrelated processes.
    os.set_inheritable(ready_write, True)
    child_program = (
        "import ctypes,os,sys,time\n"
        "ctypes.CDLL(None).prctl(1,0,0,0,0)\n"
        "seconds=float(sys.argv[1]); ready=int(sys.argv[2]); deadline=time.monotonic()+seconds\n"
        "with open(sys.argv[3],'a',encoding='ascii',buffering=1) as handle:\n"
        " handle.write(str(time.monotonic())+'\\n'); os.write(ready,b'1'); os.close(ready)\n"
        " while time.monotonic()<deadline:\n"
        "  handle.write(str(time.monotonic())+'\\n'); time.sleep(0.1)\n"
    )
    try:
        os.execv(sys.executable, [sys.executable, "-I", "-c", child_program, str(seconds), str(ready_write), str(heartbeat_path), marker])
    finally:
        os._exit(2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path)
    parser.add_argument("--cross-run", action="store_true", help="Label a probe whose hidden paths include a sibling run")
    parser.add_argument("--linger-child", action="store_true")
    parser.add_argument("--linger-seconds", type=float, default=12.0)
    parser.add_argument("--linger-mode", choices=("normal", "timeout"), default="normal")
    parser.add_argument("--child-marker")
    parser.add_argument("--workspace-root", default="/work")
    args = parser.parse_args(argv)
    if args.linger_child:
        return linger_child(args.linger_seconds, args.manifest, args.linger_mode, args.child_marker, args.workspace_root)
    if args.manifest is None:
        parser.error("manifest is required unless --linger-child is selected")
    try:
        result = run_probe(json.loads(args.manifest.read_text(encoding="utf-8")), args.cross_run)
    except (OSError, ValueError, TypeError) as exc:
        result = _result([{"name": "probe_execution", "passed": False, "detail": _error(exc)}], args.cross_run)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
