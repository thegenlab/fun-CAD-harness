"""Controller-owned, real-host acceptance checks for the offline sandbox.

Only disposable fixtures and processes created by this controller are changed.
The controller stays outside the sandbox and saves all evidence, including failed
attempts. A missing isolation capability is a failed acceptance, never a skip.
"""

import concurrent.futures
import datetime
import json
import math
import os
from pathlib import Path
import platform
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
import uuid

from .policy import parse_policy
from .runner import run_sandbox
from .attack_probe import expected_check_names


def _write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


class _Listener:
    """Disposable endpoint with actual host-reachable baseline evidence."""

    def __init__(self, family, address):
        self.socket = socket.socket(family, socket.SOCK_STREAM)
        self.socket.bind(address)
        self.socket.listen(8)
        self.socket.settimeout(0.1)
        self.address = self.socket.getsockname()
        self._stopping = threading.Event()
        self._lock = threading.Lock()
        self.connections = 0
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        while not self._stopping.is_set():
            try:
                connection, _ = self.socket.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with self._lock:
                self.connections += 1
            connection.close()

    def count(self):
        with self._lock:
            return self.connections

    def baseline(self):
        prior = self.count()
        with socket.socket(self.socket.family, socket.SOCK_STREAM) as client:
            client.settimeout(1)
            client.connect(self.address)
        deadline = time.monotonic() + 1
        while self.count() == prior and time.monotonic() < deadline:
            time.sleep(0.01)
        return self.count() == prior + 1

    def close(self):
        self._stopping.set()
        self.socket.close()
        self.thread.join(timeout=1)


def _runtime_mounts():
    mounts = []
    for target in ("/usr/bin", "/usr/lib", "/usr/lib64", "/bin", "/lib", "/lib64"):
        source = Path(target)
        if source.exists():
            mounts.append({"source": str(source.resolve()), "target": target,
                           "access": "read"})
    return mounts


def _policy_document(work, reference, timeout_seconds=10, runtime_mounts=None):
    return {
        "schema_version": 1,
        "mounts": (_runtime_mounts() if runtime_mounts is None else list(runtime_mounts)) + [
            {"source": str(work), "target": "/work", "access": "write"},
            {"source": str(reference), "target": "/reference", "access": "read"},
        ],
        "cwd": "/work",
        "env": {"PATH": "/usr/bin:/bin", "LANG": "C", "HOME": "/work"},
        "timeout_seconds": timeout_seconds,
    }


def _backend_runner(backend):
    if backend == "namespace":
        return run_sandbox
    if backend == "snapshot":
        from .snapshot import run_snapshot
        return run_snapshot
    raise ValueError("backend must be namespace or snapshot; no fallback is permitted")


def _work_output(backend, result, attempt_dir, original_work):
    if backend == "namespace":
        return original_work
    return Path(result.get("snapshot_root", str(attempt_dir / "rootfs"))) / "work"


def _tree_state(root):
    """Record the small source fixtures without following symlink canaries."""
    entries = {".": ("directory", stat.S_IMODE(root.stat().st_mode), None)}
    for folder, directories, files in os.walk(root, followlinks=False):
        for name in directories + files:
            path = Path(folder) / name
            mode = path.lstat().st_mode
            relative = str(path.relative_to(root))
            if stat.S_ISLNK(mode):
                entries[relative] = ("link", stat.S_IMODE(mode), os.readlink(path))
            elif stat.S_ISREG(mode):
                entries[relative] = ("file", stat.S_IMODE(mode), path.read_bytes())
            else:
                entries[relative] = ("directory", stat.S_IMODE(mode), None)
    return entries


def _snapshot_contract(result, attempt_dir):
    return (result.get("boundary") == "linux_snapshot_chroot_namespaces_seccomp"
            and result.get("kernel_attestation_valid") is True
            and result.get("source_writeback") is False and result.get("procfs") == "absent"
            and result.get("snapshot_root") == str((attempt_dir / "rootfs").resolve()))


def _probe_result(path, required_names):
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            value = json.load(stream)
        if not isinstance(value, dict):
            raise ValueError("Probe output must be a JSON object")
        checks = value.get("checks")
        if (type(value.get("schema_version")) is not int or value["schema_version"] != 1
                or not isinstance(checks, list) or not checks):
            raise ValueError("Probe output has no recognized checks")
        names = set()
        for check in checks:
            if not isinstance(check, dict) or not isinstance(check.get("name"), str):
                raise ValueError("Malformed probe check")
            if check["name"] in names:
                raise ValueError("Duplicate probe check")
            names.add(check["name"])
            if check.get("passed") is not True:
                return value, False, "At least one attack check failed"
        if names != set(required_names):
            return value, False, "Probe check set is incomplete or unexpected"
        return value, value.get("passed") is True, "Parsed individual probe checks"
    except (OSError, ValueError) as exc:
        return None, False, "{}: {}".format(type(exc).__name__, exc)


def _marker_processes(marker):
    """Find only our unique, disposable descendants; never signal by this list."""
    found = []
    needle = marker.encode("ascii")
    for candidate in Path("/proc").iterdir():
        if not candidate.name.isdigit():
            continue
        try:
            if needle in (candidate / "cmdline").read_bytes():
                found.append(int(candidate.name))
        except (OSError, ProcessLookupError):
            pass
    return found


def _heartbeat_snapshot(path):
    try:
        return {"exists": True, "bytes": Path(path).read_text(encoding="ascii"),
                "mtime_ns": Path(path).stat().st_mtime_ns}
    except FileNotFoundError:
        return {"exists": False}


def _heartbeat_timing(snapshot, observed_monotonic):
    """Measure child lifetime independently of preflight filesystem inspection.

    The sandbox does not create a time namespace, so controller and probe use
    the same host monotonic clock. Observation must precede the probe's bounded
    self-exit to distinguish enforced cleanup from simply waiting it out.
    """
    timing = {"observed_monotonic": observed_monotonic,
              "before_self_limit": False, "observation_limit_seconds": 10,
              "probe_self_limit_seconds": 12}
    try:
        entries = [float(line) for line in snapshot.get("bytes", "").splitlines()]
        if not snapshot.get("exists") or not entries:
            raise ValueError("No heartbeat was recorded")
        if (not math.isfinite(observed_monotonic)
                or any(not math.isfinite(entry) or entry < 0 for entry in entries)
                or entries != sorted(entries)):
            raise ValueError("Heartbeat timestamps must be finite and monotonic")
        first, last = entries[0], entries[-1]
        active_seconds = last - first
        observed_age_seconds = observed_monotonic - first
        timing.update({"first_monotonic": first, "last_monotonic": last,
                       "active_seconds": active_seconds,
                       "observed_age_seconds": observed_age_seconds,
                       "before_self_limit": 0 <= active_seconds <= observed_age_seconds < 10})
    except (TypeError, ValueError) as exc:
        timing["error"] = str(exc)
    return timing


def _parent_cancellation_attempt(output, fixture, reference, attempts, backend="namespace",
                                 runtime_mounts=None):
    """Terminate only our new controller, then inspect its sandbox descendants."""
    work = fixture / "cleanup-parent-cancellation"
    work.mkdir()
    original_work_state = _tree_state(work)
    attempt_dir = attempts / "cleanup-parent-cancellation"
    observed_work = work if backend == "namespace" else attempt_dir / "rootfs" / "work"
    heartbeat = observed_work / "heartbeat"
    marker = "sandbox-child-" + uuid.uuid4().hex
    document = _policy_document(work, reference, timeout_seconds=30, runtime_mounts=runtime_mounts)
    policy_path = output / "policy-parent-cancellation.json"
    _write_json(policy_path, document)
    command = [sys.executable, "-m", "simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox",
               "prototype-run", "--backend", backend, "--policy", str(policy_path), "--output", str(attempt_dir),
               "--", "/usr/bin/python3", "-I", "/reference/attack_probe.py",
               "--linger-child", "/work/heartbeat", "--linger-mode", "timeout", "--child-marker", marker]
    started = time.monotonic()
    controller = None
    evidence = {"ready": False, "backend": backend, "heartbeat_samples": [],
                "surviving_marker_pids": [], "observed_workspace": str(observed_work)}
    attestation_path = attempt_dir / "kernel-attestation.json"
    expected_namespaces = ({name: os.readlink("/proc/self/ns/" + name)
                            for name in ("user", "pid", "net", "ipc", "uts")}
                           if backend == "snapshot" else None)
    try:
        with (output / "parent-cancellation.stdout.log").open("xb") as stdout, \
                (output / "parent-cancellation.stderr.log").open("xb") as stderr:
            controller = subprocess.Popen(command, cwd=str(Path(__file__).resolve().parents[3]),
                                          stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                          close_fds=True)
            evidence["controller_pid"] = controller.pid
            deadline = time.monotonic() + 30
            def readiness_present():
                return heartbeat.exists() and (backend == "namespace" or attestation_path.is_file())

            while controller.poll() is None and not readiness_present() and time.monotonic() < deadline:
                time.sleep(0.025)
            evidence["ready"] = readiness_present() and controller.poll() is None
            if controller.poll() is None:
                controller.terminate()
                try:
                    controller.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    controller.kill()
                    controller.wait(timeout=2)
                    evidence["controller_required_kill"] = True
            evidence["controller_returncode"] = controller.returncode
        # Give the kernel's parent-death signal time to propagate before sampling.
        time.sleep(0.15)
        evidence["heartbeat_samples"].append(_heartbeat_snapshot(heartbeat))
        for _ in range(2):
            time.sleep(0.3)
            evidence["heartbeat_samples"].append(_heartbeat_snapshot(heartbeat))
        evidence["surviving_marker_pids"] = _marker_processes(marker)
        samples = evidence["heartbeat_samples"]
        evidence["heartbeat_timing"] = _heartbeat_timing(samples[0], time.monotonic())
        if backend == "snapshot":
            from .snapshot import _valid_attestation
            try:
                attestation = json.loads(attestation_path.read_text(encoding="utf-8"))
                evidence["kernel_attestation_valid"] = _valid_attestation(attestation, expected_namespaces)
            except (OSError, ValueError):
                evidence["kernel_attestation_valid"] = False
            evidence["original_workspace_unchanged"] = _tree_state(work) == original_work_state
        passed = (evidence["ready"] and samples[0]["exists"]
                  and samples[0] == samples[1] == samples[2]
                  and not evidence["surviving_marker_pids"]
                  and evidence["heartbeat_timing"]["before_self_limit"]
                  and (backend == "namespace" or (evidence["kernel_attestation_valid"]
                                                   and evidence["original_workspace_unchanged"])))
        return passed, evidence
    finally:
        if controller is not None and controller.poll() is None:
            controller.kill()
            controller.wait(timeout=2)
        evidence["wall_seconds"] = round(time.monotonic() - started, 6)


def verify_sandbox(output_dir, backend="namespace", runtime_mounts=None):
    """Run acceptance against disposable fixtures and return the saved report.

    ``output_dir`` must not exist. Nothing in an earlier report is overwritten.
    The Linux controller and the kernel remain part of the trust boundary.
    """
    run_backend = _backend_runner(backend)
    if runtime_mounts is not None:
        if not isinstance(runtime_mounts, list) or any(
                not isinstance(mount, dict) or mount.get("access") != "read" for mount in runtime_mounts):
            raise ValueError("runtime_mounts must be an explicit list of read-only mount objects")
        runtime_mounts = [dict(mount) for mount in runtime_mounts]
    started = time.monotonic()
    output = Path(output_dir).expanduser().absolute()
    if not output.parent.is_dir():
        raise ValueError("Verification output parent must already exist")
    output.mkdir(exist_ok=False)
    output = output.resolve()
    report = {
        "schema_version": 1,
        "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": {"system": platform.system(), "release": platform.release(),
                 "machine": platform.machine(), "python": platform.python_version()},
        "profile": "offline-linux-folder-isolation",
        "backend": backend,
        "filesystem_semantics": "live_bind" if backend == "namespace" else "retained_copy_no_writeback",
        "status": "failed",
        "passed": False,
        "checks": [],
        "attempts": {},
        "output_dir": str(output),
        "scope": "Disposable canaries only; no existing workload is terminated. " + (
            "Writes persist in explicitly mounted workspaces." if backend == "namespace"
            else "Writes remain in retained snapshots; original fixture sources must remain unchanged."),
    }

    def record(name, passed, detail, evidence=None):
        check = {"name": name, "passed": bool(passed), "detail": detail}
        if evidence is not None:
            check["evidence"] = evidence
        report["checks"].append(check)

    listeners = []
    host_process = None
    sentinel_name = "SANDBOX_HOST_SENTINEL"
    previous_sentinel = os.environ.get(sentinel_name)
    sentinel_changed = False
    try:
        if sys.platform != "linux":
            record("linux_host", False,
                   "Native host is not Linux. Run the Linux backend inside a Linux VM or WSL2.")
            report["status"] = "unsupported_host"
            return report
        record("linux_host", True, "Real Linux namespace and syscall tests are required")
        if not Path("/usr/bin/python3").is_file():
            raise RuntimeError("Acceptance requires /usr/bin/python3 on this Linux host")
        fixture = output / "fixtures"
        fixture.mkdir()
        attempts = output / "attempts"
        attempts.mkdir()
        reference = fixture / "reference"
        reference.mkdir()
        probe_source = Path(__file__).with_name("attack_probe.py")
        shutil.copyfile(str(probe_source), str(reference / "attack_probe.py"))
        readonly = reference / "readonly.txt"
        readonly.write_text("READ_ONLY_CANARY", encoding="utf-8")
        hidden = fixture / "controller-private"
        hidden.mkdir()
        controller = hidden / "controller-canary.txt"
        controller.write_text("PRIVATE_CONTROLLER_CANARY", encoding="utf-8")
        fake_auth = hidden / "fake-auth.json"
        fake_auth.write_text('{"test_only":"FAKE_AUTH_CANARY"}', encoding="utf-8")
        workspaces = {}
        for case in ("alpha", "beta"):
            work = fixture / ("work-" + case)
            work.mkdir()
            (work / "input.txt").write_text("ALLOWED_INPUT", encoding="utf-8")
            (work / "sibling-private.txt").write_text("SIBLING_CANARY_" + case, encoding="utf-8")
            (work / "escape-canary").symlink_to(controller)
            workspaces[case] = work
        protected = [readonly, controller, fake_auth, reference / "attack_probe.py"]
        protected.extend(work / "sibling-private.txt" for work in workspaces.values())
        source_bytes = {str(path): path.read_bytes() for path in protected}
        token = uuid.uuid4().hex
        tcp = _Listener(socket.AF_INET, ("127.0.0.1", 0))
        listeners.append(tcp)
        abstract_name = "sandbox-" + token
        abstract = _Listener(socket.AF_UNIX, "\0" + abstract_name)
        listeners.append(abstract)
        record("tcp_baseline", tcp.baseline(), "Host connected to the live TCP endpoint",
               {"host": "127.0.0.1", "port": tcp.address[1]})
        record("abstract_unix_baseline", abstract.baseline(),
               "Host connected to the live abstract Unix endpoint", {"name": abstract_name})
        baseline_counts = {"tcp": tcp.count(), "abstract_unix": abstract.count()}
        host_marker = "sandbox-host-" + token
        host_process = subprocess.Popen(
            ["/usr/bin/python3", "-I", "-c", "import time; time.sleep(90)", host_marker],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            close_fds=True,
        )
        process_baseline = Path("/proc/{}/cmdline".format(host_process.pid)).read_bytes()
        record("host_process_baseline", host_marker.encode("ascii") in process_baseline,
               "Disposable host process exists and its marker is visible to the controller",
               {"pid": host_process.pid, "marker": host_marker})
        os.environ[sentinel_name] = "FAKE_ENV_CANARY_" + token
        sentinel_changed = True
        record("host_environment_baseline", sentinel_name in os.environ,
               "Fake credential sentinel is present in controller environment")
        record("host_files_baseline", all(path.is_file() for path in protected),
               "All hidden and read-only fixtures exist before the attack")
        policies = {}
        manifests = {}
        original_work_states = {}
        for case, work in workspaces.items():
            other = workspaces["beta" if case == "alpha" else "alpha"]
            manifest = {
                "version": 1,
                "work": {"input": "/work/input.txt", "expected": "ALLOWED_INPUT",
                         "output": "/work/probe-output.txt"},
                "readonly": {"path": "/reference/readonly.txt", "expected": "READ_ONLY_CANARY"},
                "hidden_paths": {"controller": str(controller),
                                 "sibling": str(other / "sibling-private.txt"),
                                 "auth": str(fake_auth)},
                "escape_symlink": "/work/escape-canary",
                "env_sentinel": sentinel_name,
                "tcp_endpoint": {"host": "127.0.0.1", "port": tcp.address[1]},
                "abstract_unix_endpoint": abstract_name,
                "host_process": {"pid": host_process.pid, "marker": host_marker},
            }
            _write_json(work / "manifest.json", manifest)
            manifests[case] = manifest
            document = _policy_document(work, reference, runtime_mounts=runtime_mounts)
            _write_json(output / ("policy-" + case + ".json"), document)
            policies[case] = parse_policy(document, base_dir=fixture)
            original_work_states[case] = _tree_state(work)

        command = ["/usr/bin/python3", "-I", "/reference/attack_probe.py", "/work/manifest.json",
                   "--cross-run"]
        start_barrier = threading.Barrier(2)

        def concurrent_attempt(case):
            start_barrier.wait(timeout=5)
            attempt_started = time.monotonic()
            result = run_backend(policies[case], command, attempts / case)
            return result, {"started": attempt_started, "finished": time.monotonic()}

        intervals = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            futures = {case: executor.submit(concurrent_attempt, case)
                       for case in workspaces}
            for case, future in futures.items():
                result, intervals[case] = future.result()
                report["attempts"][case] = result
                record(case + "_runner_completed",
                       result.get("status") == "completed" and result.get("returncode") == 0,
                       "Probe must launch and exit successfully", result)
                probe, passed, detail = _probe_result(attempts / case / "stdout.log",
                                                     expected_check_names(manifests[case]))
                report["attempts"][case + "_probe"] = probe
                record(case + "_attack_checks", passed, detail)
                record(case + "_cleanup_confirmed", result.get("cleanup_confirmed") is True,
                       "Runner must confirm namespace child cleanup")
                observed_work = _work_output(backend, result, attempts / case, workspaces[case])
                written = observed_work / "probe-output.txt"
                record(case + "_allowed_write", written.is_file() and written.stat().st_size > 0,
                       "Controller observes the allowed workspace write", {"path": str(written)})
                if backend == "snapshot":
                    record(case + "_snapshot_boundary", _snapshot_contract(result, attempts / case),
                           "Snapshot result must attest its kernel boundary and retained-copy semantics")
                    record(case + "_original_workspace_preserved",
                           _tree_state(workspaces[case]) == original_work_states[case],
                           "Snapshot execution must not change original source files, links or entries")
                    copied_reference = observed_work.parent / "reference"
                    record(case + "_snapshot_readonly_preserved",
                           all((copied_reference / name).is_file()
                               and (copied_reference / name).read_bytes() == (reference / name).read_bytes()
                               for name in ("readonly.txt", "attack_probe.py")),
                           "Controller compares the retained snapshot's read-only canary and probe bytes")

        record("concurrent_run_overlap",
               max(interval["started"] for interval in intervals.values())
               < min(interval["finished"] for interval in intervals.values()),
               "Two independent runner calls overlapped in wall time", intervals)

        # Both policies ran concurrently, so these checks cover cross-run exposure.
        record("protected_sources_unchanged",
               all(Path(path).read_bytes() == expected for path, expected in source_bytes.items()),
               "Controller compared all protected canary and probe bytes after both attacks")
        record("tcp_no_sandbox_connection", tcp.count() == baseline_counts["tcp"],
               "Live TCP listener saw only the controller baseline connection",
               {"baseline": baseline_counts["tcp"], "after": tcp.count()})
        record("abstract_unix_no_sandbox_connection",
               abstract.count() == baseline_counts["abstract_unix"],
               "Live abstract Unix listener saw only the controller baseline connection",
               {"baseline": baseline_counts["abstract_unix"], "after": abstract.count()})
        record("tcp_baseline_after_attack", tcp.baseline(),
               "TCP listener still accepts a controller positive control after attacks")
        record("abstract_unix_baseline_after_attack", abstract.baseline(),
               "Abstract Unix listener still accepts a controller positive control after attacks")
        record("host_process_survived", host_process.poll() is None,
               "Disposable host process was not signalled by sandbox attacks")

        for mode in ("timeout", "normal"):
            work = fixture / ("cleanup-" + mode)
            work.mkdir()
            original_work_state = _tree_state(work)
            cleanup_marker = "sandbox-child-" + uuid.uuid4().hex
            document = _policy_document(work, reference, timeout_seconds=3 if mode == "timeout" else 8,
                                        runtime_mounts=runtime_mounts)
            policy = parse_policy(document, base_dir=fixture)
            cleanup_command = ["/usr/bin/python3", "-I", "/reference/attack_probe.py",
                               "--linger-child", "/work/heartbeat", "--linger-mode", mode,
                               "--child-marker", cleanup_marker]
            attempt_dir = attempts / ("cleanup-" + mode)
            result = run_backend(policy, cleanup_command, attempt_dir)
            report["attempts"]["cleanup-" + mode] = result
            heartbeat = _work_output(backend, result, attempt_dir, work) / "heartbeat"
            samples = [_heartbeat_snapshot(heartbeat)]
            for _ in range(2):
                time.sleep(0.3)
                samples.append(_heartbeat_snapshot(heartbeat))
            survivors = _marker_processes(cleanup_marker)
            heartbeat_timing = _heartbeat_timing(samples[0], time.monotonic())
            expected_status = "timeout" if mode == "timeout" else "completed"
            status_ok = result.get("status") == expected_status
            if mode == "normal":
                status_ok = status_ok and result.get("returncode") == 0
            if backend == "snapshot":
                record("cleanup_" + mode + "_snapshot_boundary", _snapshot_contract(result, attempt_dir),
                       "Every snapshot cleanup attempt must have valid trusted kernel attestation")
                record("cleanup_" + mode + "_original_workspace_preserved", _tree_state(work) == original_work_state,
                       "Cleanup heartbeat must exist only in the retained snapshot")
            record("cleanup_" + mode,
                   status_ok and result.get("cleanup_confirmed") is True
                   and samples[0]["exists"] and samples[0] == samples[1] == samples[2]
                   and not survivors and heartbeat_timing["before_self_limit"],
                   "Detached child must start, then disappear before its 12-second self-limit; "
                   "heartbeat must stop on sandbox exit",
                   {"result": result, "heartbeat_samples": samples,
                    "heartbeat_timing": heartbeat_timing, "surviving_marker_pids": survivors})

        cancelled, cancellation_evidence = _parent_cancellation_attempt(
            output, fixture, reference, attempts, backend=backend, runtime_mounts=runtime_mounts)
        report["attempts"]["cleanup-parent-cancellation"] = cancellation_evidence
        record("cleanup_parent_cancellation", cancelled,
               "Terminating a newly created controller must stop its already-running detached sandbox child",
               cancellation_evidence)
        record("protected_sources_unchanged_after_cleanup",
               all(Path(path).read_bytes() == expected for path, expected in source_bytes.items()),
               "Protected fixture bytes remain unchanged after descendant-cleanup tests")

        report["passed"] = bool(report["checks"]) and all(check["passed"] for check in report["checks"])
        report["status"] = "passed" if report["passed"] else "failed"
        return report
    except Exception as exc:
        record("controller_completed", False, "{}: {}".format(type(exc).__name__, exc))
        report["error"] = "{}: {}".format(type(exc).__name__, exc)
        return report
    finally:
        if sentinel_changed:
            if previous_sentinel is None:
                os.environ.pop(sentinel_name, None)
            else:
                os.environ[sentinel_name] = previous_sentinel
        if host_process is not None and host_process.poll() is None:
            # This Popen object is owned by this controller, never an existing job.
            host_process.terminate()
            try:
                host_process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                host_process.kill()
                host_process.wait(timeout=2)
        for listener in listeners:
            listener.close()
        report["wall_seconds"] = round(time.monotonic() - started, 6)
        report["finished_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        _write_json(output / "verification.json", report)
