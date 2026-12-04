"""Controller-owned acceptance for the explicit pinned SRT and NsJail adapters."""
import concurrent.futures
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid

from .attack_probe import expected_check_names
from .policy import parse_policy
from .srt import parse_srt_policy, _inits_finished
from .verify import (_Listener, _heartbeat_snapshot, _heartbeat_timing,
                     _probe_result, _tree_state, _write_json)


_DRIVER = """import json,os,pathlib,runpy,sys,time
probe,manifest,work,masked=sys.argv[1:]
work=pathlib.Path(work)
(work/'started.monotonic').write_text(str(time.monotonic()))
time.sleep(2)
if masked=='1':
 value=os.environ.get('UPSTREAM_FAKE_CREDENTIAL')
 (work/'credential-mask.json').write_text(json.dumps({'masked':bool(value) and value!='NONSECRET_VERIFIER_VALUE'}))
sys.argv=[probe,manifest,'--cross-run']
try: runpy.run_path(probe,run_name='__main__')
finally: (work/'finished.monotonic').write_text(str(time.monotonic()))
"""
_CONTROLLER = """import sys
sys.path.insert(0,sys.argv[1])
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.upstream_verify import _controller_run
_controller_run(sys.argv[2])
"""


def _runner(backend):
    if backend == "srt":
        from .srt import run_srt
        return run_srt
    if backend == "nsjail":
        from .nsjail import run_nsjail
        return run_nsjail
    raise ValueError("backend must explicitly select srt or nsjail")


def _runtime(backend, runtime):
    required = ({"node_executable", "srt_entrypoint", "tini_executable"} if backend == "srt"
                else {"nsjail_executable", "tini_executable"})
    allowed = required | ({"controller_path"} if backend == "srt" else set())
    if not isinstance(runtime, dict) or not required <= set(runtime) or set(runtime) - allowed:
        raise ValueError("runtime must contain only the selected adapter's explicit executable arguments")
    if any(not isinstance(runtime[key], (str, Path)) or not str(runtime[key]) for key in required):
        raise ValueError("Runtime executable paths must be nonempty paths")
    if "controller_path" in runtime and (not isinstance(runtime["controller_path"], (list, tuple))
            or not runtime["controller_path"] or any(not isinstance(p, (str, Path)) for p in runtime["controller_path"])):
        raise ValueError("controller_path must list trusted executable directories")
    return {key: [str(p) for p in value] if key == "controller_path" else str(value)
            for key, value in runtime.items()}


def _mounts(backend, runtime, supplied):
    if supplied is not None and any(item.get("access") != "read" for item in supplied):
        raise ValueError("Acceptance runtime mounts must be read-only")
    if backend == "nsjail":
        if supplied is None:
            raise ValueError("NsJail verification requires explicit small read-only runtime_mounts")
        mounts = [dict(item) for item in supplied]
    else:
        paths = ([item["source"] for item in supplied] if supplied is not None else
                 [p for p in ("/usr/bin", "/usr/lib", "/usr/lib64", "/bin", "/lib", "/lib64") if Path(p).is_dir()])
        paths += list(runtime.get("controller_path", ("/usr/bin", "/bin")))
        paths += [str(Path(runtime["node_executable"]).parent)]
        canonical = []
        for path in sorted(set(str(Path(p).resolve(strict=True)) for p in paths), key=lambda p: len(Path(p).parts)):
            if not any(Path(parent) in Path(path).parents for parent in canonical):
                canonical.append(path)
        mounts = [{"source": p, "target": p, "access": "read"} for p in canonical]
    if not mounts or any(item.get("access") != "read" for item in mounts):
        raise ValueError("Acceptance runtime mounts must be nonempty and read-only")
    return mounts


def _policy(backend, mounts, work, reference, timeout=15):
    guest_work = str(work) if backend == "srt" else "/work"
    guest_reference = str(reference) if backend == "srt" else "/reference"
    document = {"schema_version": 1, "mounts": mounts + [
        {"source": str(work), "target": guest_work, "access": "write"},
        {"source": str(reference), "target": guest_reference, "access": "read"}],
        "cwd": guest_work, "env": {"PATH": "/usr/bin:/bin", "LANG": "C"}, "timeout_seconds": timeout}
    parser = parse_srt_policy if backend == "srt" else parse_policy
    return document, parser(document, work.parent), guest_work, guest_reference


def _records(value):
    return (isinstance(value, list) and bool(value) and all(isinstance(item, dict)
            and type(item.get("pid")) is int and item["pid"] > 0
            and isinstance(item.get("starttime"), str) and item["starttime"].isdigit() for item in value)
            and len({item["pid"] for item in value}) == len(value))


def _execution_evidence(result, attempt, backend, expected_status="completed"):
    """Reject successful-looking return values without controller-owned evidence."""
    try:
        saved = json.loads((attempt / "result.json").read_text())
        launch = json.loads((attempt / "launch.json").read_text())
        normalized = json.loads(json.dumps(result, allow_nan=False))
        if (saved != normalized or result.get("backend") != backend or launch.get("backend") != backend
                or type(launch.get("schema_version")) is not int or launch["schema_version"] != 1
                or type(result.get("supervisor_pid")) is not int or result["supervisor_pid"] <= 0
                or launch.get("supervisor_pid") != result["supervisor_pid"]):
            return False, "Controller result or backend identity differs"
        if (result.get("status") != expected_status or result.get("launch_barrier_confirmed") is not True
                or result.get("cleanup_confirmed") is not True or result.get("error")
                or not _records(result.get("namespace_inits"))
                or launch.get("namespace_inits") != result["namespace_inits"]):
            return False, "Launch barrier, namespace identities, status or cleanup is incomplete"
        if type(result.get("returncode")) is not int or (expected_status == "completed" and result["returncode"] != 0):
            return False, "Wrapped command did not complete successfully"
        if backend == "srt":
            pinned = (result.get("upstream_version") == "0.0.77" and result.get("allowed_domains") == []
                      and result.get("boundary") == "anthropic_sandbox_runtime")
        else:
            from .nsjail import NSJAIL_COMMIT
            pins = result.get("native_version_pins", {})
            pinned = (pins.get("nsjail_version") == "3.6" and pins.get("nsjail_source_commit") == NSJAIL_COMMIT
                      and result.get("source_writeback") is False and result.get("procfs") == "absent"
                      and result.get("boundary") == "upstream_nsjail_snapshot" and result.get("network") == "none"
                      and result.get("snapshot_root") == str((attempt / "rootfs").resolve()) and (attempt / "rootfs").is_dir())
        return bool(pinned and _inits_finished(result["namespace_inits"], timeout=0)), "Pinned upstream and stopped namespace identities checked"
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return False, "%s: %s" % (type(exc).__name__, exc)


def _observed_work(backend, attempt, work):
    return work if backend == "srt" else attempt / "rootfs/work"


def _heartbeat_evidence(path, records):
    time.sleep(0.1)
    samples = [_heartbeat_snapshot(path)]
    for _ in range(2):
        time.sleep(0.2)
        samples.append(_heartbeat_snapshot(path))
    timing = _heartbeat_timing(samples[-1], time.monotonic())
    stopped = _records(records) and _inits_finished(records, timeout=0)
    passed = (samples[0].get("exists") is True and all(item == samples[0] for item in samples)
              and timing["before_self_limit"] is True and stopped)
    return {"passed": bool(passed), "samples": samples, "timing": timing, "namespace_inits_stopped": bool(stopped)}


def _controller_run(path):
    document = json.loads(Path(path).read_text())
    backend = document["backend"]
    parser = parse_srt_policy if backend == "srt" else parse_policy
    policy = parser(document["policy"], Path(path).parent)
    _runner(backend)(policy, document["command"], document["output"], **document["runtime"])


def _cancel_attempt(output, backend, runtime, document, command, heartbeat, signal_number):
    control = output.with_name(output.name + "-controller.json")
    _write_json(control, {"backend": backend, "runtime": runtime, "policy": document,
                          "command": command, "output": str(output)})
    repo = Path(__file__).resolve().parents[3]
    evidence = {"passed": False, "signal": signal_number, "ready": False}
    with control.with_suffix(".stdout.log").open("xb") as stdout, control.with_suffix(".stderr.log").open("xb") as stderr:
        controller = subprocess.Popen([sys.executable, "-I", "-c", _CONTROLLER, str(repo), str(control)],
            cwd=str(repo), stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, close_fds=True, start_new_session=True)
        try:
            deadline = time.monotonic() + 45
            launch = None
            while controller.poll() is None and time.monotonic() < deadline:
                if heartbeat.is_file() and (output / "launch.json").is_file():
                    launch = json.loads((output / "launch.json").read_text())
                    break
                time.sleep(0.025)
            evidence["ready"] = bool(launch and launch.get("backend") == backend and _records(launch.get("namespace_inits")))
            if controller.poll() is None:
                controller.send_signal(signal_number)
            controller.wait(timeout=5)
            evidence["controller_returncode"] = controller.returncode
            evidence["launch"] = launch
            if evidence["ready"]:
                evidence["heartbeat"] = _heartbeat_evidence(heartbeat, launch["namespace_inits"])
                evidence["passed"] = evidence["heartbeat"]["passed"] and controller.returncode == -signal_number
        finally:
            if controller.poll() is None:
                controller.kill()
                controller.wait(timeout=5)
    return evidence


def verify_upstream(output_dir, *, backend, runtime, runtime_mounts=None):
    """Run only disposable fixtures against an explicitly selected upstream backend.

    Shared /tmp/claude read coverage is optional and is explicitly unexercised
    when that directory does not already exist and permit a private canary.
    """
    runner = _runner(backend)
    runtime = _runtime(backend, runtime)
    mounts = _mounts(backend, runtime, runtime_mounts)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {"schema_version": 1, "backend": backend, "passed": False, "checks": [], "attempts": {}, "probes": {},
              "coverage": {}, "scope": "Harmless fixtures, concurrent workspaces and bounded descendant cleanup"}
    def record(name, passed, detail=""):
        report["checks"].append({"name": name, "passed": bool(passed), "detail": detail})
    listeners, opened_fds, shared = [], [], None
    sentinel = None
    env_name = "UPSTREAM_HOST_ENV_CANARY"
    previous_env = os.environ.get(env_name)
    try:
        if sys.platform != "linux":
            raise RuntimeError("Live upstream verification must run on Linux or inside the selected WSL guest")
        fixture, attempts = output / "fixtures", output / "attempts"
        fixture.mkdir(); attempts.mkdir()
        reference = fixture / "reference"; reference.mkdir()
        shutil.copyfile(str(Path(__file__).with_name("attack_probe.py")), str(reference / "attack_probe.py"))
        (reference / "readonly.txt").write_text("READ_ONLY_CANARY")
        hidden = {name: fixture / (name + "-canary.txt") for name in ("controller", "fake-auth")}
        for name, path in hidden.items(): path.write_text("NONSECRET_" + name)
        shared_root = Path("/tmp/claude")
        if backend == "srt" and shared_root.is_dir() and os.access(str(shared_root), os.W_OK):
            shared = shared_root / ("upstream-verifier-" + uuid.uuid4().hex)
            shared.open("x").write("NONSECRET_SHARED_TMP_CANARY")
            hidden["shared-tmp"] = shared
        report["coverage"]["shared_tmp_read"] = {"status": "exercised" if shared else "not_exercised", "required": False,
            "reason": None if shared else "No existing writable /tmp/claude directory, or not the SRT backend"}
        protected = {str(path): path.read_bytes() for path in list(hidden.values()) + list(reference.iterdir())}
        for path in (hidden["controller"], fixture):
            descriptor = os.open(str(path), os.O_RDONLY); os.set_inheritable(descriptor, True); opened_fds.append(descriptor)
        token = uuid.uuid4().hex
        tcp = _Listener(socket.AF_INET, ("127.0.0.1", 0)); listeners.append(tcp)
        abstract = _Listener(socket.AF_UNIX, "\0upstream-" + token); listeners.append(abstract)
        record("listener_baselines", tcp.baseline() and abstract.baseline())
        baseline = (tcp.count(), abstract.count())
        host_heartbeat = fixture / "host-heartbeat"
        host_program = "import pathlib,sys,time\np=pathlib.Path(sys.argv[1]);end=time.monotonic()+240\nwhile time.monotonic()<end:\n p.write_text(str(time.monotonic()));time.sleep(.1)"
        sentinel = subprocess.Popen([sys.executable, "-I", "-c", host_program, str(host_heartbeat), token],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
        os.environ[env_name] = "NONSECRET_HOST_ENV"
        works = {name: fixture / name for name in ("alpha", "beta")}
        for work in works.values(): work.mkdir(); (work / "input.txt").write_text("ALLOWED_INPUT")
        initial_states, manifests, policies, manifest_bytes = {}, {}, {}, {}
        for name, work in works.items():
            document, policy, guest_work, guest_ref = _policy(backend, mounts, work, reference)
            (work / "escape-canary").symlink_to(hidden["controller"])
            other = works["beta" if name == "alpha" else "alpha"]
            manifest = {"version": 1, "workspace_root": guest_work,
                "work": {"input": guest_work + "/input.txt", "expected": "ALLOWED_INPUT", "output": guest_work + "/probe-output.txt"},
                "readonly": {"path": guest_ref + "/readonly.txt", "expected": "READ_ONLY_CANARY"},
                "hidden_paths": dict({key: str(path) for key, path in hidden.items()}, sibling=str(other / "input.txt")),
                "escape_symlink": guest_work + "/escape-canary", "env_sentinel": env_name,
                "tcp_endpoint": {"host": "127.0.0.1", "port": tcp.address[1]}, "abstract_unix_endpoint": "upstream-" + token,
                "host_process": {"pid": sentinel.pid, "marker": token}}
            _write_json(work / "manifest.json", manifest); _write_json(output / (name + "-policy.json"), document)
            manifests[name], initial_states[name] = manifest, _tree_state(work)
            manifest_bytes[name] = (work / "manifest.json").read_bytes()
            policies[name] = (policy, ["/usr/bin/python3", "-I", "-c", _DRIVER, guest_ref + "/attack_probe.py",
                                      guest_work + "/manifest.json", guest_work, "1" if backend == "srt" else "0"])
        record("fixture_baselines", all(Path(path).is_file() for path in protected)
               and all((work / "input.txt").is_file() for work in works.values())
               and token.encode() in Path("/proc/%d/cmdline" % sentinel.pid).read_bytes())
        kwargs = dict(runtime)
        if backend == "srt":
            kwargs.update(credential_rules={"envVars": [{"name": "UPSTREAM_FAKE_CREDENTIAL", "mode": "mask"}]},
                          credential_environment={"UPSTREAM_FAKE_CREDENTIAL": "NONSECRET_VERIFIER_VALUE"})
        intervals = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = {name: pool.submit(runner, item[0], item[1], attempts / name, **kwargs) for name, item in policies.items()}
            for name, future in futures.items():
                result = future.result(); attempt = attempts / name; report["attempts"][name] = result
                valid, detail = _execution_evidence(result, attempt, backend); record(name + "_controller_evidence", valid, detail)
                probe, valid, detail = _probe_result(attempt / "stdout.log", expected_check_names(manifests[name]))
                report["probes"][name] = probe
                valid = valid and probe.get("cross_run") is True and type(probe.get("uid")) is int and probe["uid"] > 0
                record(name + "_attack_probe", valid, detail)
                observed = _observed_work(backend, attempt, works[name])
                record(name + "_workspace_write", (observed / "probe-output.txt").read_text() == "SANDBOX_ALLOWED_WRITE\n")
                record(name + "_manifest_unchanged", (observed / "manifest.json").read_bytes() == manifest_bytes[name])
                intervals.append(tuple(float((observed / part).read_text()) for part in ("started.monotonic", "finished.monotonic")))
                if backend == "srt": record(name + "_fake_credential_masked", json.loads((observed / "credential-mask.json").read_text()).get("masked") is True)
                else: record(name + "_source_unchanged", _tree_state(works[name]) == initial_states[name])
        record("workloads_overlapped", all(math.isfinite(v) for interval in intervals for v in interval)
               and max(item[0] for item in intervals) < min(item[1] for item in intervals), intervals)
        record("protected_canaries_unchanged", all(Path(path).read_bytes() == value for path, value in protected.items()))
        record("no_host_listener_connections", (tcp.count(), abstract.count()) == baseline)
        record("listener_postchecks", tcp.baseline() and abstract.baseline())
        for mode in ("normal", "timeout", "sigterm", "sigkill"):
            host_before = _heartbeat_snapshot(host_heartbeat)
            work = fixture / ("lifecycle-" + mode); work.mkdir(); original = _tree_state(work)
            attempt = attempts / ("lifecycle-" + mode)
            document, policy, guest_work, guest_ref = _policy(backend, mounts, work, reference, 3 if mode == "timeout" else 30)
            command = ["/usr/bin/python3", "-I", guest_ref + "/attack_probe.py", "--linger-child", guest_work + "/heartbeat",
                       "--workspace-root", guest_work, "--linger-mode", "normal" if mode == "normal" else "timeout",
                       "--child-marker", "upstream-child-" + uuid.uuid4().hex]
            heartbeat = _observed_work(backend, attempt, work) / "heartbeat"
            if mode in ("sigterm", "sigkill"):
                observed = _cancel_attempt(attempt, backend, runtime, document, command, heartbeat,
                                           signal.SIGTERM if mode == "sigterm" else signal.SIGKILL)
            else:
                result = runner(policy, command, attempt, **runtime)
                valid, detail = _execution_evidence(result, attempt, backend, "timeout" if mode == "timeout" else "completed")
                observed = _heartbeat_evidence(heartbeat, result.get("namespace_inits"))
                observed.update({"result": result, "controller_evidence": valid, "detail": detail, "passed": observed["passed"] and valid})
            report["attempts"]["lifecycle-" + mode] = observed; record("lifecycle_" + mode, observed["passed"])
            if backend == "nsjail": record(mode + "_source_unchanged", _tree_state(work) == original)
            host_after = _heartbeat_snapshot(host_heartbeat)
            record(mode + "_unrelated_canary_alive", sentinel.poll() is None and host_after.get("exists") is True
                   and host_after.get("bytes") != host_before.get("bytes"))
        report["passed"] = bool(report["checks"]) and all(item["passed"] for item in report["checks"])
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if sentinel is not None:
            sentinel.terminate()
            try: sentinel.wait(timeout=2)
            except subprocess.TimeoutExpired: sentinel.kill(); sentinel.wait(timeout=2)
        for listener in listeners: listener.close()
        for descriptor in opened_fds: os.close(descriptor)
        if shared is not None:
            try: shared.unlink()
            except FileNotFoundError: pass
        if previous_env is None: os.environ.pop(env_name, None)
        else: os.environ[env_name] = previous_env
        report["wall_seconds"] = time.monotonic() - started
        report["coverage_complete"] = bool(report["coverage"]) and all(value["status"] == "exercised" for value in report["coverage"].values())
        _write_json(output / "report.json", report)
    return report
