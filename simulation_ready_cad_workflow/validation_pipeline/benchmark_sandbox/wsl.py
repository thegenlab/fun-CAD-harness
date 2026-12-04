"""Explicit Windows-to-WSL namespace acceptance with verified evidence transport."""

import io
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import uuid


_PACKAGE = "simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox"
_DIAGNOSTIC_MODULES = ("__init__.py", "__main__.py", "policy.py", "runner.py",
                       "snapshot.py", "verify.py", "attack_probe.py", "wsl.py")
_MAX_TRANSFER_BYTES = 32 * 1024 * 1024
_MAX_FILES = 64
_ROOT_EVIDENCE = frozenset(("verification.json", "driver-result.json", "driver.stdout.log",
                           "driver.stderr.log", "parent-cancellation.stdout.log",
                           "parent-cancellation.stderr.log"))
_ATTEMPTS = frozenset(("alpha", "beta", "cleanup-timeout", "cleanup-normal", "cleanup-parent-cancellation"))
_ATTEMPT_FILES = frozenset(("stdout.log", "stderr.log", "result.json", "kernel-attestation.json"))
_REQUIRED_ARTIFACTS = frozenset(
    ["verification.json", "driver-result.json", "driver.stdout.log", "driver.stderr.log",
     "parent-cancellation.stdout.log", "parent-cancellation.stderr.log"]
    + ["attempts/" + attempt + "/" + name
       for attempt in ("alpha", "beta", "cleanup-timeout", "cleanup-normal")
       for name in ("stdout.log", "stderr.log", "result.json")])
_REQUIRED_CHECKS = frozenset((
    "linux_host", "tcp_baseline", "abstract_unix_baseline", "host_process_baseline",
    "host_environment_baseline", "host_files_baseline", "alpha_runner_completed",
    "alpha_attack_checks", "alpha_cleanup_confirmed", "alpha_allowed_write",
    "beta_runner_completed", "beta_attack_checks", "beta_cleanup_confirmed", "beta_allowed_write",
    "concurrent_run_overlap", "protected_sources_unchanged", "tcp_no_sandbox_connection",
    "abstract_unix_no_sandbox_connection", "tcp_baseline_after_attack",
    "abstract_unix_baseline_after_attack", "host_process_survived", "cleanup_timeout",
    "cleanup_normal", "cleanup_parent_cancellation", "protected_sources_unchanged_after_cleanup",
))

_STAGE_SCRIPT = r'''
import pathlib,sys,tarfile
root=pathlib.Path(sys.argv[1]); code=root/'code'
root.mkdir(parents=True,exist_ok=False); code.mkdir()
prefix='simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox/'
seen=set()
with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as archive:
 for member in archive:
  name=member.name
  if not member.isfile() or not name.startswith(prefix) or '/' in name[len(prefix):] or not name.endswith('.py') or name in seen:
   raise ValueError('Unexpected controller source member')
  seen.add(name); target=code/name; target.parent.mkdir(parents=True,exist_ok=True)
  source=archive.extractfile(member).read(); compile(source,name,'exec')
  with target.open('xb') as stream: stream.write(source)
if prefix+'__main__.py' not in seen or prefix+'verify.py' not in seen: raise ValueError('Incomplete controller package')
print('STAGED')
'''

_DRIVER_SCRIPT = r'''
import json,os,pathlib,signal,subprocess,sys
root=pathlib.Path(sys.argv[1]); evidence=root/'evidence'
with (root/'driver.stdout.log').open('xb') as stdout,(root/'driver.stderr.log').open('xb') as stderr:
 process=subprocess.Popen([sys.executable,'-m','simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox','prototype-verify',
  '--backend','namespace','--output',str(evidence)],cwd=str(root/'code'),stdin=subprocess.DEVNULL,
  stdout=stdout,stderr=stderr,start_new_session=True,env={'PATH':'/usr/bin:/bin','HOME':'/tmp','LANG':'C.UTF-8'})
 timed_out=False
 try: process.wait(timeout=240)
 except subprocess.TimeoutExpired:
  timed_out=True
  try: os.killpg(process.pid,signal.SIGKILL)
  except ProcessLookupError: pass
  process.wait(timeout=5)
 result={'returncode':process.returncode,'timed_out':timed_out,'backend':'namespace'}
 (root/'driver-result.json').write_text(json.dumps(result),encoding='utf-8')
 print(json.dumps(result))
sys.exit(0 if result['returncode']==0 and not timed_out else 1)
'''

_EXPORT_SCRIPT = r'''
import io,pathlib,stat,sys,tarfile
root=pathlib.Path(sys.argv[1]); evidence=root/'evidence'; files={}
def take(path,name):
 if not path.exists(): return
 if not stat.S_ISREG(path.lstat().st_mode): raise ValueError('Evidence is not a regular file: '+name)
 files[name]=path.read_bytes()
for name in ('verification.json','parent-cancellation.stdout.log','parent-cancellation.stderr.log'):
 take(evidence/name,name)
for name in ('driver-result.json','driver.stdout.log','driver.stderr.log'): take(root/name,name)
for attempt in ('alpha','beta','cleanup-timeout','cleanup-normal','cleanup-parent-cancellation'):
 for name in ('stdout.log','stderr.log','result.json','kernel-attestation.json'):
  take(evidence/'attempts'/attempt/name,'attempts/'+attempt+'/'+name)
if sum(map(len,files.values()))>32*1024*1024: raise ValueError('Evidence exceeds transfer limit')
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as archive:
 for name,data in sorted(files.items()):
  member=tarfile.TarInfo(name); member.size=len(data); member.mode=0o600
  archive.addfile(member,io.BytesIO(data))
'''


def _runtime_root():
    return Path(__file__).resolve().parents[3] / ".runtime_runs"


def _stage_archive():
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as archive:
        # This transport only runs the historical offline verifier. Do not stage
        # the unrelated online adapters or personal-authentication integration.
        for name in _DIAGNOSTIC_MODULES:
            source = Path(__file__).parent / name
            if not stat.S_ISREG(source.lstat().st_mode):
                raise ValueError("Controller source must be a regular Python file")
            data = source.read_bytes()
            compile(data, str(source), "exec")
            member = tarfile.TarInfo(_PACKAGE + "/" + source.name)
            member.size, member.mode = len(data), 0o600
            archive.addfile(member, io.BytesIO(data))
    return payload.getvalue()


def _allowed_evidence(name):
    if name in _ROOT_EVIDENCE:
        return True
    parts = PurePosixPath(name).parts
    return (len(parts) == 3 and parts[0] == "attempts" and parts[1] in _ATTEMPTS
            and parts[2] in _ATTEMPT_FILES)


def _extract_evidence(payload, destination):
    """Validate every name, type and bounded size before creating any files."""
    if len(payload) > _MAX_TRANSFER_BYTES + 1024 * 1024:
        raise ValueError("Evidence archive exceeds transfer limit")
    files = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as archive:
        for member in archive:
            name = member.name
            path = PurePosixPath(name)
            if (member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE)
                    or path.is_absolute() or str(path) != name
                    or any(part in ("", ".", "..") for part in path.parts)
                    or any(character in name for character in ("\\", ":", "\0"))
                    or not _allowed_evidence(name) or name in files):
                raise ValueError("Unsafe or unexpected evidence archive member: " + name)
            if member.size < 0 or member.size > _MAX_TRANSFER_BYTES:
                raise ValueError("Evidence member exceeds transfer limit")
            total += member.size
            if total > _MAX_TRANSFER_BYTES or len(files) >= _MAX_FILES:
                raise ValueError("Evidence archive exceeds size or member limit")
            files[name] = archive.extractfile(member).read()
    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    for name, data in files.items():
        target = destination.joinpath(*PurePosixPath(name).parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
    return files


def _report_passes(report, guest_evidence):
    if not isinstance(report, dict):
        return False
    checks = report.get("checks")
    if not isinstance(checks, list) or any(not isinstance(check, dict) for check in checks):
        return False
    names = [check.get("name") for check in checks]
    return (type(report.get("schema_version")) is int and report["schema_version"] == 1
            and report.get("backend") == "namespace" and report.get("status") == "passed"
            and report.get("passed") is True and report.get("output_dir") == guest_evidence
            and all(isinstance(name, str) for name in names) and len(names) == len(set(names))
            and _REQUIRED_CHECKS.issubset(names) and all(check.get("passed") is True for check in checks))


def verify_wsl(output_dir, distribution="CADHarness-Isolation"):
    """Verify only the named existing distro; stage code without mounting host files."""
    if not isinstance(distribution, str) or not distribution or distribution.startswith("-") or "\0" in distribution:
        raise ValueError("distribution must name one existing WSL distribution")
    output = Path(output_dir).expanduser().resolve()
    runtime = _runtime_root().resolve()
    try:
        relative = output.relative_to(runtime)
    except ValueError as exc:
        raise ValueError("WSL verification output must be under this repository's .runtime_runs") from exc
    if not relative.parts:
        raise ValueError("Choose a new output folder inside .runtime_runs")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    guest_root = "/cadharness-benchmark-sandbox/" + uuid.uuid4().hex
    guest_evidence = guest_root + "/evidence"
    result = {"schema_version": 1, "adapter": "wsl_namespace_verifier", "backend": "namespace",
              "distribution": distribution, "status": "failed", "passed": False,
              "report_transport_verified": False, "host_output_dir": str(output),
              "guest_root": guest_root, "guest_evidence_dir": guest_evidence,
              "guest_artifacts_retained": True}

    def invoke(phase, script, timeout, input_data=None):
        command = [executable, "--distribution", distribution, "--cd", "/", "--exec",
                   "/usr/bin/python3", "-c", script, guest_root]
        try:
            process = subprocess.run(command, input=input_data, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            (output / (phase + ".stdout.log")).write_bytes(exc.stdout or b"")
            (output / (phase + ".stderr.log")).write_bytes(exc.stderr or b"")
            raise RuntimeError("WSL {} exceeded {} seconds; partial logs and guest artifacts are retained".format(
                phase, timeout)) from exc
        if phase != "transfer":
            (output / (phase + ".stdout.log")).write_bytes(process.stdout)
        (output / (phase + ".stderr.log")).write_bytes(process.stderr)
        return process

    try:
        if sys.platform != "win32":
            result["status"] = "unsupported_host"
            raise RuntimeError("WSL adapter requires a Windows host")
        executable = shutil.which("wsl.exe")
        if not executable:
            raise RuntimeError("wsl.exe is unavailable; no installation or backend fallback was attempted")
        staged = invoke("stage", _STAGE_SCRIPT, 60, _stage_archive())
        if staged.returncode != 0 or staged.stdout.strip() != b"STAGED":
            raise RuntimeError("Named WSL distribution could not stage the trusted controller")
        execution = invoke("execution", _DRIVER_SCRIPT, 300)
        result["guest_driver_returncode"] = execution.returncode
        transferred = invoke("transfer", _EXPORT_SCRIPT, 60)
        if transferred.returncode != 0:
            raise RuntimeError("Guest evidence export failed; guest artifacts were retained")
        files = _extract_evidence(transferred.stdout, output / "evidence")
        report = json.loads(files.get("verification.json", b"null"))
        result["report_transport_verified"] = (
            isinstance(report, dict) and "verification.json" in files
            and (output / "evidence" / "verification.json").read_bytes() == files["verification.json"])
        result["required_artifacts_received"] = _REQUIRED_ARTIFACTS.issubset(files)
        driver = json.loads(files.get("driver-result.json", b"null"))
        result["underlying_status"] = report.get("status") if isinstance(report, dict) else None
        checks = report.get("checks", []) if isinstance(report, dict) else []
        if not isinstance(checks, list):
            checks = []
        result["checks_total"] = len(checks)
        result["checks_passed"] = sum(isinstance(check, dict) and check.get("passed") is True for check in checks)
        result["passed"] = (result["report_transport_verified"] and result["required_artifacts_received"]
                            and execution.returncode == 0
                            and _report_passes(report, guest_evidence)
                            and isinstance(driver, dict) and driver.get("returncode") == 0
                            and driver.get("timed_out") is False and driver.get("backend") == "namespace")
        result["status"] = "passed" if result["passed"] else "failed"
        if not result["passed"]:
            result["error"] = "Guest acceptance did not complete all required checks successfully"
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, tarfile.TarError) as exc:
        result["error"] = "{}: {}".format(type(exc).__name__, exc)
    finally:
        result["wall_seconds"] = round(time.monotonic() - started, 6)
        with (output / "wsl-verification.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
    return result
