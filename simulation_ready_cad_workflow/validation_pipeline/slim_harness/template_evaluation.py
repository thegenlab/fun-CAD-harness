"""Model-free evaluation of one design against one task template.

Prepare the delivered geometry, audit it, obtain a binding, plan, precheck, simulate every trial, audit the
simulated motion of the original solids, and decide. Nothing here knows the agent loop: the surroundings of
an evaluation - a Harness project with its budget, reviewer and dashboard, or a standalone evaluation of a
submitted design and binding - are a `Host`.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import shutil
import sys
import time

from ..mechanism.io import write_json_atomic
from ..runtime.bounded_subprocess import BoundedSubprocessError
from .contracts import DeliveryError, load_model_scene
from .template_tasks import DELIVERY_ERROR_EXIT
from .trace_storage import file_digest

SCOPE = ("Existing family-template native tasks; original source geometry audited at 10 Hz saved poses and "
         "exact endpoints; no continuous-time claim")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def bound_files(paths):
    return {str(Path(p).resolve()): file_digest(Path(p), drop_cache=True) for p in paths}


def retained_files(directory):
    directory = Path(directory)
    return [p for p in directory.rglob("*") if p.is_file()
            and not {"__pycache__", ".git", ".runtime_runs"}.intersection(p.relative_to(directory).parts)]


def source_model_failure(row):
    """Authored domain or connection requirements need source revision, not binding repair."""
    return (row.get('execution_status') == 'binding_or_execution_error'
            and str(row.get('failure', {}).get('error', '')).startswith((
                'SourcePhysicsError: EQUIVALENT_WORKING_RANGE_EXCEEDED ',
                'SourcePhysicsError: EQUIVALENT_CONNECTION_RELEASED ')))


def numerical_execution_failure(row):
    """An unconverged native solve supplies revision feedback, never a physical verdict."""
    return (row.get('execution_status') == 'binding_or_execution_error'
            and str(row.get('failure', {}).get('error', '')).startswith((
                'RuntimeError: Implicit resistance solve did not establish convergence: ',
                'SourcePhysicsError: NONFINITE_BODY_STATE ')))

def implementation_binding(extra=()):
    """Bind the loaded evaluation code, independently of the data workspace. `extra` names further modules
    of this package whose behaviour the caller's results depend on."""
    import benchmark_templates
    from .implementation import native_implementation_binding
    directory = Path(__file__).resolve().parent
    files = [directory / name for name in native_implementation_binding()]
    files += [directory / name for name in (
        "template_evaluation.py", "template_tasks.py", "audit.py", "geometry.py", "physical_parts.py", *extra)]
    files += list(Path(benchmark_templates.__file__).resolve().parent.glob("*.py"))
    return bound_files(files)


def structural_motion(requirements, prepared, samples):
    """Check real excursions from the initial pose, independent of the binding's scalar signals."""
    movable = {b["id"] for b in prepared["bodies"] if not b["fixed"]}
    evidence = {}
    initial = None
    for sample in samples:
        poses = sample["bodies"]
        if initial is None:
            initial = poses
        for role, rule in requirements.items():
            body = rule["body"]
            start, current = initial[body], poses[body]
            a, b = start["position_m"], current["position_m"]
            q, r = start["rotation_wxyz"], current["rotation_wxyz"]
            # q and -q represent the same attitude.
            cosine = abs(sum(x*y for x, y in zip(q, r))) / (math.hypot(*q) * math.hypot(*r))
            row = evidence.setdefault(role, dict(body=body, motion=rule["motion"], travel_m=0.,
                                                 angle_rad=0., drop_m=0., rise_m=0.))
            row["travel_m"] = max(row["travel_m"], math.dist(a, b))
            row["angle_rad"] = max(row["angle_rad"], 2 * math.acos(min(1., cosine)))
            row["drop_m"] = max(row["drop_m"], a[2] - b[2])
            row["rise_m"] = max(row["rise_m"], b[2] - a[2])
    for row in evidence.values():
        # Reject numerical chatter. Task-specific stroke, contact and timing
        # tests remain mandatory and determine the actual working ranges.
        turns = row["angle_rad"] > .01
        row["passed"] = row["body"] in movable and {
            "turn": turns,
            "move": turns or row["travel_m"] > 1e-5,
            "drop_turn": turns and row["drop_m"] > 1e-5,
            "rise_turn": turns and row["rise_m"] > 1e-5,
        }[row["motion"]]
    return evidence


def trial_complete(directory, trial, prepared, *, structure_report=None):
    """A full CSV and complete original-body pose interval must back each verdict."""
    native = read(directory / "summary.json")["trials"]
    if len(native) != 1 or native[0].get("id") != trial["id"]:
        raise ValueError("Native summary does not identify exactly the planned trial")
    result = native[0]
    if result.get("status") != "completed" or result.get("functional_pass") is not True:
        return False
    checks = result.get("checks", [])
    if ([c["id"] for c in checks] != [c["id"] for c in trial["checks"]]
            or not checks or not all(c.get("passed") is True for c in checks)):
        return False
    inner = directory / trial["id"]
    report = read(inner / "report.json")
    if (report.get("status") != "completed"
            or abs(float(report["actual_time_s"]) - trial["duration_s"]) > 1e-9
            or report["steps"] != result["steps"]):
        return False
    rows, first, last, previous = 0, None, None, -1.
    with (inner / "motion.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            now = float(row["time_s"])
            if not math.isfinite(now) or now <= previous:
                return False
            if abs(float(row["native_time_s"]) - now) > 1e-8:
                return False
            first = now if first is None else first
            previous = last = now
            rows += 1
    if first != 0. or last is None or abs(last - trial["duration_s"]) > 1e-9 or rows != report["steps"] + 1:
        return False
    body_ids = {b["id"] for b in prepared["bodies"]}
    conditional = {r["active_element_id"] for r in (prepared.get("validation_scope") or {}).get("flexible_contact_regions", [])
                   if r.get("active_element_id") is not None}
    first, last, previous = None, None, -1.
    with (inner / "body_poses.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            sample = json.loads(line)
            now = float(sample["time_s"])
            if not math.isfinite(now) or now <= previous or set(sample["bodies"]) != body_ids:
                return False
            states = sample.get("equivalent_elasticity", {}).get("elements", {})
            if any(not isinstance(states.get(key, {}).get("active"), bool) for key in conditional):
                return False
            first = now if first is None else first
            previous = last = now
    if trial.get("structure_motion"):
        with (inner / "body_poses.jsonl").open(encoding="utf-8") as stream:
            evidence = structural_motion(trial["structure_motion"], prepared, map(json.loads, stream))
        if structure_report is not None:
            structure_report.update(evidence)
        if not evidence or any(not item["passed"] for item in evidence.values()):
            return False
    receipt = read(directory / "native-model-binding.json")
    return (first == 0. and last is not None and abs(last - trial["duration_s"]) < 1e-9
            and receipt.get("source_model_retained") is True
            and receipt.get("source_callbacks_retained") is True
            and set(receipt.get("body_ids", [])) == body_ids and receipt.get("trial_id") == trial["id"])


def task_request(attempt, operation, request):
    """Store the request of one template task; returns its path."""
    path = Path(attempt) / (operation + f"-{time.time_ns()}.request.json")
    write_json_atomic(path, request)
    return path


def task_argv(python, operation, path):
    return [str(python), "-m", __package__ + ".template_tasks", operation, str(path)]


def task_output(result):
    return result.stdout.decode("utf-8", errors="replace"), result.stderr.decode("utf-8", errors="replace")


def task_check(result, stdout, stderr):
    """Raise what a failed template task means: the author's delivery error, or a technical failure."""
    if result.returncode == DELIVERY_ERROR_EXIT:
        try:
            delivery = json.loads(stdout.strip().splitlines()[-1])["delivery_error"]
        except (IndexError, KeyError, TypeError, ValueError):
            delivery = None
        if delivery:
            raise DeliveryError(delivery)
    if result.returncode:
        raise RuntimeError(stderr[-6000:])


class Ended(Exception):
    """Raised by a host to end the evaluation with a result it decides (status, issues, result details)."""

    def __init__(self, status, issues, **details):
        super().__init__(status)
        self.status, self.issues, self.details = status, issues, details


class Host:
    """What one evaluation needs from its surroundings. The attribute defaults and the methods that do
    nothing are those of a standalone evaluation; `compute` and `obtain_binding` have no default."""

    mode = "benchmark"            # recorded with the result
    free_creation = False         # the template is the author's own, delivered with the design
    allow_equivalent_models = True
    unlimited_time = False
    project = None                # a Harness project (its scope.json may lift the parts cap)
    criteria_sha256 = None
    inventory_tier = None         # part cap of free creation
    max_tests = None              # trial cap of a free-creation template
    fillings = 2                  # how often the binding may be delivered: the second is a correction
    chrono_python = None
    step_s = .001
    physics_timeout_seconds = 300
    budget_errors = ()            # exceptions that end the evaluation as BUDGET_EXHAUSTED

    def __init__(self, source, attempt, template_source=None, task_text=None):
        self.source, self.attempt = Path(source), Path(attempt)
        if template_source is not None:   # a host may compute these two itself
            self.template_source = Path(template_source)
        if task_text is not None:
            self.task_text = task_text
        self.program_evidence = []    # files outside the attempt that record the programs run for it

    # -- programs -----------------------------------------------------------------------------------
    def compute(self, argv, timeout, request):
        """Run one template task (untrusted design and binding code) and return the completed process."""
        raise NotImplementedError

    def command(self, operation, request, python, timeout):
        path = task_request(self.attempt, operation, request)
        result = self.compute(task_argv(python, operation, path), timeout, path)
        stdout, stderr = task_output(result)
        path.with_suffix(".stdout.log").write_bytes(result.stdout)
        path.with_suffix(".stderr.log").write_bytes(result.stderr)
        task_check(result, stdout, stderr)

    def implementation_binding(self):
        return implementation_binding()

    # -- time ---------------------------------------------------------------------------------------
    def limit(self, seconds):
        return seconds

    def require_available(self):
        pass

    # -- the binding --------------------------------------------------------------------------------
    def obtain_binding(self, filling, context, feedback):
        """Put binding.py and parameter_sources.json into context['binding_dir'] and return a response
        with status 'ready'. `feedback` says what was wrong with the previous filling, if there was one."""
        raise NotImplementedError

    def binding_failure(self, response):
        """(status, issues, details) when a response ends the evaluation without a verdict, else None."""
        return None

    # -- what must stay unchanged, and further gates of the surroundings --------------------------------
    def frozen_files(self):
        return []

    def frozen_issue(self, before):
        return None

    def inventory_issues(self):
        return []

    def delivery_issues(self):
        """Issues of a registered delivery, or None when there is none or it is ready."""
        return None

    def static_issues(self):
        return []

    def withheld(self):
        """A reason why a complete evaluation must not be reported as a pass, or None."""
        return None

    # -- observers ----------------------------------------------------------------------------------
    def stage(self, name, **details):
        pass

    def progress(self, record):
        pass

    def prepared(self, directory, geometry):
        pass

    def motion(self, geometry, motions):
        pass


def evaluate(host):
    """Evaluate the design at host.source against host.template_source inside the new directory host.attempt.

    Returns the result, which is also written to <attempt>/template-result.json. Status PASS needs every
    planned trial to pass functionally and its simulated motion to pass the geometry audit."""
    source, attempt = host.source, host.attempt
    started = time.monotonic()
    summaries, motions = [], []
    plan, geometry, before = {}, {}, {}
    implementation = host.implementation_binding()
    prepared_file = attempt / "prepared/prepared.json"
    review_receipt = attempt / "template-review.json"
    plan_file = attempt / "plan.json"
    command, limit = host.command, host.limit

    def persist():
        host.progress({"attempt": str(attempt), "execution_mode": host.mode, "plan": plan, "tests": summaries})
        for row in summaries:
            write_json_atomic(attempt / "tests" / (row["test_id"] + ".outcome.json"), row)

    # Advisory findings about floating parts reach the author with any result but never decide it.
    assembly_warnings = []

    def finish(status, issues, **details):
        persist()
        if assembly_warnings and status != "PASS":
            issues = [*issues, *("Assembly check (advisory): " + warning for warning in assembly_warnings)]
        attempted = {row["test_id"] for row in summaries}
        completed = {row["test_id"] for row in summaries if row.get("execution_status") == "completed"}
        result = {"status": status, "issues": issues, "attempt": str(attempt), "tests": summaries,
                  "completed_tests": summaries, "motions": motions, "geometry": geometry,
                  "pending_tests": [t["id"] for t in plan.get("trials", []) if t["id"] not in completed],
                  "unrun_tests": [t["id"] for t in plan.get("trials", []) if t["id"] not in attempted],
                  "execution_mode": host.mode, "template_result": True,
                  "complete_instance_pass": status == "PASS", "source_bindings": before,
                  "criteria_sha256": host.criteria_sha256, "template_plan": str(plan_file),
                  "template_review": str(review_receipt), "prepared_file": str(prepared_file),
                  "execution_implementation": implementation,
                  "revision_execution_seconds": time.monotonic() - started,
                  "validation_scope": geometry.get("validation_scope"), "scope": SCOPE}
        result.update(details)
        if assembly_warnings:
            result["assembly_warnings"] = list(assembly_warnings)
        result["template_evidence_bindings"] = bound_files(
            p for p in [*retained_files(attempt), *host.program_evidence]
            if p.name not in ("capture.json", "capture-error.json", "publisher.log"))
        write_json_atomic(attempt / "template-result.json", result)
        return result

    try:
        host.require_available()
        scene = load_model_scene(source)
        if not host.allow_equivalent_models and any(
                scene.get(k) for k in ("joints", "spur_gears", "equivalent_elasticity")):
            return finish("NEEDS_REVISION", ["This custom experiment requires source contact without ideal/flexible/equivalent connections"])
        from .physical_parts import resolve_physical_part_inventory, check_physical_part_inventory
        inventory = resolve_physical_part_inventory(source, scene, task_text=host.task_text, project=host.project)
        write_json_atomic(attempt / "physical-part-inventory.json", inventory)
        errors = check_physical_part_inventory(inventory, host.inventory_tier, project=host.project)
        errors += host.inventory_issues()
        if errors:
            return finish("NEEDS_REVISION", errors)
        delivery_issues = host.delivery_issues()
        if delivery_issues is not None:
            return finish("NEEDS_REVISION", delivery_issues)
        static_errors = host.static_issues()
        if static_errors:
            return finish("NEEDS_REVISION", static_errors)

        template_source = host.template_source
        if not template_source.is_file():
            return finish("NEEDS_REVISION", ["Deliver task_template.py for free creation"])
        template_dir = attempt / "template"
        template_files = retained_files(template_source.parent)
        if host.free_creation:
            declared = [relative for relative in scene.get("authoring_sources", [])
                        if Path(relative).suffix.lower() in (".py", ".json")]
            dependency_file = source.parent / "task_template_dependencies.json"
            if dependency_file.is_file():
                dependencies = read(dependency_file)
                if not isinstance(dependencies, list) or any(not isinstance(item, str) for item in dependencies):
                    return finish("NEEDS_REVISION", ["task_template_dependencies.json must contain a list of relative filename strings"])
                declared = [*declared, *dependencies]
            template_files = [template_source, *[(source.parent / relative).resolve() for relative in declared]]
        for path in template_files:
            destination = template_dir / path.relative_to(template_source.parent)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        template_copy = template_dir / template_source.name
        binding_dir = attempt / "reviewer_binding"
        binding_dir.mkdir()
        binding = binding_dir / "binding.py"
        adjustment_file = source.parent / "template_adjustment.json"
        adjustments = read(adjustment_file) if adjustment_file.is_file() else {}
        if adjustments and (not isinstance(adjustments.get("parameters"), dict) or not adjustments.get("reason")):
            return finish("NEEDS_REVISION", ["template_adjustment.json needs parameters and reason"])
        source_files = [*retained_files(source.parent), *host.frozen_files(), *retained_files(template_source.parent)]
        source_files += [(source.parent / b["source"]).resolve() for b in scene["bodies"]]
        before = bound_files(source_files)
        frozen_issue = host.frozen_issue(before)
        if frozen_issue:
            return finish("HARNESS_ERROR", [frozen_issue])
        host.stage("geometry")
        command("prepare", {"scene": str(source), "output": str(prepared_file.parent)}, sys.executable, limit(1800))
        prepared = read(prepared_file)
        scope_bindings = (prepared.get("validation_scope") or {}).get("source_bindings", {})
        if scope_bindings:
            if bound_files(scope_bindings) != scope_bindings:
                return finish("HARNESS_ERROR", ["Equivalent model source evidence changed during preparation"])
            before.update(scope_bindings)
            source_files.extend(Path(path) for path in scope_bindings)
        geometry = read(prepared_file.parent / "geometry/geometry.json")
        if prepared.get("validation_scope"):
            geometry["validation_scope"] = prepared["validation_scope"]
        prepared_sources = retained_files(prepared_file.parent)
        source_files.extend(prepared_sources)
        before.update(bound_files(prepared_sources))
        host.prepared(prepared_file.parent, geometry)
        audit_file = attempt / "initial-geometry-audit.json"
        command("audit", {"prepared": str(prepared_file), "output": str(audit_file)}, sys.executable, limit(1800))
        if not read(audit_file).get("passed"):
            return finish("NEEDS_REVISION", read(audit_file).get("violations", []))
        from .floating_parts import advisory_report
        prepared_model = read(prepared_file)
        assembly = advisory_report(prepared_model["bodies"], prepared_model.get("joints") or [],
                                   attempt / "floating-parts.json")
        assembly_warnings.extend(finding["message"] for finding in (assembly or {}).get("findings", []))
        request = {"template": str(template_copy), "binding": str(binding), "plan": str(plan_file),
                   "requested_parameters": adjustments.get("parameters", {}),
                   "parameter_diagnostics": str(attempt / 'constructor-parameter-check.json')}
        replies, feedback = [], None
        # `replies` becomes the receipt's response log; a host may add the turns it interrupted or continued.
        context = {"binding_dir": binding_dir, "binding": binding, "template": template_copy,
                   "prepared_file": prepared_file, "adjustments": adjustments, "replies": replies}
        # One immediate correction opportunity for a malformed/missing binding,
        # without sending an implementation error back as a mechanical redesign.
        for filling in range(host.fillings):
            last = filling == host.fillings - 1
            response = host.obtain_binding(filling, context, feedback)
            replies.append(response)
            write_json_atomic(review_receipt, {"responses": replies, "source_bindings": before,
                                              "requested_parameters": request["requested_parameters"],
                                              "binding_file": str(binding), "ready": False})
            failure = host.binding_failure(response)
            if failure:
                status, issues, details = failure
                return finish(status, issues, **details)
            if response.get("status") == "provider_error":
                return finish("provider_error", [response], **{
                    key: response[key] for key in ("provider_error", "summary", "recoverable", "needs_external_action")
                    if key in response})
            if bound_files(source_files) != before or host.implementation_binding() != implementation:
                return finish("HARNESS_ERROR", ["Source/template or Harness implementation changed during independent filling"])
            if response.get("status") != "ready" or not binding.is_file():
                if not last:
                    feedback = "\nThe last turn did not deliver a ready binding.py. Correct the binding and return ready."
                    continue
                technical = not host.free_creation or response.get("status") == "ready"
                return finish("EVIDENCE_REQUIRED" if technical else "NEEDS_REVISION", [response],
                              template_binding_error=technical)
            try:
                command("plan", {**request, "output": str(plan_file)}, host.chrono_python, limit(900))
                plan = read(plan_file)
                if not plan["trials"]:
                    return finish("NEEDS_REVISION", ["Template plan declares no trials"])
                # A free-creation template is author-declared; benchmark/custom trial counts are fixed by the family.
                if host.free_creation and host.max_tests is not None and len(plan["trials"]) > host.max_tests:
                    return finish("NEEDS_REVISION", ["Template exceeds the selected test limit"])
                command("precheck", {**request, "prepared": str(prepared_file),
                                      "output": str(attempt / "binding_checks" / f"fill{filling+1:02d}"),
                                      "step_s": host.step_s},
                        host.chrono_python, limit(1800))
                break
            except host.budget_errors:
                raise
            except Exception as exc:
                parameter_report = Path(request['parameter_diagnostics'])
                if parameter_report.is_file() and 'ConstructorParameterError:' in str(exc):
                    diagnosed = read(parameter_report)
                    if diagnosed.get('status') == 'invalid_constructor_parameters':
                        return finish('NEEDS_REVISION', diagnosed['issues'], constructor_parameter_error=True)
                if last:
                    return finish("EVIDENCE_REQUIRED", [f"Reviewer binding failed technical precheck: {exc}"], template_binding_error=True)
                feedback = f"\nThe binding's technical validation failed. Correct binding/provenance only: {exc}"
        write_json_atomic(review_receipt, {"responses": replies, "source_bindings": before,
                                          "requested_parameters": request["requested_parameters"],
                                          "binding_file": str(binding), "ready": True})
        fill_bindings = bound_files([*retained_files(binding_dir), *retained_files(template_dir), plan_file, review_receipt])
        persist()
        for trial in plan["trials"]:
            host.require_available()
            host.stage("physics", active_test=trial["id"])
            output = attempt / "tests" / trial["id"]
            timeout = None if host.unlimited_time else limit(host.physics_timeout_seconds)
            row = {"test_id": trial["id"], "execution_started": True, "physical_pass": False,
                   "execution_status": "running", "assertions": [],
                   "native_summary_file": str(output / "summary.json"),
                   "native_csv_file": str(output / trial["id"] / "motion.csv"),
                   "native_poses_file": str(output / trial["id"] / "body_poses.jsonl"),
                   "geometry_audit": {"passed": False, "status": "not_run"}}
            summaries.append(row)
            persist()
            try:
                command("run", {**request, "prepared": str(prepared_file), "output": str(output),
                                "trial": trial["id"], "step_s": host.step_s}, host.chrono_python, timeout)
                native = read(output / "summary.json")["trials"][0]
                report = {}
                row.update(execution_status=native["status"], assertions=native.get("checks", []),
                           physical_pass=trial_complete(output, trial, prepared, structure_report=report))
                if report:
                    row["structural_motion"] = report
                if not row["physical_pass"]:
                    failed = [role for role, item in report.items() if not item["passed"]]
                    row["failure"] = {"missing_structural_motion": failed} if failed else native
            except host.budget_errors as exc:
                row.update(execution_status="BUDGET_EXHAUSTED", failure={"issues": [str(exc)]})
                raise
            except BoundedSubprocessError as exc:
                row.update(execution_status="SIMULATION_TIMEOUT" if exc.code == "BOUNDED_SUBPROCESS_TIMEOUT" else "RESOURCE_ERROR",
                           failure={"issues": [str(exc)]})
                host.require_available()
            except Exception as exc:
                row.update(execution_status="HARNESS_ERROR", failure={"issues": [str(exc)]})
            finally:
                persist()
        # All trials get their first opportunity before optional replay and source-motion audit.
        for row in summaries:
            output = attempt / "tests" / row["test_id"] / row["test_id"]
            if not Path(row["native_poses_file"]).is_file():
                continue
            try:
                command("replay", {"prepared": str(prepared_file), "poses": row["native_poses_file"],
                                  "trial": row["test_id"], "status": row["execution_status"],
                                  "output": str(output)}, sys.executable, limit(900))
                assets = read(output / "replay-assets.json")
                row["trace_file"] = str(output / "native-trace.json")
                motion = {"id": row["test_id"], "label": row["test_id"], "load_case_id": row["test_id"],
                          "motion_model_path": assets["model_file"], "scene_path": assets["scene_file"],
                          "replay_path": assets["replay_file"], "motion_trace": row["trace_file"],
                          "motion_frame_count": min(720, assets["sample_count"]),
                          "replay_version": file_digest(Path(row["trace_file"]), drop_cache=True)}
                motions.append(motion)
                host.motion(geometry, motions)
            except host.budget_errors:
                raise
            except Exception as exc:
                row["replay_error"] = str(exc)
            if not row["physical_pass"]:
                row["geometry_audit"] = {"passed": False, "status": "not_completed_for_rejected_test"}
                persist()
                continue
            host.stage("geometry_audit", active_test=row["test_id"])
            try:
                audit_file = output / "geometry-audit.json"
                command("audit", {"prepared": str(prepared_file), "poses": row["native_poses_file"],
                                  "output": str(audit_file)}, sys.executable, limit(1800))
                row["geometry_audit"] = read(audit_file)
            except host.budget_errors:
                raise
            except Exception as exc:
                row["geometry_audit"] = {"passed": False, "status": "audit_error", "issues": [str(exc)]}
            persist()
        static_errors = host.static_issues()
        if static_errors:
            return finish("NEEDS_REVISION", static_errors)
        if (bound_files(source_files) != before or bound_files(fill_bindings) != fill_bindings
                or host.implementation_binding() != implementation):
            return finish("HARNESS_ERROR", ["Source, filled template or implementation changed during validation"])
        technical = [row for row in summaries if row.get("execution_status") in
                     {"binding_or_execution_error", "assessment_error", "HARNESS_ERROR"}
                     and not source_model_failure(row) and not numerical_execution_failure(row)]
        if technical:
            return finish("EVIDENCE_REQUIRED", ["Template binding or assessment requires technical repair", *technical],
                          template_binding_error=True)
        numerical_failures = [row for row in summaries if numerical_execution_failure(row)]
        if numerical_failures:
            return finish("NEEDS_REVISION", ["Native execution did not converge; no physical verdict is available. "
                          "Revise the source model or execution while retaining the task and solver acceptance gates",
                          *numerical_failures], numerical_failure_unresolved=True)
        source_failures = [row for row in summaries if source_model_failure(row)]
        if source_failures:
            return finish("NEEDS_REVISION", ["Authored equivalent model violated its domain or connection requirements; "
                          "revise the source model or operation using justified source parameters", *source_failures])
        success = len(summaries) == len(plan["trials"]) and all(
            row["physical_pass"] and row["geometry_audit"].get("passed") is True for row in summaries)
        withheld = host.withheld()
        if withheld:
            return finish("NEEDS_REVISION", [withheld])
        return finish("PASS" if success else "NEEDS_REVISION",
                      [] if success else ["Template tasks or original-source motion checks did not pass"])
    except host.budget_errors as exc:
        return finish("BUDGET_EXHAUSTED", [str(exc)])
    except Ended as end:
        return finish(end.status, end.issues, **end.details)
    except DeliveryError as exc:
        # Same rule as the direct-scene path: the author fixes its delivery; only a capability gap is the Harness's.
        return finish("HARNESS_ERROR" if str(exc).startswith("CAPABILITY_GAP:") else "NEEDS_REVISION", [str(exc)])
    except Exception as exc:
        import traceback
        return finish("HARNESS_ERROR", [f"{type(exc).__name__}: {exc}"], traceback=traceback.format_exc())
