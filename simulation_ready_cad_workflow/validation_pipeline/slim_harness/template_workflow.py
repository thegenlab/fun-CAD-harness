"""Template stages inside Slim's existing build/revise loop; no new physics engine."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import shutil
import time

from ..mechanism.io import write_json_atomic
from ..runtime.bounded_subprocess import run_bounded_subprocess
from . import modes, template_evaluation as evaluation
from .budget import ActiveBudgetExhausted
from .modes import BINDING_SECONDS, binding_of
from .construction_budget import BudgetExhausted
from .template_evaluation import (bound_files, numerical_execution_failure, read, retained_files,  # noqa: F401
                                  source_model_failure, trial_complete)
from .trace_storage import file_digest

BUDGET_ERRORS = (ActiveBudgetExhausted, BudgetExhausted)
# Reviewer turns interrupted by provider load are continued in the same session.
REVIEW_CONTINUE_RETRIES = 6  # default; a campaign may raise it with CADHARNESS_REVIEW_CONTINUE_RETRIES


def review_continue_retries():
    """Continue budget per filling; operators raise it when a relay is unstable (never restart the review)."""
    value = os.environ.get("CADHARNESS_REVIEW_CONTINUE_RETRIES")
    return int(value) if value and value.isdigit() and int(value) > 0 else REVIEW_CONTINUE_RETRIES
REVIEW_CONTINUE_PROMPT = ("continue\n(The previous turn was interrupted by a provider error such as rate limiting. "
                          "Files written during the interrupted turn may not have been kept: check the binding directory, "
                          "then finish the task and return the required response.)")
_TRANSIENT_TERMS = ("429", "too many requests", "at capacity", "overloaded", "temporarily unavailable",
                    "service unavailable", "502", "503", "504", "stream disconnected", "internal server error",
                    # Relay gateways behind Cloudflare (relay.example.com) time out long requests with 524.
                    "524", "a timeout occurred", "origin_response_timeout")
_NOT_TRANSIENT_TERMS = ("usage limit", "unauthorized", "authentication", "token_revoked", "not logged in",
                        "invalid api key", "insufficient", "balance")
# A turn stopped at the Harness time limit (e.g. a slow relay) keeps its session; continue it in place
# a bounded number of times instead of discarding the reviewer's context.
REVIEW_TIME_LIMIT_CONTINUES = 3  # default; CADHARNESS_REVIEW_TIME_LIMIT_CONTINUES overrides (0: the limit is final)
# With CADHARNESS_REVIEW_SHARED_TIME_LIMIT=1 one filling has a single time limit: a turn continued after a
# provider interruption (or a resumed session) gets only what is left of it, never a new full limit.
REVIEW_MIN_CONTINUE_SECONDS = 60


def review_time_limit_continues():
    value = os.environ.get("CADHARNESS_REVIEW_TIME_LIMIT_CONTINUES")
    return int(value) if value and value.isdigit() else REVIEW_TIME_LIMIT_CONTINUES


def review_shared_time_limit():
    return os.environ.get("CADHARNESS_REVIEW_SHARED_TIME_LIMIT") == "1"


def time_limit_reached(reason):
    """The response a turn stopped at the Harness time limit returns, for a filling whose shared limit is used up."""
    message = "The reviewer filling reached its time limit (" + reason + ")."
    return {"status": "provider_error", "summary": message, "provider_error": {"kind": "timeout", "message": message}}
REVIEW_TIME_LIMIT_PROMPT = ("continue\n(The previous turn reached its time limit before you returned the response. "
                            "Your session and context are kept. Files written during the interrupted turn may not have "
                            "been kept: check the binding directory, then finish the task and return the required response.)")
# A re-run of an interrupted project resumes the reviewer's saved session (set by the caller as
# flow.resume_review_session) instead of starting a new review that would discard its context.
# The client ended its turn without the required final response (a closing remark instead of the JSON
# object, seen with Kimi): asked for it in the same session, a bounded number of times.
REVIEW_RESPONSE_CONTINUES = 2
REVIEW_RESPONSE_PROMPT = ("continue\n(Your last message ended the turn without the required final response. "
                          "Finish the task, then end with ONLY the JSON object the final response contract asks for.)")


def response_missing(response):
    """The client ran its turn to the end but returned no valid final response (not a provider or quota
    failure, and not a turn the Harness cancelled, which reports the same error kind)."""
    return (isinstance(response, dict) and response.get("status") == "provider_error"
            and (response.get("provider_error") or {}).get("kind") == "response"
            and (response.get("sandbox") or {}).get("client_completed") is True)


REVIEW_RESUME_INSTRUCTIONS = "\n\nYour instructions for this task again in full, with the paths of this attempt:\n"
# Constructor self-binding (re-judge arm `self`): the binder is the design's own constructor, working from
# its work record instead of its original session. Everything after the role sentence is the reviewer's text.
CONSTRUCTOR_RECORD = "constructor_record/WORK_RECORD.md"
CONSTRUCTOR_BINDER_ROLE = (
    "You are the constructor who designed and built the source design named below, in an earlier session that "
    "is not available now. Your own work record from that session is {record} (read-only): read it before you "
    "start. The design is final and frozen. In this turn you fill the Harness test template for your own design, "
    "the step an independent reviewer otherwise performs; the requested decisions below are the ones you recorded "
    "with the design. ")
INDEPENDENT_BINDER_ROLE = "You are the independent Harness template reviewer and instance filler. "
BINDING_TIME_LIMIT_ISSUE = ("The test binding was not delivered within its 40-minute limit; "
                            "this evaluation has no verdict.")


def binder_role(project, state):
    """Opening sentence of the filling prompt: the independent reviewer's, or the constructor's own when the
    project is a self-binding re-judge (its work record must then be present)."""
    if (state.get("request") or {}).get("binder_identity") != "constructor":
        return INDEPENDENT_BINDER_ROLE
    record = Path(project) / CONSTRUCTOR_RECORD
    if not record.is_file():
        raise FileNotFoundError("Constructor self-binding needs " + CONSTRUCTOR_RECORD + " in the project")
    return CONSTRUCTOR_BINDER_ROLE.format(record=record)


REVIEW_RESUME_PROMPT = ("continue\n(Your previous review turn was interrupted and this attempt was restarted; your session "
                        "and context are kept. The binding directory for this attempt is {binding_dir}; files you had "
                        "written before were copied into it where they were recoverable. Check it, then finish the task "
                        "and return the required response.)")


def turn_time_limit(response):
    """The Harness stopped the turn at its time limit (not a provider or quota failure)."""
    if not isinstance(response, dict) or response.get("status") != "provider_error":
        return False
    error = response.get("provider_error") or {}
    return error.get("kind") == "timeout" or "time limit" in str(response.get("summary") or "").lower()


def transient_provider_error(response):
    """A provider failure that waiting fixes (load, rate limiting), not exhausted quota or a login problem."""
    if not isinstance(response, dict) or response.get("status") != "provider_error":
        return False
    error = response.get("provider_error") or {}
    text = " ".join(str(value) for value in (error.get("message"), response.get("summary"))).lower()
    return any(term in text for term in _TRANSIENT_TERMS) and not any(term in text for term in _NOT_TRANSIENT_TERMS)


def review_continue_delay(retry):
    """Backoff before 'continue'; CADHARNESS_REVIEW_CONTINUE_BACKOFF='10,20' gives 10 s, then 20 s for every later retry."""
    value = os.environ.get("CADHARNESS_REVIEW_CONTINUE_BACKOFF", "")
    steps = [int(part) for part in value.split(",") if part.strip().isdigit()]
    if steps:
        return steps[min(retry, len(steps) - 1)]
    return min(60 * 2 ** retry, 300)


def _base_worker(worker):
    while hasattr(worker, "budget") and hasattr(worker, "worker"):
        worker = worker.worker
    return worker


def review_turn(flow, binding_dir, prompt, timeout, replies, *, sleep=time.sleep, clock=time.monotonic):
    """One reviewer filling turn in a new session, continued in place after transient provider errors.

    The session starts empty (like fresh=True) but is retained, so after 429 / "model at capacity" /
    5xx the reviewer is sent "continue" in the same session instead of a restarted review that would
    discard its context and prompt cache. Interrupted responses are kept in `replies`. Quota
    exhaustion and login failures are returned unchanged, as before.
    """
    reviewer = _base_worker(flow.reviewer)
    resume = getattr(flow, "resume_review_session", None)
    first_prompt = prompt
    if resume:
        # Only the first filling of a re-run resumes; later fillings start their own session.
        flow.resume_review_session = None
        source = getattr(flow, "resume_review_files", None)
        if source and Path(source).is_dir():
            for path in sorted(Path(source).iterdir()):
                target = Path(binding_dir) / path.name
                if path.is_file() and not path.is_symlink() and not target.exists():
                    shutil.copy2(path, target)
        # The restarted attempt has new paths, and the session may hold the instructions only as a pointer
        # to a file of the interrupted turn: they are given again in full.
        first_prompt = REVIEW_RESUME_PROMPT.format(binding_dir=binding_dir) + REVIEW_RESUME_INSTRUCTIONS + prompt
        replies.append({"status": "resumed", "resumed_session": resume, "resumed_files_from": str(source) if source else None})
    reviewer.session_id = resume or None
    # A project with the protocol binding gives one binding a single, final time limit (what the
    # self-binding re-judge runs set through the two environment switches above).
    protocol = binding_of(getattr(flow, "state", None)) is not None
    shared, started = review_shared_time_limit() or protocol, clock()
    time_limit_continues = 0 if protocol else review_time_limit_continues()
    # A resumed session already used part of the filling's limit in its interrupted turns.
    budget = timeout() - (float(getattr(flow, "resume_review_elapsed", 0) or 0) if shared and resume else 0)
    if shared and budget < REVIEW_MIN_CONTINUE_SECONDS:
        reviewer.session_id = None
        return time_limit_reached("used by the interrupted turns of this session" if resume else
                                  "no time left for this binding")
    flow.publish("template_review", active_test=None)
    response = flow.turn("template_review_fill", lambda directory: flow.reviewer.run_turn(
        binding_dir, first_prompt, directory, budget, fresh=False))
    time_limits = unanswered = 0
    for retry in range(review_continue_retries()):
        if not getattr(reviewer, "session_id", None):
            break
        if transient_provider_error(response):
            next_prompt = REVIEW_CONTINUE_PROMPT
        elif response_missing(response) and unanswered < REVIEW_RESPONSE_CONTINUES:
            unanswered += 1
            next_prompt = REVIEW_RESPONSE_PROMPT
        elif turn_time_limit(response) and time_limits < time_limit_continues:
            time_limits += 1
            next_prompt = REVIEW_TIME_LIMIT_PROMPT
        else:
            break
        # Nothing is overloaded when only the final response is missing: ask at once.
        delay = 0 if next_prompt is REVIEW_RESPONSE_PROMPT else review_continue_delay(retry)
        remaining = budget - (clock() - started) - delay if shared else timeout()
        if shared and remaining < REVIEW_MIN_CONTINUE_SECONDS:
            replies.append(response)
            response = time_limit_reached("no time left to continue after a provider interruption")
            break
        replies.append({**response, "continued_after_seconds": delay})
        sleep(delay)
        flow.publish("template_review", active_test=None)
        response = flow.turn("template_review_fill", lambda directory: flow.reviewer.run_turn(
            binding_dir, next_prompt, directory, remaining, fresh=False))
    reviewer.session_id = None
    return response


# The evaluation itself (prepare, audit, plan, precheck, simulate, verdict) is template_evaluation.evaluate;
# this module supplies what a Harness project adds: the reviewer turn, budget, capture, dashboard, delivery gates.
HARNESS_IMPLEMENTATION = ("template_workflow.py", "static_source_metadata.py", "print_delivery.py", "step_delivery.py")


def implementation_binding():
    """Bind the loaded code a Harness result depends on, independently of the project data workspace."""
    return evaluation.implementation_binding(HARNESS_IMPLEMENTATION)


class ProjectHost(evaluation.Host):
    """One evaluation of the current revision of a Harness project."""

    def __init__(self, flow, config, run, attempt):
        super().__init__(run / "design/scene.json", attempt)
        self.flow, self.config, self.run = flow, config, run
        self.project, self.mode = flow.project, config["mode"]
        self.free_creation = config["mode"] == "free"
        changes = config.get("changes", {})
        self.allow_equivalent_models = changes.get("allow_equivalent_models") is not False
        self.unlimited_time = bool(changes.get("unlimited_time"))
        self.criteria_sha256, self.chrono_python = flow.criteria_sha256, flow.chrono_python
        self.budget_errors = BUDGET_ERRORS
        self.prompt, self.filling_seconds = None, 0.0
        self.protocol_binding = binding_of(flow.state) is not None

    @property
    def task_text(self):
        return (self.project / "task.md").read_text(encoding="utf-8")

    @property
    def template_source(self):
        return self.run / "design/task_template.py" if self.free_creation else Path(self.config["template_file"])

    @property
    def inventory_tier(self):
        # Benchmark/custom families fix the tasks; the tier part cap applies only to free creation.
        from .budget import get_tier
        return None if modes.template_owned_tests(self.project) else (self.flow.tier or get_tier("high"))

    @property
    def max_tests(self):
        flow = self.flow
        if flow.construction:
            return flow.construction.snapshot()["config"]["max_tests"]
        return flow.tier.max_tasks_per_design if flow.tier else 5

    @property
    def step_s(self):
        return min(.001, float(getattr(self.flow, "physics_max_step_seconds", .001)))

    @property
    def physics_timeout_seconds(self):
        flow = self.flow
        if flow.construction:
            return flow.construction.snapshot()["config"]["simulation_timeout_seconds"]
        return flow.physics_timeout_seconds

    def implementation_binding(self):
        return implementation_binding()

    def limit(self, seconds):
        return self.flow.budget.limit(seconds)

    def require_available(self):
        self.flow.budget.require_available()

    def command(self, operation, request, python, timeout):
        from ..trajectory.capture import HarnessProgramCapture
        flow, source = self.flow, self.source
        path = evaluation.task_request(self.attempt, operation, request)
        env = dict(os.environ)
        env.pop("SIMREADY_CONSTRUCTION_PROJECT", None)
        prior = (flow.project / "worker_turns").glob("t*_*")
        indices = [int(p.name.split("_", 1)[0][1:]) for p in prior
                   if p.name.split("_", 1)[0][1:].isdigit()]
        turn_dir = flow.project / "worker_turns" / f"t{max(indices, default=0)+1:03d}_harness_{operation}"
        phase = flow.state.get("phase", "template_" + operation)
        argv = evaluation.task_argv(python, operation, path)
        flow.publish(phase, active_turn={"id": turn_dir.name, "directory": str(turn_dir),
                                         "source": "harness_program"})
        try:
            with HarnessProgramCapture(source.parent, turn_dir) as capture:
                with capture.command(json.dumps(argv, ensure_ascii=False)) as event:
                    with flow.budget.active("physical_simulation" if operation == "run" else "template_" + operation):
                        from .execution import run_compute
                        result = run_compute(
                            argv, cwd=flow.workspace, env=env, timeout_seconds=timeout, max_rss_bytes="auto",
                            workspace=flow.workspace,project=flow.project,inputs=[source.parent,path],outputs=[self.attempt],
                            experimental_no_timeout=timeout is None,runner=run_bounded_subprocess)
                    stdout, stderr = evaluation.task_output(result)
                    event.update(exit_code=result.returncode, stdout=stdout, stderr=stderr,
                                 aggregated_output="\n".join(text for text in (stdout, stderr) if text))
                    path.with_suffix(".stdout.log").write_bytes(result.stdout)
                    path.with_suffix(".stderr.log").write_bytes(result.stderr)
                    (turn_dir / "stdout.log").write_bytes(result.stdout)
                    (turn_dir / "stderr.log").write_bytes(result.stderr)
                    evaluation.task_check(result, stdout, stderr)
        finally:
            self.program_evidence.extend(p for p in (turn_dir / name for name in
                                         ("program.json", "events.jsonl", "stdout.log", "stderr.log")) if p.is_file())
            flow.publish(phase, active_turn={})

    def frozen_files(self):
        return [self.project / name for name in ("task.md", "criteria.json", "mode.json")]

    def frozen_issue(self, before):
        if before[str((self.project / "criteria.json").resolve())] != self.criteria_sha256:
            return "Criteria changed before template execution"
        return None

    def inventory_issues(self):
        from .static_source_metadata import grouped_manifest_findings
        return grouped_manifest_findings(self.source, read(self.project / "criteria.json"))

    def delivery_issues(self):
        from .step_delivery import refresh_registered_step_delivery
        delivery = refresh_registered_step_delivery(self.project, self.source, self.attempt)
        if delivery is not None and delivery.get("status") != "ready":
            return delivery.get("issues", [])
        return None

    def static_issues(self):
        from .print_delivery import load_registered_static_evidence
        _, errors = load_registered_static_evidence(self.project, self.source)
        return errors

    def withheld(self):
        if self.flow.state.get("first_pass_handoff"):
            return "First test coverage retained; author completion is still required"
        return None

    def stage(self, name, **details):
        self.flow.publish(name, **details)

    def progress(self, record):
        write_json_atomic(self.project / "template-progress.json", record)

    def prepared(self, directory, geometry):
        # The shared capture queues dashboard publication outside native execution.
        from ..trajectory.capture import publish_attempt
        flow, source = self.flow, self.source
        capture_result = {"source": str(source), "command": "template_prepare", "status": "GEOMETRY_READY"}
        publish_attempt(flow.workspace, directory, capture_result, project=flow.project,
                        destination=source, stage="geometry_ready")
        publish_attempt(flow.workspace, directory, capture_result, project=flow.project,
                        destination=source, stage="finished")
        flow._preview(self.run, geometry, [])

    def motion(self, geometry, motions):
        self.flow._preview(self.run, geometry, [], motions)

    def filling_prompt(self, context):
        flow, config, source = self.flow, self.config, self.source
        adjustments = context["adjustments"]
        try:
            role = binder_role(flow.project, flow.state)
        except FileNotFoundError as error:
            raise evaluation.Ended("HARNESS_ERROR", [str(error)]) from None
        # Inspect declarations without executing untrusted template code on the host.
        motion_hint = ""
        source_text = Path(context["template"]).read_text(encoding="utf-8-sig")
        if "STRUCTURE_MOTION" in source_text:
            try:
                tree = ast.parse(source_text)
            except SyntaxError:
                pass  # The template precheck reports syntax errors.
            else:
                if any(isinstance(node, ast.Name) and node.id == "STRUCTURE_MOTION"
                       and isinstance(node.ctx, ast.Store) for node in ast.walk(tree)):
                    motion_hint = (
                        "If the template declares STRUCTURE_MOTION, export STRUCTURE_BODIES mapping every named "
                        "role to its distinct moving source body ID. Trace each role to the actual working part in "
                        "the supplied geometry and mechanism. Report absent parts instead of mapping unrelated movers. "
                    )
        prompt = (
            role + f"Read {flow.workspace / 'benchmark_templates/AUTHORING_API.md'}. "
            + ("Write all newly authored explanations, parameter provenance, code comments and reports in English. "
               if config.get("language") == "en" else "")
            + f"Task: {self.task_text}\nSource design: {source.parent}\nTemplate: {context['template']}\n"
            f"Prepared source model (read-only): {context['prepared_file']}\n"
            f"Write {context['binding']}, exporting PROTOCOL and build_model(source_dir, step_s, protocol), "
            "or build_model_for_trial(source_dir, step_s, protocol, trial_id). "
            "Use benchmark_templates.cad_native.build_native on the supplied prepared.json. Keep all original "
            "bodies, source callbacks before_step/after_step/commit_inputs and the prepared model unchanged. "
            "Existing observer wrappers may wrap source callbacks, retaining and calling the original hook. "
            "Map observations through real signals and operations, never expected outputs or substitute mechanics. "
            f"{motion_hint}"
            "Keep binding dependencies in the binding directory. "
            + ("Find prepared.json through the source_dir argument or relative to binding.py, never by an "
               "absolute path: the binding is evaluated again in another location. " if self.protocol_binding else "")
            + ("Review the newly authored template for prompt coverage, operations and checks; report concrete template defects. "
               if config["mode"] == "free" else "The selected task template is fixed; do not rewrite it. ")
            + "The constructor owns difficulty and parameter decisions. Implement requested parameter values; "
            "record disagreement as advice, not a veto. Technical binding errors should be repaired in the binding. "
            "Keep the selected template's operation modes: parameter notes do not authorize replacing them. "
            "Do not ignore template input efforts in an actuator wrapper. "
            f"Requested decisions: {json.dumps(adjustments, ensure_ascii=False)}\n"
            "Write parameter_sources.json as an object keyed by each used PROTOCOL parameter, with "
            "value (the actual resolved value) and source (source file/geometry/task/constructor decision). "
            "Do not edit the source, template, task, Harness, solver or results. Return ready after filling."
        )
        prior_plans = sorted((flow.project / "runs").glob("r*/template_runs/a*/plan.json"))
        if prior_plans:
            prior = read(prior_plans[-1])
            prompt += ("\nPrior reviewed protocol: " + json.dumps(prior.get("protocol", {}), ensure_ascii=False)
                       + ". Preserve prior difficulty/protocol choices unless the constructor explicitly changes them. "
                       "Rebind source-dependent quantities to the current design and document their provenance.")
        return prompt

    def binding_limit(self):
        # With the protocol binding the two fillings share the 40 minutes of one binding. Only the
        # binder's own turns count, not the Harness plan and precheck between them.
        return self.limit(max(0.0, BINDING_SECONDS - self.filling_seconds) if self.protocol_binding else BINDING_SECONDS)

    def obtain_binding(self, filling, context, feedback):
        if self.prompt is None:
            self.prompt = self.filling_prompt(context)
        if feedback:
            self.prompt += feedback
        filling_started = time.monotonic()
        # Interrupted and continued turns are logged in the same list the evaluation writes to the receipt.
        response = review_turn(self.flow, context["binding_dir"], self.prompt, self.binding_limit, context["replies"])
        self.filling_seconds += time.monotonic() - filling_started
        return response

    def binding_failure(self, response):
        if (self.protocol_binding and turn_time_limit(response)
                and BINDING_SECONDS - self.filling_seconds < REVIEW_MIN_CONTINUE_SECONDS):
            # The binding's own 40 minutes are used up (not the project budget, not a request timeout).
            # Final: not a provider failure to retry on the same design. The constructor gets it as the
            # outcome of this evaluation; a later submission has a new binding.
            return ("EVIDENCE_REQUIRED", [BINDING_TIME_LIMIT_ISSUE, response],
                    {"template_binding_error": True, "binding_time_limit": True})
        return None


def run_revision(flow):
    config = modes.settings(flow.project)
    run = flow.project / "runs" / f"r{flow.state['revision']:02d}"
    root = run / "template_runs"
    root.mkdir(exist_ok=True)
    index = max([int(p.name[1:]) for p in root.glob("a[0-9]*") if p.name[1:].isdigit()] + [0]) + 1
    attempt = root / f"a{index:03d}"
    attempt.mkdir()
    return evaluation.evaluate(ProjectHost(flow, config, run, attempt))


def publication_valid(value, run):
    """Recheck the current source, reviewed fill, implementation and complete trials."""
    try:
        run = Path(run).resolve()
        project = run.parent.parent
        from ..snapshot_paths import workspace_for, resolve, binding_paths, implementation_matches
        archive = workspace_for(run)
        def local_path(path):
            return resolve(archive, path) if archive else Path(path).resolve()
        config = modes.settings(project)
        if (not config or value.get("execution_mode") != config["mode"]
                or value.get("status") != "PASS" or value.get("template_result") is not True
                or value.get("pending_tests") or value.get("unrun_tests")):
            return False
        attempt = local_path(value["attempt"])
        if attempt.parent != run / "template_runs":
            return False
        for group in ("source_bindings", "template_evidence_bindings"):
            bindings = value.get(group)
            if archive and bindings:
                bindings = binding_paths(archive, bindings)
            if not bindings or bound_files(bindings) != bindings:
                return False
        implementation = value.get("execution_implementation")
        current = implementation_binding()
        if not implementation:
            return False
        if archive:
            # The receiving implementation must still match every saved digest;
            # only its workspace prefix is allowed to differ.
            if not implementation_matches(archive, implementation, current):
                return False
        elif bound_files(implementation) != implementation or current != implementation:
            return False
        source = run / "design/scene.json"
        if source not in {local_path(path) for path in value["source_bindings"]}:
            return False
        if file_digest(project / "criteria.json", drop_cache=True) != value["criteria_sha256"]:
            return False
        review = read(local_path(value["template_review"]))
        if review.get("ready") is not True or not review.get("responses") or review["responses"][-1].get("status") != "ready":
            return False
        if not review.get("source_bindings") or any(value["source_bindings"].get(path) != digest
                                                    for path, digest in review["source_bindings"].items()):
            return False
        plan = read(local_path(value["template_plan"]))
        rows = value.get("tests", [])
        if [row["test_id"] for row in rows] != [trial["id"] for trial in plan["trials"]] or not rows:
            return False
        prepared = read(local_path(value["prepared_file"]))
        if not read(attempt / "initial-geometry-audit.json").get("passed"):
            return False
        for row, trial in zip(rows, plan["trials"]):
            directory = attempt / "tests" / row["test_id"]
            native = read(directory / "summary.json")["trials"][0]
            audit = read(directory / row["test_id"] / "geometry-audit.json")
            if (read(attempt / "tests" / (row["test_id"] + ".outcome.json")) != row
                    or row.get("execution_status") != "completed" or row.get("physical_pass") is not True
                    or row.get("assertions") != native.get("checks") or row.get("geometry_audit") != audit
                    or audit.get("passed") is not True or not trial_complete(directory, trial, prepared)):
                return False
        from .print_delivery import load_registered_static_evidence
        _, errors = load_registered_static_evidence(project, source)
        return not errors
    except (OSError, ValueError, KeyError, TypeError):
        return False
