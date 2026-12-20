"""Common task interface: the template defines the actions and criteria, and an independent binding file connects to the real PyChrono model.

No particular machine is created here, and the judge is not allowed to modify the test criteria. All families call the same executor.
The result only represents the observation and judgment of the task declared in this round; it is not a formal Harness certification.
"""

from dataclasses import dataclass
from pathlib import Path
import argparse
import ast
import csv
import json
import math
import sys
import time
from collections.abc import Mapping
from . import native
from simulation_ready_cad_workflow.validation_pipeline.slim_harness.measurements import (
    validate_expression,
    evaluate,
)

# The physical object interface of the original alarm clock prototype continues to be used for real models; a family template only needs the six types below.
NativeModel = native.NativeModel
Signal = native.Signal
Actuator = native.Actuator
load_source_module = native.load_source_module


@dataclass(frozen=True)
class Parameter:
    name: str
    description: str
    unit: str
    minimum: float | None = None
    maximum: float | None = None
    default: object = None
    choices: tuple | None = None
    owner: str = "protocol"

    def resolve(self, values):
        value = values.get(self.name, self.default)
        if value is None:
            raise ValueError(
                f"Protocol parameter not filled in: {self.name}({self.description}, {self.unit})"
            )
        if self.choices is not None:
            if value not in self.choices:
                raise ValueError(f"{self.name} must belong to {self.choices}")
            return value
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{self.name} must be a finite number")
        if self.minimum is not None and value < self.minimum:
            raise ValueError(f"{self.name} is below the allowed lower limit")
        if self.maximum is not None and value > self.maximum:
            raise ValueError(f"{self.name} is above the allowed upper limit")
        return value


class ProtocolValues(Mapping):
    """Only the parameters actually read by the selected variant are validated; unselected optional features do not require extra fields."""

    def __init__(self, parameters, values):
        self.parameters = {p.name: p for p in parameters}
        self.values = dict(values)
        self.used = {}

    def __getitem__(self, name):
        if name not in self.parameters:
            raise KeyError(name)
        if name not in self.used:
            self.used[name] = self.parameters[name].resolve(self.values)
        return self.used[name]

    def __iter__(self):
        return iter(self.parameters)

    def __len__(self):
        return len(self.parameters)


@dataclass(frozen=True)
class Action:
    # A normal operation, not a forced motion trajectory; the actual force magnitude always has an upper limit.
    port: str
    start_s: float
    end_s: float
    mode: str
    value: float
    max_effort: float
    gain: float = 0.0
    damping: float = 0.0
    min_effort: float | None = None
    stop_at: float | None = None
    stop_direction: int = 1
    bias_effort: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "start_s", native.canonical_time(self.start_s))
        object.__setattr__(self, "end_s", native.canonical_time(self.end_s))

    def operation(self):
        return native.Operation(
            self.port,
            self.start_s,
            self.end_s,
            self.mode,
            self.value,
            self.max_effort,
            self.gain,
            self.damping,
            self.min_effort,
            self.stop_at,
            self.stop_direction,
            self.bias_effort,
        )


@dataclass(frozen=True)
class Check:
    id: str
    task_ids: tuple[str, ...]
    expression: str
    description: str
    evidence: str = "physics"  # manual is a physical check explicitly required by the problem statement; no native signal is faked

    def __post_init__(self):
        if self.evidence != "physics":
            return
        # Only the time constants of window/after/before are normalized; force, angle and length thresholds are never touched.
        tree = ast.parse(self.expression, mode="eval")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                positions = (
                    (1, 2)
                    if node.func.id == "window"
                    else (1,) if node.func.id in ("after", "before") else ()
                )
                for i in positions:
                    if i < len(node.args) and isinstance(node.args[i], ast.Constant):
                        node.args[i].value = native.canonical_time(node.args[i].value)
        object.__setattr__(self, "expression", ast.unparse(tree))

    def signals(self):
        if self.evidence == "manual":
            return set()
        if self.evidence != "physics":
            raise ValueError("Unknown evidence kind")
        tree = validate_expression(self.expression)
        return {
            node.args[0].value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "signal"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        }

    def boundaries(self):
        # Automatically identifies the fixed instants in window/after/before, ensuring real solver samples exist at these boundaries.
        if self.evidence == "manual":
            return set()
        result = set()
        for node in ast.walk(validate_expression(self.expression)):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            args = (
                node.args[1:] if node.func.id in ("window", "after", "before") else ()
            )
            for arg in args:
                if isinstance(arg, ast.Constant) and isinstance(
                    arg.value, (int, float)
                ):
                    result.add(float(arg.value))
        return result


@dataclass(frozen=True)
class Trial:
    id: str
    duration_s: float
    actions: tuple[Action, ...]
    checks: tuple[Check, ...]
    description: str = ""
    gravity: tuple[float, float, float] | float | None = None
    required_signals: tuple[str, ...] = ()
    sample_times: tuple[float, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "duration_s", native.canonical_time(self.duration_s))
        object.__setattr__(
            self,
            "sample_times",
            tuple(native.canonical_time(t) for t in self.sample_times),
        )


@dataclass(frozen=True)
class Template:
    family_id: str
    source_task_ids: tuple[str, ...]
    required_signals: tuple[str, ...]
    trials: tuple[Trial, ...]
    description: str = ""
    optional_signals: tuple[str, ...] = ()
    variant: str = "default"

    def validate(self):
        if not self.trials or not self.source_task_ids:
            raise ValueError("A template must have tasks and executable trials")
        ids = [trial.id for trial in self.trials]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate trial ID")
        covered = set()
        for trial in self.trials:
            if (
                not math.isfinite(trial.duration_s)
                or trial.duration_s <= 0
                or not trial.checks
            ):
                raise ValueError(f"{trial.id} is missing a positive duration or criteria")
            check_ids = [check.id for check in trial.checks]
            if len(check_ids) != len(set(check_ids)):
                raise ValueError(f"{trial.id} Duplicate criterion ID")
            for action in trial.actions:
                action.operation().validate()
                if action.end_s > trial.duration_s + 1e-12:
                    raise ValueError(f"{trial.id} has an operation exceeding the trial duration")
            for check in trial.checks:
                check.signals()
                if not check.task_ids or not set(check.task_ids) <= set(
                    self.source_task_ids
                ):
                    raise ValueError(f"{check.id} has no corresponding original function")
                covered.update(check.task_ids)
                for t in check.boundaries():
                    if not 0 <= t <= trial.duration_s:
                        raise ValueError(f"{check.id} has an observation window exceeding the simulation duration")
            for t in trial.sample_times:
                if not math.isfinite(t) or not 0 <= t <= trial.duration_s:
                    raise ValueError("Sampling boundaries must lie within the actual trial")
        if covered != set(self.source_task_ids):
            raise ValueError(f"Original functions not tested: {set(self.source_task_ids)-covered}")
        return self


def build_trial_model(binding, source_dir, step_s, protocol, trial):
    """The normal trial preparation of the original may choose fixtures by trial identity; the binding is not allowed to rewrite actions/criteria."""
    factory = getattr(binding, "build_model_for_trial", None)
    if factory is not None:
        return factory(Path(source_dir), step_s, protocol, trial.id)
    return binding.build_model(Path(source_dir), step_s, protocol)


def execute(
    template,
    binding,
    protocol,
    *,
    source_dir,
    output,
    step_s,
    trial_id=None,
    startup_seconds=None,
    motion_bodies=(),
):
    """Calls the same physics executor; a start-up prefix does not count as the full function passing."""
    template.validate()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    selected = [t for t in template.trials if trial_id is None or t.id == trial_id]
    if not selected:
        raise ValueError("No trial selected")
    summary = {
        "family_id": template.family_id,
        "variant": template.variant,
        "source_task_ids": list(template.source_task_ids),
        "trials": [],
        "harness_certified": False,
        "started_at_unix": time.time(),
    }
    for trial in selected:
        destination = output / trial.id
        record = {
            "id": trial.id,
            "status": "loading",
            "checks": [],
            "functional_pass": None,
        }
        summary["trials"].append(record)
        try:
            # Each trial reloads the complete original model; the state changed by the previous trial cannot be reused.
            model = build_trial_model(binding, source_dir, step_s, protocol, trial)
            trial_tasks = {task for check in trial.checks for task in check.task_ids}
            gaps = {
                task: reason
                for task, reason in getattr(model, "task_evidence_gaps", {}).items()
                if task in trial_tasks
            }
            if gaps:
                record["task_evidence_gaps"] = gaps
            required = set(template.required_signals) | set(trial.required_signals)
            required |= {name for c in trial.checks for name in c.signals()}
            required -= {"time_s", "native_time_s"}
            missing = required - set(model.signals)
            if missing:
                raise ValueError(f"Missing native observation binding: {sorted(missing)}")
            if trial.gravity is not None:
                from simulation_ready_cad_workflow.validation_pipeline.mechanism.pychrono_core import (
                    load_pychrono_core,
                )

                ch = load_pychrono_core()
                if isinstance(trial.gravity, (int, float)):
                    magnitude = float(trial.gravity)
                    if not math.isfinite(magnitude) or magnitude < 0:
                        raise ValueError("Invalid gravity magnitude")
                    old = model.system.GetGravitationalAcceleration()
                    norm = math.sqrt(old.x**2 + old.y**2 + old.z**2)
                    if norm == 0 and magnitude > 0:
                        raise ValueError(
                            "Source gravity direction unavailable; explicit source gravity binding required"
                        )
                    vector = (
                        (0.0, 0.0, 0.0)
                        if magnitude == 0
                        else tuple(v * magnitude / norm for v in (old.x, old.y, old.z))
                    )
                else:
                    vector = trial.gravity
                model.system.SetGravitationalAcceleration(ch.ChVector3d(*vector))
            duration = (
                trial.duration_s
                if startup_seconds is None
                else min(trial.duration_s, startup_seconds)
            )
            boundaries = set(trial.sample_times) | {
                x for c in trial.checks for x in c.boundaries()
            }
            result = native.run(
                model,
                [a.operation() for a in trial.actions],
                duration_s=duration,
                step_s=step_s,
                output=destination,
                required_signals=tuple(required),
                sample_times=tuple(x for x in boundaries if x <= duration),
                motion_bodies=motion_bodies,
            )
            record.update(
                status=result["status"],
                actual_time_s=result["actual_time_s"],
                steps=result["steps"],
                model_scope=model.scope,
                initial_state=model.initial_state,
            )
            if startup_seconds is None:
                with (destination / "motion.csv").open(encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                signals = {
                    key: [float(row[key]) for row in rows]
                    for key in rows[0]
                    if key != "phase"
                }
                for check in trial.checks:
                    if check.evidence == "manual":
                        record["checks"].append(
                            {
                                "id": check.id,
                                "task_ids": list(check.task_ids),
                                "description": check.description,
                                "passed": None,
                                "status": "awaiting_manual_evidence",
                            }
                        )
                        continue
                    try:
                        assessed = evaluate(check.expression, signals)
                    except (
                        ValueError,
                        TypeError,
                        IndexError,
                        ZeroDivisionError,
                    ) as exc:
                        # A judging program error only means there is no conclusion this time; it cannot pose as a mechanical function failure.
                        assessed = {
                            "passed": None,
                            "status": "assessment_error",
                            "error": str(exc),
                        }
                    unavailable = {
                        task: gaps[task] for task in check.task_ids if task in gaps
                    }
                    if unavailable and assessed.get("status") != "assessment_error":
                        # The real values of the components are still saved; facts such as a missing pin/missing collision cannot be hidden only in the scope text.
                        assessed["numerical_passed"] = assessed.get("passed")
                        assessed.update(
                            passed=None,
                            status="unavailable_physical_evidence",
                            evidence_gaps=unavailable,
                        )
                    record["checks"].append(
                        {
                            "id": check.id,
                            "task_ids": list(check.task_ids),
                            "description": check.description,
                            **assessed,
                        }
                    )
                record["functional_pass"] = (
                    None
                    if any(c["passed"] is None for c in record["checks"])
                    else all(c["passed"] for c in record["checks"])
                )
                if any(c.get("status") == "assessment_error" for c in record["checks"]):
                    record["status"] = "assessment_error"
            else:
                record["scope"] = "startup_prefix_only"
        except Exception as exc:
            record.update(
                status="binding_or_execution_error",
                error=f"{type(exc).__name__}: {exc}",
            )
        (output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return summary


def run_cli(build, parameters):
    parser = argparse.ArgumentParser(
        description="Mechanical family template: connects to an independent Python binding file to run"
    )
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", type=float, default=0.001)
    parser.add_argument("--trial")
    parser.add_argument("--startup-seconds", type=float)
    args = parser.parse_args()
    binding = load_source_module(args.binding)
    values = ProtocolValues(parameters, binding.PROTOCOL)
    template = build(values).validate()
    protocol = dict(values.used)
    result = execute(
        template,
        binding,
        protocol,
        source_dir=args.source,
        output=args.output,
        step_s=args.step,
        trial_id=args.trial,
        startup_seconds=args.startup_seconds,
    )
    print(json.dumps(result, ensure_ascii=False))
    # A physical failure is still a successfully completed test; a missing binding, execution error and judging error are reported to the batch scheduler as errors.
    if any(t["status"] != "completed" for t in result["trials"]):
        raise SystemExit(2)
    return result
