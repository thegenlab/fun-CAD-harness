"""Stage-by-stage interface audit for unfamiliar designs; the formal template is unchanged, and physics advancement only calls the common native."""

from pathlib import Path
from dataclasses import asdict, replace
from types import SimpleNamespace
import argparse, importlib, json, sys, time, traceback, difflib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark_templates.runtime import (
    ProtocolValues,
    load_source_module,
    execute,
    evaluate,
    build_trial_model,
)
from benchmark_templates import native


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def required_signals(template, trial):
    return (
        set(template.required_signals)
        | set(trial.required_signals)
        | {n for c in trial.checks for n in c.signals()}
    ) - {"time_s", "native_time_s"}


def action_signature(action):
    return {k: v for k, v in asdict(action).items() if k not in ("start_s", "end_s")}


def stage_plan(template, by_trial=False):
    """Merge identical adjacent operation interfaces; keep all original trial/segment references, and do not count repetitions as new interfaces."""
    probes = {}
    for trial in template.trials:
        boundaries = sorted(
            {
                0.0,
                trial.duration_s,
                *[
                    v
                    for a in trial.actions
                    for v in (a.start_s, a.end_s)
                    if 0 <= v <= trial.duration_s
                ],
            }
        )
        previous = []
        for left, right in zip(boundaries, boundaries[1:]):
            active = [a for a in trial.actions if a.start_s < right and a.end_s > left]
            key = json.dumps(
                {
                    "before": [action_signature(a) for a in previous],
                    "during": [action_signature(a) for a in active],
                    "gravity": trial.gravity,
                    "trial_identity": trial.id if by_trial else None,
                },
                sort_keys=True,
            )
            row = probes.setdefault(
                key,
                {
                    "probe_id": f"phase_{len(probes)+1:03}",
                    "preceding_actions": previous,
                    "active_actions": active,
                    "gravity": trial.gravity,
                    "original_stages": [],
                    "required_signals": set(),
                },
            )
            row["original_stages"].append(
                {
                    "trial": trial.id,
                    "start_s": left,
                    "end_s": right,
                    "task_ids": sorted(
                        {task for c in trial.checks for task in c.task_ids}
                    ),
                }
            )
            row["required_signals"].update(required_signals(template, trial))
            previous = active
    return list(probes.values())


def serial_plan(row):
    return {
        **row,
        "preceding_actions": [asdict(a) for a in row["preceding_actions"]],
        "active_actions": [asdict(a) for a in row["active_actions"]],
        "required_signals": sorted(row["required_signals"]),
    }


def apply_gravity(model, value):
    # Trial environment equivalent to the common execute; the model is not rotated and gravity is not stacked a second time.
    if value is None:
        return
    from simulation_ready_cad_workflow.validation_pipeline.mechanism.pychrono_core import (
        load_pychrono_core,
    )

    ch = load_pychrono_core()
    if isinstance(value, (int, float)):
        old = model.system.GetGravitationalAcceleration()
        norm = (old.x**2 + old.y**2 + old.z**2) ** 0.5
        if norm == 0 and value > 0:
            raise ValueError("original gravity direction not declared")
        xyz = (
            (0, 0, 0)
            if value == 0
            else tuple(v * value / norm for v in (old.x, old.y, old.z))
        )
    else:
        xyz = value
    model.system.SetGravitationalAcceleration(ch.ChVector3d(*xyz))


def inspect_model(template, trial, model):
    ports = {a.port for a in trial.actions}
    signals = required_signals(template, trial)
    missing_ports = sorted(ports - set(model.actuators))
    missing_signals = sorted(signals - set(model.signals))
    read = {}
    errors = {}
    for name in sorted(signals - set(missing_signals)):
        try:
            read[name] = model.signals[name].read()
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    expressions = []
    times = sorted(
        {0.0, trial.duration_s, *[t for c in trial.checks for t in c.boundaries()]}
    )
    # Only checks that the complete DSL can be evaluated; these repeated values are explicitly synthetic data, not a complete native trajectory.
    synthetic = {
        "time_s": times,
        **{name: [value] * len(times) for name, value in read.items()},
    }
    for c in trial.checks:
        if c.evidence == "manual":
            expressions.append({"check": c.id, "status": "manual_evidence_required"})
            continue
        if c.signals() - set(synthetic):
            expressions.append({"check": c.id, "status": "missing_observables"})
            continue
        try:
            result = evaluate(c.expression, synthetic)
            expressions.append(
                {
                    "check": c.id,
                    "status": "synthetic_evaluation_completed",
                    "synthetic_result": result["passed"],
                }
            )
        except Exception as exc:
            expressions.append(
                {
                    "check": c.id,
                    "status": "evaluation_error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return {
        "trial": trial.id,
        "missing_ports": missing_ports,
        "missing_signals": missing_signals,
        "native_initial_readings": read,
        "reading_errors": errors,
        "expressions": expressions,
        "model_scope": model.scope,
        "task_evidence_gaps": getattr(model, "task_evidence_gaps", {}),
        "meaning": "Actual port/reading binding and synthetic DSL dry run; not a machine pass",
    }


def run_probe(template, binding, protocol, source, row, output, step, seconds):
    started = time.perf_counter()
    record = {
        "probe_id": row["probe_id"],
        "original_stages": row["original_stages"],
        "kind": "bounded_interface_call_on_fresh_original_model",
        "not_original_full_trial": True,
    }
    try:
        trial = next(
            t for t in template.trials if t.id == row["original_stages"][0]["trial"]
        )
        model = build_trial_model(binding, source, step, protocol, trial)
        apply_gravity(model, row["gravity"])
        missing_ports = {
            a.port for a in row["preceding_actions"] + row["active_actions"]
        } - set(model.actuators)
        missing_signals = row["required_signals"] - set(model.signals)
        if missing_ports or missing_signals:
            raise ValueError(
                f"missing interface ports={sorted(missing_ports)}, signals={sorted(missing_signals)}"
            )
        # Keep the original input value/limit/control mode; only the scheduling time of the short probe is defined separately, and the formal trial is never changed.
        operations = []
        offset = seconds if row["preceding_actions"] else 0.0
        for action in row["preceding_actions"]:
            operations.append(replace(action, start_s=0.0, end_s=seconds).operation())
        for action in row["active_actions"]:
            operations.append(
                replace(action, start_s=offset, end_s=offset + seconds).operation()
            )
        duration = offset + seconds
        result = native.run(
            model,
            operations,
            duration_s=duration,
            step_s=step,
            output=output,
            required_signals=tuple(sorted(row["required_signals"])),
            sample_times=(offset, duration),
        )
        observations = {
            name: {
                "initial": result["initial"].get(name),
                "final": result["final"].get(name),
            }
            for name in sorted(row["required_signals"])
        }
        record.update(
            status="native_interface_call_completed",
            actual_time_s=result["actual_time_s"],
            steps=result["steps"],
            operations=[asdict(o) for o in operations],
            observations=observations,
            task_evidence_gaps=getattr(model, "task_evidence_gaps", {}),
            events_emitted_by_runner=result.get("events", []),
            event_observation_status="requires_judge_source_mapping_review; absence_of_event_is_not_adapter_failure",
            phase_prerequisite_status="fresh_source_plus_short_preceding_operations_only; original full chronology not reached",
            functional_pass=None,
        )
    except Exception as exc:
        record.update(
            status="interface_call_error",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
            attribution="judge_to_classify_program_error_vs_source_numerical_or_mechanical_failure",
        )
    record["wall_s"] = time.perf_counter() - started
    return record


def write_notes(
    path, fid, template, parameters, protocol, notes, binding_path, baseline
):
    lines = [
        f"# {fid} independent judge fill-in and adaptation record",
        "",
        "Fixed content: the original family code, the applicable task selection rules, and the action/criterion meanings are unmodified. The values below come from the normal operation and source definition of the new design; an unobserved event is not automatically treated as an adaptation failure, and a short call is not treated as a full functional pass.",
        "",
        "## Protocol fields filled in",
        "",
        "| Field | Actual value | Unit | Source / basis for value selection |",
        "|---|---|---|---|",
    ]
    definitions = {p.name: p for p in parameters}
    for key, value in protocol.items():
        lines.append(
            f"| {key} | {value} | {definitions[key].unit} | {notes.get('protocol_basis',{}).get(key,'pending the judge to give the source field/OPERATING reference')} |"
        )
    for label, key in [
        ("Actual author and source evidence", "author_evidence"),
        ("Actual operation ports", "ports"),
        ("Actual measurement sources", "signals"),
        ("Reason for the short code segment", "special_code"),
        ("Mechanical functions missing from the design", "mechanical_missing_features"),
        ("Adaptations not yet identified/completed", "unresolved_adaptation"),
    ]:
        lines += [
            "",
            f"## {label}",
            "",
            "```json",
            json.dumps(
                notes.get(key, {} if key in ("ports", "signals") else []),
                ensure_ascii=False,
                indent=2,
            ),
            "```",
        ]
    lines += ["", "The actual author/model source is proven by the source delivery log; the judge does not pose as the Grok/Kimi author."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    text = binding_path.read_text(encoding="utf-8")
    before = baseline.read_text(encoding="utf-8") if baseline else ""
    diff = "".join(
        difflib.unified_diff(
            before.splitlines(True),
            text.splitlines(True),
            fromfile=str(baseline) if baseline else "new binding",
            tofile=str(binding_path),
        )
    )
    (path.parent / "binding.diff").write_text(diff, encoding="utf-8")


def audit_exit_code(summary):
    """Only interface/execution errors return 2; failed physical values and pending manual evidence are not treated as program errors."""
    for trial in summary.get("trial_interfaces", []):
        if trial.get("status") == "model_or_interface_error" or any(
            trial.get(key)
            for key in ("missing_ports", "missing_signals", "reading_errors")
        ):
            return 2
        if any(
            row.get("status") in ("evaluation_error", "missing_observables")
            for row in trial.get("expressions", [])
        ):
            return 2
    for trial in summary.get("original_prefix", {}).get("trials", []):
        if trial.get("status") in ("binding_or_execution_error", "assessment_error"):
            return 2
    if any(
        row.get("status") != "native_interface_call_completed"
        for row in summary.get("phase_calls", [])
    ):
        return 2
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--notes", type=Path)
    parser.add_argument("--baseline-binding", type=Path)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--step", type=float)
    parser.add_argument("--probe-seconds", type=float, default=0.005)
    parser.add_argument("--prefix-seconds", type=float, default=0.01)
    parser.add_argument("--probe-id", action="append")
    args = parser.parse_args()
    start = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    family = importlib.import_module("benchmark_templates.families." + args.family)
    binding = load_source_module(args.binding)
    p = ProtocolValues(family.PARAMETERS, binding.PROTOCOL)
    template = family.build(p).validate()
    protocol = dict(p.used)
    notes = json.loads(args.notes.read_text(encoding="utf-8")) if args.notes else {}
    plan = stage_plan(template, by_trial=hasattr(binding, "build_model_for_trial"))
    unknown_probes = set(args.probe_id or ()) - {row["probe_id"] for row in plan}
    if unknown_probes:
        parser.error("Unknown probe IDs: " + ", ".join(sorted(unknown_probes)))
    dump(
        args.output / "template_contract.json",
        {
            "template": asdict(template),
            "protocol_values_used": protocol,
            "scope": "current unchanged whole-template contract, not physical verdict",
        },
    )
    dump(args.output / "phase_plan.json", [serial_plan(row) for row in plan])
    write_notes(
        args.output / "judge_fill_in.md",
        args.family,
        template,
        family.PARAMETERS,
        protocol,
        notes,
        args.binding,
        args.baseline_binding,
    )
    summary = {
        "family_id": args.family,
        "whole_template_constructed": True,
        "variant": template.variant,
        "source_task_ids": list(template.source_task_ids),
        "planned_interface_groups": len(plan),
        "native_requested": args.native,
        "robustness_verdict": "requires_human_review_of_source_mapping_and_phase_calls",
        "mechanical_missing_features": notes.get("mechanical_missing_features", []),
        "unresolved_adaptation": notes.get("unresolved_adaptation", []),
        "trial_interfaces": [],
        "phase_calls": [],
    }
    if args.native:
        if (
            args.source is None
            or args.step is None
            or not 0 < args.step <= min(args.probe_seconds, args.prefix_seconds)
        ):
            raise ValueError(
                "The native audit must specify prepared and a valid source step size, and does not guess the step size/physics settings"
            )
        for trial in template.trials:
            try:
                summary["trial_interfaces"].append(
                    inspect_model(
                        template,
                        trial,
                        build_trial_model(
                            binding, args.source, args.step, protocol, trial
                        ),
                    )
                )
            except Exception as exc:
                summary["trial_interfaces"].append(
                    {
                        "trial": trial.id,
                        "status": "model_or_interface_error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        dump(args.output / "audit_summary.json", summary)
        summary["original_prefix"] = execute(
            template,
            binding,
            protocol,
            source_dir=args.source,
            output=args.output / "original_prefix",
            step_s=args.step,
            startup_seconds=args.prefix_seconds,
        )
        for row in plan:
            if args.probe_id and row["probe_id"] not in args.probe_id:
                continue
            summary["phase_calls"].append(
                run_probe(
                    template,
                    binding,
                    protocol,
                    args.source,
                    row,
                    args.output / row["probe_id"],
                    args.step,
                    args.probe_seconds,
                )
            )
            dump(args.output / "audit_summary.json", summary)
    summary["wall_s"] = time.perf_counter() - start
    dump(args.output / "audit_summary.json", summary)
    print(
        json.dumps(
            {
                "family_id": args.family,
                "planned_groups": len(plan),
                "native_calls": len(summary["phase_calls"]),
                "wall_s": summary["wall_s"],
                "verdict": summary["robustness_verdict"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    return audit_exit_code(summary)


if __name__ == "__main__":
    raise SystemExit(main())
