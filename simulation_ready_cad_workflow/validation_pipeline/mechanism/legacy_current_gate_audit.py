from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = "legacy_current_gate_audit_v1"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inside(root: Path, value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    resolved = path.resolve()
    resolved.relative_to(root.resolve())
    return resolved


def _certificate_summary(run_dir: Path) -> dict[str, Any]:
    files = sorted((run_dir / "results").glob("*/certificate.json"))
    verdicts: list[str] = []
    for path in files:
        value = _read_json(path)
        verdicts.append(str(value.get("verdict") or "NOT_AVAILABLE"))
    return {
        "count": len(files),
        "verdicts": verdicts,
        "historical_pass_count": sum(item == "KINEMATIC_CERTIFIED" for item in verdicts),
    }


def _migration_summary(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {
            "recorded": False,
            "passed": False,
            "status": "NOT_RECORDED",
            "trace_count": 0,
            "passed_trace_count": 0,
            "failed_trace_count": 0,
            "selected_pose_count": 0,
            "max_penetration_mm": None,
            "broad_exclusion_count": 0,
            "component_contact_authoritative_count": 0,
        }
    value = _read_json(path)
    traces = [item for item in value.get("traces") or [] if isinstance(item, dict)]
    selected = 0
    maximum = 0.0
    exclusions = 0
    authoritative = 0
    for item in traces:
        sampling = item.get("sampling") or {}
        geometry = item.get("geometry_legality") or {}
        selected += int(
            sampling.get("selected_sample_count")
            or geometry.get("sample_count")
            or 0
        )
        maximum = max(maximum, float(geometry.get("max_penetration_m") or 0.0))
        exclusions += len(item.get("historical_broad_body_pair_collision_exclusions") or [])
        contact = geometry.get("component_contact_intent") or {}
        authoritative += int(contact.get("authoritative") is True)
    return {
        "recorded": True,
        "path": str(path),
        "sha256": _sha256(path),
        "passed": value.get("passed") is True,
        "status": str(value.get("status") or "NOT_AVAILABLE"),
        "trace_count": int(value.get("trace_count") or len(traces)),
        "passed_trace_count": int(value.get("passed_trace_count") or 0),
        "failed_trace_count": int(value.get("failed_trace_count") or 0),
        "selected_pose_count": selected,
        "max_penetration_mm": round(maximum * 1000.0, 6),
        "broad_exclusion_count": exclusions,
        "component_contact_authoritative_count": authoritative,
    }


def _plan_summary(plan_files: list[Path]) -> dict[str, Any]:
    plans = [_read_json(path) for path in plan_files]
    acceptance = [
        item.get("acceptance_contract")
        for item in plans
        if isinstance(item.get("acceptance_contract"), dict)
    ]
    accepted = bool(plans) and len(acceptance) == len(plans) and all(
        item.get("status") == "PASS"
        and item.get("certificate_authority") is True
        for item in acceptance
    )
    return {
        "count": len(plan_files),
        "files": [str(path) for path in plan_files],
        "typed_acceptance_recorded": len(acceptance) == len(plans) and bool(plans),
        "typed_acceptance_passed": accepted,
        "families": sorted(
            {
                str(item.get("family") or "unknown")
                for item in plans
            }
        ),
    }


def _contact_policy_summary(physical_traces: list[Path]) -> dict[str, Any]:
    authoritative = 0
    legacy_support_only = 0
    for path in physical_traces:
        trace = _read_json(path)
        semantics = trace.get("branch_semantics") or {}
        geometry = trace.get("collision_geometry") or {}
        policy = (
            semantics.get("component_contact_intent_policy")
            or geometry.get("component_contact_intent_policy")
        )
        interface = semantics.get("physical_interface_policy")
        if isinstance(policy, dict) or isinstance(interface, dict):
            authoritative += 1
        elif (
            semantics.get("physical_compliant_supports")
            or semantics.get("analytical_transmission_interfaces")
        ):
            legacy_support_only += 1
    return {
        "trace_count": len(physical_traces),
        "authoritative_trace_count": authoritative,
        "legacy_support_only_trace_count": legacy_support_only,
        "complete": bool(physical_traces) and authoritative == len(physical_traces),
        "note": (
            "legacy support metadata does not identify exact body/solid pairs"
            if legacy_support_only
            else ""
        ),
    }


def _collider_fidelity_summary(run_dir: Path, physical_count: int) -> dict[str, Any]:
    reports = sorted(run_dir.glob("derived_adapters/**/collider_fidelity.json"))
    values = [_read_json(path) for path in reports]
    passed = bool(values) and all(item.get("passed") is True for item in values)
    derived_assets = any(run_dir.glob("derived_adapters/**/*.obj"))
    return {
        "recorded": bool(reports),
        "passed": passed,
        "report_count": len(reports),
        "reports": [str(path) for path in reports],
        "derivable_without_pychrono": bool(physical_count and derived_assets),
    }


def audit_run(
    workspace_root: str | Path,
    run: str | Path,
    *,
    skip: bool = False,
    skip_reason: str = "",
) -> dict[str, Any]:
    workspace = Path(workspace_root).resolve()
    run_dir = _inside(workspace, run)
    relative = run_dir.relative_to(workspace).as_posix()
    if skip:
        return {
            "run": relative,
            "run_name": run_dir.name,
            "status": "SKIPPED_BY_SCOPE",
            "skip_reason": skip_reason or "explicitly excluded",
            "run_directory_read": False,
            "historical_artifacts_modified": False,
            "pychrono_rerun": False,
        }

    status_path = run_dir / "run_status.json"
    status = _read_json(status_path)
    plan_files = sorted((run_dir / "plans").glob("*.json"))
    physical_traces = sorted((run_dir / "traces").glob("**/physical.trace.json"))
    ideal_references = sorted((run_dir / "traces").glob("**/ideal_reference.trace.json"))
    ideal_dynamics = sorted((run_dir / "traces").glob("**/ideal_dynamics.trace.json"))
    legacy_reduced = sorted((run_dir / "traces").glob("**/reduced.trace.json"))
    migration = _migration_summary(
        run_dir / "migration" / "legacy_sampled_physical_audit_v1.json"
    )
    plans = _plan_summary(plan_files)
    contact = _contact_policy_summary(physical_traces)
    fidelity = _collider_fidelity_summary(run_dir, len(physical_traces))
    certificate = _certificate_summary(run_dir)

    gaps: list[str] = []
    if not fidelity["passed"]:
        gaps.append("collider_fidelity_not_recorded_or_not_passing")
    if not plans["typed_acceptance_passed"]:
        gaps.append("typed_acceptance_contract_not_authoritative")
    if not migration["recorded"]:
        gaps.append("saved_pose_sampled_audit_not_recorded")
    elif not migration["passed"]:
        gaps.append("saved_pose_geometry_legality_failed")
    if not contact["complete"]:
        gaps.append("component_contact_intent_not_authoritative")
    if len(ideal_references) < len(physical_traces):
        gaps.append("deterministic_ideal_reference_missing")
    if migration["broad_exclusion_count"]:
        gaps.append("historical_broad_body_pair_collision_exclusion_disclosed")

    geometry_repair = migration["recorded"] and not migration["passed"]
    if geometry_repair:
        action = "REPAIR_AUTHORITATIVE_CAD_THEN_NEW_FULL_RUN"
        rationale = (
            "saved physical poses contain illegal STEP-solid penetration; "
            "a geometry change invalidates old hashes, so current recertification "
            "requires a new physical run"
        )
    elif not migration["recorded"]:
        action = "RUN_DERIVED_SAMPLED_AUDIT_FIRST"
        rationale = (
            "generate the saved-pose audit from existing traces before deciding "
            "whether any PyChrono rerun is necessary"
        )
    elif gaps:
        action = "DERIVE_MISSING_EVIDENCE_BEFORE_RERUN"
        rationale = (
            "reuse immutable traces and collision assets for fidelity, contact "
            "policy, and ideal-reference derivation; start a new physical run "
            "only if new bindings or repaired geometry make the old trace stale"
        )
    else:
        action = "CURRENT_GATES_RECORDED"
        rationale = "all current evidence categories are recorded and passing"

    return {
        "run": relative,
        "run_name": run_dir.name,
        "status": (
            "CURRENT_GATES_RECORDED"
            if not gaps
            else "CURRENT_CERTIFICATION_NOT_ESTABLISHED"
        ),
        "historical_run_status": str(status.get("status") or "NOT_AVAILABLE"),
        "historical_certificate": certificate,
        "plans": plans,
        "physical_trace_count": len(physical_traces),
        "ideal_reference_trace_count": len(ideal_references),
        "ideal_dynamics_trace_count": len(ideal_dynamics),
        "legacy_reduced_trace_count": len(legacy_reduced),
        "collider_fidelity": fidelity,
        "sampled_physical_legality": migration,
        "component_contact_intent": contact,
        "current_gate_gaps": gaps,
        "geometry_repair_and_physics_rerun_required_for_current_certificate": geometry_repair,
        "recommended_action": action,
        "recommendation_rationale": rationale,
        "historical_artifacts_modified": False,
        "pychrono_rerun": False,
    }


def build_report(
    workspace_root: str | Path,
    runs: Iterable[str | Path],
    *,
    skip_prefixes: Iterable[str] = (),
) -> dict[str, Any]:
    workspace = Path(workspace_root).resolve()
    prefixes = tuple(str(item) for item in skip_prefixes)
    cases = []
    for run in runs:
        name = Path(run).name
        skipped = any(name.startswith(prefix) for prefix in prefixes)
        cases.append(
            audit_run(
                workspace,
                run,
                skip=skipped,
                skip_reason=(
                    "Kimi scissor-lift case remains untouched by explicit user scope"
                    if skipped
                    else ""
                ),
            )
        )
    audited = [item for item in cases if item["status"] != "SKIPPED_BY_SCOPE"]
    return {
        "schema_version": SCHEMA_VERSION,
        "method": "read_only_saved_artifact_inventory_and_existing_sampled_audit",
        "workspace_root": str(workspace),
        "pychrono_rerun": False,
        "historical_artifact_mutation": False,
        "case_count": len(cases),
        "audited_case_count": len(audited),
        "skipped_case_count": len(cases) - len(audited),
        "current_gates_recorded_count": sum(
            item["status"] == "CURRENT_GATES_RECORDED" for item in audited
        ),
        "physics_rerun_required_for_current_certificate_count": sum(
            item.get(
                "geometry_repair_and_physics_rerun_required_for_current_certificate"
            )
            is True
            for item in audited
        ),
        "cases": cases,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Read-only audit of old mechanisms against the current Harness gates",
        "",
        "This report only reads existing plans, traces, certificates and already generated sampled solid reviews; PyChrono was not re-run, and no historical run artifact was rewritten.",
        "",
        "| Run | Historical status | Physical trajectory | Sampled solid review | Max penetration | Collider fidelity | Typed target | Part-level contact | Ideal reference | Current certificate needs physics re-run |",
        "|---|---|---:|---|---:|---|---|---|---:|---|",
    ]
    for item in report.get("cases") or []:
        if item.get("status") == "SKIPPED_BY_SCOPE":
            lines.append(
                f"| {item['run_name']} | Skipped by scope | - | Not read | - | - | - | - | - | No (not judged) | |"
            )
            continue
        audit = item["sampled_physical_legality"]
        fidelity = item["collider_fidelity"]
        acceptance = item["plans"]
        contact = item["component_contact_intent"]
        maximum = audit.get("max_penetration_mm")
        lines.append(
            "| "
            + " | ".join(
                [
                    item["run_name"],
                    item["historical_run_status"],
                    str(item["physical_trace_count"]),
                    (
                        f"{audit['passed_trace_count']}/{audit['trace_count']} Through"
                        if audit["recorded"]
                        else "Not recorded"
                    ),
                    "—" if maximum is None else f"{maximum:.3f} mm",
                    "Through" if fidelity["passed"] else "Missing current evidence",
                    "Through" if acceptance["typed_acceptance_passed"] else "Missing current binding",
                    "Through" if contact["complete"] else "Missing solid-pair declaration",
                    str(item["ideal_reference_trace_count"]),
                    (
                        "is"
                        if item[
                            "geometry_repair_and_physics_rerun_required_for_current_certificate"
                        ]
                        else "Do not rerun yet"
                    ),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            f"- Audited {report.get('audited_case_count', 0)} cases, skipped {report.get('skipped_case_count', 0)} cases.",
            f"- The authoritative CAD must be fixed first, then physics rerun with a new hash, before a current certificate can be requested: {report.get('physics_rerun_required_for_current_certificate_count', 0)} item(s).",
            "- Do not re-run yet does not equal a current PASS; it only means Collider fidelity, part-level contact or the ideal reference should first be derived from existing immutable artifacts, to avoid wasting old work.",
            "- Historical certificates are kept as historical facts; no old PASS was upgraded into a current-rule PASS.",
            "",
            "## Minimal action for each case",
            "",
        ]
    )
    action_text = {
        "REPAIR_AUTHORITATIVE_CAD_THEN_NEW_FULL_RUN": (
            "Fix the authoritative CAD first; the existing sampled poses contain illegal solid penetration. After the geometry and hash change,"
            "to request a current certificate, real physics must be rerun in a new run directory"
        ),
        "RUN_DERIVED_SAMPLED_AUDIT_FIRST": (
            "First generate a sampled solid review from the existing trajectory without rerunning PyChrono; after reviewing the derived results,"
            "then decide whether a new physics run is needed"
        ),
        "DERIVE_MISSING_EVIDENCE_BEFORE_RERUN": (
            "First derive Collider fidelity, part-level contact and"
            "ideal reference from the existing immutable trajectory and collision assets; rerun physics only when a new binding or repaired geometry invalidates the old trajectory"
        ),
        "CURRENT_GATES_RECORDED": "Current evidence categories recorded and passed",
    }
    for item in report.get("cases") or []:
        if item.get("status") == "SKIPPED_BY_SCOPE":
            detail = "Skipped per user scope; the Kimi scissor-lift run directory was not read."
        else:
            detail = action_text.get(
                item.get("recommended_action"),
                "Fill in the gaps one by one according to the JSON report.",
            )
        lines.append(f"- **{item['run_name']}**: {detail}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit historical runs against current harness evidence gates without rerunning physics."
    )
    parser.add_argument("--workspace-root", required=True)
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--skip-prefix", action="append", default=[])
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args(argv)

    workspace = Path(args.workspace_root).resolve()
    report = build_report(
        workspace,
        args.run,
        skip_prefixes=args.skip_prefix,
    )
    json_path = _inside(workspace, args.output_json)
    md_path = _inside(workspace, args.output_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="",
    )
    md_path.write_text(render_markdown(report), encoding="utf-8", newline="")
    print(json.dumps({
        "output_json": str(json_path),
        "output_md": str(md_path),
        "audited_case_count": report["audited_case_count"],
        "skipped_case_count": report["skipped_case_count"],
        "pychrono_rerun": False,
        "historical_artifact_mutation": False,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
