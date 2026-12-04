"""Benchmark A test load provided by itself; it does not repair the internal structure of the machine under test."""

from dataclasses import dataclass
import math
from .native import Signal


@dataclass
class HangingCableLoad:
    body: object
    drum_angle: Signal
    drum_speed: Signal
    radius_m: float
    initial_height_m: float
    tension_n: float = 0.0


def add_hanging_cable_load(
    model,
    *,
    drum_id,
    frame_id,
    axis,
    radius_m,
    mass_kg,
    initial_center,
    stiffness_n_m=30000.0,
    damping_ratio=0.2,
):
    """The original drum is connected to a real load rigid body and an equivalent rope that carries tension and can go slack; currently used for test stands with Z up.

    The rope elongation is determined jointly by the actual drum angle and the load position. The weight acts back on the original drum through the rope tension;
    the load position is not set directly to r*angle, and no hidden motor is added to the drum. Rope bending, turn-by-turn contact,
    knotting and strength are outside this test fixture model. Pre-stretch corresponds to the initial tension at rest after mounting.
    """
    from simulation_ready_cad_workflow.validation_pipeline.mechanism.pychrono_core import (
        load_pychrono_core,
    )

    ch = load_pychrono_core()
    g = model.system.GetGravitationalAcceleration()
    if abs(g.x) + abs(g.y) > 1e-9 or g.z >= 0:
        raise ValueError("This mounting fixture requires the original scene to have Z up and a non-zero downward gravity")
    if min(radius_m, mass_kg, stiffness_n_m) <= 0:
        raise ValueError("The winding radius, load mass and rope stiffness must be positive")
    if not math.isfinite(damping_ratio) or damping_ratio < 0:
        raise ValueError("Rope damping must dissipate energy; damping_ratio must not be negative")
    b = model.objects["bodies"]
    drum = b[drum_id]
    frame = b[frame_id]
    if not frame.IsFixed():
        raise ValueError("The current mounting fixture supports only an explicitly fixed reference test stand")
    # The mass of the cube counterweight is the value specified by the protocol; its size is determined from the nominal steel density and is not used for material strength conclusions.
    edge = (mass_kg / 7850.0) ** (1 / 3)
    load = ch.ChBody()
    load.SetName("benchmark_payload")
    load.SetMass(mass_kg)
    load.SetInertiaXX(ch.ChVector3d(*(mass_kg * edge * edge / 6,) * 3))
    load.SetPos(ch.ChVector3d(*initial_center))
    material = ch.ChContactMaterialNSC()
    material.SetFriction(0.3)
    box = ch.ChCollisionShapeBox(material, edge, edge, edge)
    load.AddCollisionShape(box)
    load.EnableCollision(True)
    model.system.Add(load)
    guide = ch.ChLinkLockPrismatic()
    guide.Initialize(
        load, frame, ch.ChFramed(load.GetPos(), ch.ChQuaterniond(1, 0, 0, 0))
    )
    model.system.Add(guide)
    angle = Signal(drum, "body_angle", reference=frame, axis=axis)
    speed = Signal(drum, "body_angular_speed", reference=frame, axis=axis)
    initial_angle = angle.read()
    height = float(load.GetPos().z)
    fixture = HangingCableLoad(load, angle, speed, radius_m, height)
    load_acc = load.AddAccumulator()
    drum_acc = drum.AddAccumulator()
    frame_acc = frame.AddAccumulator()
    preload = mass_kg * (-g.z) / stiffness_n_m
    damping = 2 * damping_ratio * math.sqrt(stiffness_n_m * mass_kg)
    old = model.before_step

    def apply_tension(tension):
        load.EmptyAccumulator(load_acc)
        drum.EmptyAccumulator(drum_acc)
        frame.EmptyAccumulator(frame_acc)
        force = ch.ChVector3d(0, 0, tension)
        direction = frame.GetRot().Rotate(ch.ChVector3d(*axis))
        direction = direction / direction.Length()
        load.AccumulateForce(load_acc, force, load.GetPos(), False)
        drum.AccumulateTorque(drum_acc, direction * (-radius_m * tension), False)
        # The fixed test frame carries the reaction force/torque of the guided transmission; it does not pretend to have computed the local bearing load of the rope actually wound on the drum.
        frame.AccumulateForce(frame_acc, -force, load.GetPos(), False)
        frame.AccumulateTorque(frame_acc, direction * (radius_m * tension), False)
        fixture.tension_n = tension

    def before(t, dt):
        if old:
            old(t, dt)
        extension = (
            preload
            + radius_m * (angle.read() - initial_angle)
            + height
            - load.GetPos().z
        )
        rate = radius_m * speed.read() - load.GetPosDt().z
        tension = (
            max(0.0, stiffness_n_m * extension + damping * rate)
            if extension > 0
            else 0.0
        )
        apply_tension(tension)

    model.before_step = before
    apply_tension(stiffness_n_m * preload)
    # Copy the dictionary exposed to the recorder; do not modify the machine rigid body/accumulator lists in the closure of the original loader.
    model.objects["bodies"] = {**b, "benchmark_payload": load}
    model.objects["fixture_declarations"] = [
        dict(
            kind="hanging_mass_with_finite_tension_only_cable",
            mass_kg=mass_kg,
            cube_edge_m=edge,
            radius_m=radius_m,
            stiffness_n_m=stiffness_n_m,
            damping_ns_m=damping,
            preload_extension_m=preload,
            source_drum_id=drum_id,
            source_unchanged=True,
            guide="ideal vertical prismatic guide on fixed benchmark frame",
            reaction_model="generalized cable reaction carried by fixed frame; not local drum-bearing rope-force fidelity",
            scope="external test fixture; no rope-strand/contact/strength certification",
        )
    ]
    model.keepalive = (model.keepalive, load, guide, box, material, fixture)
    model.scope += "; external guided benchmark mass with finite tension-only generalized cable; fixed frame takes reaction; original winch source unchanged; no free-swing/rope-strand/drum-bearing-force or load-rating certification"
    return fixture


def prepared_with_source_fixture_joint(
    prepared_path, original_scene_path, joint_id, *, purpose
):
    """Restore the environment prismatic joint explicitly declared by the original source; do not pass it off as a solid CAD guide rail.

    The caller must first independently confirm that this joint belongs to the test environment anti-sway/guide, and state its source clearly in purpose.
    The geometry preparation view removes only this environment joint; the solid connection checks of the formal scene/compile are unchanged.
    Here only the original axis, initial state and damping are restored; the existing build_native still creates and advances them afterwards.
    """
    import copy
    import json
    from pathlib import Path
    from simulation_ready_cad_workflow.validation_pipeline.slim_harness.contracts import (
        load_model_scene,
    )

    if not isinstance(purpose, str) or not purpose.strip():
        raise ValueError("The purpose and evidence of the original source environment constraint must be stated; a failing machine joint cannot be automatically treated as environment")
    prepared_file = Path(prepared_path).resolve(strict=True)
    original_file = Path(original_scene_path).resolve(strict=True)
    prepared = json.loads(prepared_file.read_text(encoding="utf-8"))
    original = load_model_scene(original_file)
    candidates = [x for x in original.get("joints", []) if x["id"] == joint_id]
    if len(candidates) != 1:
        raise ValueError("The original scene must declare the specified environment joint uniquely")
    source_spec = candidates[0]
    if source_spec["type"] != "prismatic":
        raise ValueError("This interface restores only the explicitly specified source environment prismatic; it does not take over the machine bearings")
    if any(x["id"] == joint_id for x in prepared.get("joints", [])):
        raise ValueError("The preparation view still contains this joint; the environment constraint must not be added again")
    records = {x["id"]: x for x in prepared["bodies"]}
    if any(source_spec["body_" + side] not in records for side in ("a", "b")):
        raise ValueError("The real rigid body referenced by the original environment joint is not in prepared")
    scale = 0.001 if original["units"] == "mm" else 1.0
    spec = copy.deepcopy(source_spec)
    spec["anchor"] = [float(x) * scale for x in source_spec["anchor"]]
    length = math.sqrt(sum(float(x) ** 2 for x in source_spec["axis"]))
    spec["axis"] = [float(x) / length for x in source_spec["axis"]]
    for side in ("a", "b"):
        region = spec["region_" + side]
        position = records[spec["body_" + side]]["position_m"]
        region["points"] = [
            [float(x) * scale - float(position[k]) for k, x in enumerate(point)]
            for point in source_spec["region_" + side]["points"]
        ]
        region["radius"] = float(source_spec["region_" + side]["radius"]) * scale
    # The original ideal environment joint has no detachable CAD connection zone, so the runner must not automatically delete the joint according to material spacing.
    spec["source_declared_exact"] = True
    prepared.setdefault("joints", []).append(spec)
    record = {
        "original_scene_path": str(original_file),
        "prepared_geometry_view": str(prepared_file),
        "joint_id": joint_id,
        "purpose": purpose,
        "original_spec": copy.deepcopy(source_spec),
        "restored_spec": copy.deepcopy(spec),
        "added_marker": {"source_declared_exact": True},
        "scope": "original declared ideal environment guide restored; no CAD guide or physical retention evidence; original source file unchanged",
    }
    prepared.setdefault("cad_loader", {}).setdefault(
        "source_fixture_joints", []
    ).append(record)
    return prepared
