# Common executor: all designs share this one copy, so the judge does not need to rewrite it.
# Reading order: first NativeModel (what the adapter hands over), then Operation (how to operate),
# and last run (how each step runs). main is the command-line entry.
# It is responsible for actually advancing and recording; currently it only does trial runs and does not give a PASS for the complete Benchmark.
"""Experimental common PyChrono runner. Adapters bind source objects and laws.

No benchmark PASS is issued. Fixed protocol, stepping and native observations
belong here; model-specific force updates remain in reviewed source adapters.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
import argparse
import csv
import importlib.util
import json
import math
import sys
import time


def canonical_time(value):
    """Unify the protocol times to picosecond precision, only to eliminate floating-point differences from accumulating 0.3; it is not a physical pass tolerance."""
    if isinstance(value, (int, float)) and math.isfinite(value):
        return round(value, 12)
    return value


# Import the original project/adapter by file path and return the module, after which its classes and functions can be called.
# Note: importing executes the top-level code of the file; the source file should put code that runs its own tests inside a main guard.
def load_source_module(path):
    path = Path(path).resolve(strict=True)  # The file must exist; convert to an absolute path
    sys.path.insert(0, str(path.parent))  # Let the original project find dependencies next to it such as mechanism.py
    name = f"source_{path.stem}_{len(sys.modules)}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)  # Actually performs the import; does not automatically call its main()
    return module


@dataclass
class Signal:
    # An observation channel: specifies which kind of quantity to read from which native physical object.
    # dataclass The initializer is auto-generated, so one can write Signal(some axis, 'shaft_angle'). 
    obj: Any  # PyChrono An object, not a part name string
    kind: str  # Angle/position/velocity; the reading method is chosen by read() below
    sign: float = 1.0  # Only flipping the direction is allowed; motion must not be amplified to make the machine look qualified
    reference: Any = None  # Optional native reference rigid body; it is not fixed by default
    axis: tuple = (0.0, 0.0, 1.0)
    _last_angle: float | None = field(default=None, init=False)
    _unwrapped: float = field(default=0.0, init=False)

    def read(self):
        # Read from the real object in the solver; the judge does not provide a pass result computed by itself.
        if self.kind in ("shaft_angle", "shaft_position"):
            # GetPos() of the native ChShaft is a generalized coordinate: usually rad;
            # legacy weight components use it as a displacement coordinate, in which case the dimension is defined by the original model as m.
            value = self.obj.GetPos()
        elif self.kind == "shaft_speed":
            value = self.obj.GetPosDt()  # Time derivative of the corresponding coordinate
        elif self.kind == "source_scalar":
            # A few special observation hooks; they must read approved source state and must not return an expected motion or a pass label.
            value = self.obj()
        elif self.kind in ("body_position", "body_speed"):
            vector = (
                self.obj.GetPos()
                if self.kind == "body_position"
                else self.obj.GetPosDt()
            )
            if self.reference is not None:
                if self.kind == "body_position":
                    vector = vector - self.reference.GetPos()
                else:
                    offset = self.obj.GetPos() - self.reference.GetPos()
                    vector = (
                        vector
                        - self.reference.GetPosDt()
                        - self.reference.GetAngVelParent().Cross(offset)
                    )
                vector = self.reference.GetRot().RotateBack(vector)
            n = math.sqrt(sum(x * x for x in self.axis))
            value = (
                sum(x * y for x, y in zip((vector.x, vector.y, vector.z), self.axis))
                / n
            )
        elif self.kind in ("body_angle", "body_angular_speed"):
            n = math.sqrt(sum(x * x for x in self.axis))
            axis = tuple(x / n for x in self.axis)
            if self.kind == "body_angular_speed":
                vector = self.obj.GetAngVelParent()
                if self.reference is not None:
                    vector = self.reference.GetRot().RotateBack(
                        vector - self.reference.GetAngVelParent()
                    )
                value = sum(x * y for x, y in zip((vector.x, vector.y, vector.z), axis))
            else:
                q = self.obj.GetRot()
                if self.reference is not None:
                    q = self.reference.GetRot().GetConjugate() * q
                # Continuous twist angle of a fixed-axis motion; not a general 3D pose error.
                raw = 2 * math.atan2(
                    q.e1 * axis[0] + q.e2 * axis[1] + q.e3 * axis[2], q.e0
                )
                if self._last_angle is None:
                    self._unwrapped = raw
                else:
                    self._unwrapped += (raw - self._last_angle + math.pi) % (
                        2 * math.pi
                    ) - math.pi
                self._last_angle = raw
                value = self._unwrapped
        else:
            raise ValueError(f"Unsupported signal kind: {self.kind}")
        if self.sign not in (-1, 1):
            raise ValueError(
                "Signal sign must be +1 or -1; arbitrary rescaling is not allowed"
            )
        value = float(value) * self.sign
        if not math.isfinite(value):  # NaN/Infinity means the numerical result cannot be used normally
            raise RuntimeError("Nonfinite native signal")
        return value


@dataclass
class Actuator:
    # A force application entry: source axis load, rigid body force or rigid body torque; the output motion is not forced.
    obj: Any  # The native axis or rigid body being normally operated
    kind: str  # shaft / body_force / body_torque
    reference: Any = None
    axis: tuple = (0.0, 0.0, 1.0)
    point_local: tuple = (0.0, 0.0, 0.0)
    coordinate_offset: float = 0.0  # When the source joint is zero in the assembled state, explicitly subtract this recorded initial value
    react_on_reference: bool = (
        True  # True for internal paired operation; when external human force is measured only with a reference frame, it is False
    )
    # Remember how much force the common executor applied in the previous cycle; init=False means the judge does not fill in this runtime state.
    _last_input: float = field(default=0.0, init=False)
    _accumulator: Any = field(default=None, init=False)
    _reaction_accumulator: Any = field(default=None, init=False)
    _position_signal: Any = field(default=None, init=False)

    def coordinate(self):
        # The controller needs the current actual position to judge how far from the target it is and whether the end of travel has been reached.
        if self.kind == "body_force":
            from simulation_ready_cad_workflow.validation_pipeline.mechanism.pychrono_core import (
                load_pychrono_core,
            )

            c = load_pychrono_core()
            point = self.obj.TransformPointLocalToParent(
                c.ChVector3d(*self.point_local)
            )
            if self.reference is not None:
                point = self.reference.TransformPointParentToLocal(point)
            norm = math.sqrt(sum(x * x for x in self.axis))
            return (
                sum(x * y for x, y in zip((point.x, point.y, point.z), self.axis))
                / norm
                - self.coordinate_offset
            )
        if self.kind == "body_torque":
            if self._position_signal is None:
                self._position_signal = Signal(
                    self.obj,
                    "body_position" if self.kind == "body_force" else "body_angle",
                    reference=self.reference,
                    axis=self.axis,
                )
            return self._position_signal.read() - self.coordinate_offset
        if self.kind != "shaft":
            raise ValueError(f"Unsupported actuator: {self.kind}")
        return float(self.obj.GetPos())

    def speed(self):
        if self.kind == "body_force":
            from simulation_ready_cad_workflow.validation_pipeline.mechanism.pychrono_core import (
                load_pychrono_core,
            )

            c = load_pychrono_core()
            point = self.obj.TransformPointLocalToParent(
                c.ChVector3d(*self.point_local)
            )
            velocity = self.obj.GetPosDt() + self.obj.GetAngVelParent().Cross(
                point - self.obj.GetPos()
            )
            if self.reference is not None:
                velocity -= (
                    self.reference.GetPosDt()
                    + self.reference.GetAngVelParent().Cross(
                        point - self.reference.GetPos()
                    )
                )
                velocity = self.reference.GetRot().RotateBack(velocity)
            norm = math.sqrt(sum(x * x for x in self.axis))
            return (
                sum(
                    x * y
                    for x, y in zip((velocity.x, velocity.y, velocity.z), self.axis)
                )
                / norm
            )
        if self.kind == "body_torque":
            return Signal(
                self.obj,
                "body_speed" if self.kind == "body_force" else "body_angular_speed",
                reference=self.reference,
                axis=self.axis,
            ).read()
        return float(self.obj.GetPosDt())

    def clear_input(self):
        # Only withdraw the manual input that we added in the previous cycle, and keep the load of the original model itself.
        # The original project will recompute internal forces afterwards; the spring motor force and gravity must not be cleared along with it.
        if self.kind in ("body_force", "body_torque"):
            if self._accumulator is not None:
                self.obj.EmptyAccumulator(self._accumulator)
            if self._reaction_accumulator is not None:
                self.reference.EmptyAccumulator(self._reaction_accumulator)
        else:
            self.obj.SetAppliedLoad(float(self.obj.GetAppliedLoad()) - self._last_input)
        self._last_input = 0.0

    def add_input(self, effort):
        if not math.isfinite(effort):
            raise ValueError("Nonfinite input effort")
        # Superimpose this cycle manual input on the existing internal loads instead of overwriting the original model loads.
        if self.kind in ("body_force", "body_torque"):
            from simulation_ready_cad_workflow.validation_pipeline.mechanism.pychrono_core import (
                load_pychrono_core,
            )

            ch = load_pychrono_core()
            if self._accumulator is None:
                self._accumulator = self.obj.AddAccumulator()
            axis = ch.ChVector3d(*self.axis)
            axis = axis / axis.Length()
            if self.reference is not None:
                axis = self.reference.GetRot().Rotate(axis)
            vector = axis * effort
            if self.kind == "body_torque":
                self.obj.AccumulateTorque(self._accumulator, vector, False)
            else:
                point = self.obj.TransformPointLocalToParent(
                    ch.ChVector3d(*self.point_local)
                )
                self.obj.AccumulateForce(self._accumulator, vector, point, False)
            if self.reference is not None and self.react_on_reference:
                if self._reaction_accumulator is None:
                    self._reaction_accumulator = self.reference.AddAccumulator()
                if self.kind == "body_torque":
                    self.reference.AccumulateTorque(
                        self._reaction_accumulator, -vector, False
                    )
                else:
                    self.reference.AccumulateForce(
                        self._reaction_accumulator, -vector, point, False
                    )
        else:
            self.obj.SetAppliedLoad(float(self.obj.GetAppliedLoad()) + effort)
        self._last_input += effort


@dataclass
class Operation:
    # One finite operation: whom to apply force to, when to start/end, how to control, and how large the force is.
    # For a rotary axis: position rad, velocity rad/s, torque N m; time is all in seconds.
    actuator: str  # Corresponds to a key in NativeModel.actuators, such as going_wind
    start_s: float  # Start time, inclusive of that time
    end_s: float  # End time; no input is applied from that time on
    mode: str  # effort=torque gives a torque, speed = track speed, position = track position
    value: float  # Torque/target speed/target position of the corresponding mode
    max_effort: float  # Force upper limit: even if the target is not reached, force is not increased without bound
    gain: float = 0.0  # The deviation multiplied by this coefficient gives the correction force
    damping: float = 0.0  # Velocity damping: the greater the velocity, the more force is subtracted
    min_effort: float | None = None  # None Positive and negative symmetric is allowed; 0 means force is applied in one direction only
    stop_at: float | None = None  # Optional end of travel; once reached, this operation is not started again
    stop_direction: int = 1  # +1 means stop on reaching the upper limit, -1 means stop on reaching the lower limit
    bias_effort: float = 0.0  # Feedforward force of the source normal operation; together with the feedback it is bounded by the same total upper limit

    def __post_init__(self):
        self.start_s = canonical_time(self.start_s)
        self.end_s = canonical_time(self.end_s)

    def validate(self):
        # Check the operation parameters before starting simulation: no empty values, infinities, reversed time windows, etc.
        values = [
            self.start_s,
            self.end_s,
            self.value,
            self.max_effort,
            self.gain,
            self.damping,
            self.bias_effort,
        ]
        values += [v for v in (self.min_effort, self.stop_at) if v is not None]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            raise ValueError("Operation values must be finite numbers")
        if not 0 <= self.start_s < self.end_s or self.max_effort <= 0:
            raise ValueError("Invalid operation interval or effort limit")
        if self.mode not in ("effort", "speed", "position", "resistance"):
            raise ValueError("Unsupported operation mode")
        if self.bias_effort and self.mode not in ("speed", "position"):
            raise ValueError(
                "Feedforward belongs to a bounded speed/position operation"
            )
        if self.gain < 0 or self.damping < 0 or self.stop_direction not in (-1, 1):
            raise ValueError("Invalid controller or stop direction")
        if (
            self.min_effort is not None
            and not -self.max_effort <= self.min_effort <= self.max_effort
        ):
            raise ValueError("min_effort outside effort limit")

    def effort(self, q, speed):
        # q, speed all come from the actual state of this step. Only the force to apply is computed here; position/velocity are not modified directly.
        if self.mode == "resistance":
            raw = -abs(self.value) * (1 if speed > 0 else -1 if speed < 0 else 0)
        elif self.mode == "effort":
            raw = self.value - self.damping * speed
        elif self.mode == "speed":
            raw = self.gain * (self.value - speed) - self.damping * speed
        else:
            raw = self.gain * (self.value - q) - self.damping * speed
        raw += self.bias_effort
        # Clamp the computed result within the allowed range; this is where the finite force is implemented.
        low = -self.max_effort if self.min_effort is None else self.min_effort
        return min(self.max_effort, max(low, raw))


@dataclass
class NativeModel:
    # The adapter only needs to return this object, and the common executor knows which operations to perform and what to measure.
    system: Any  # The native object fully built by the original project ChSystem
    signals: dict[str, Signal]  # Name -> observation channel; not a list of all machine parts
    actuators: dict[str, Actuator]  # Name -> manual operation entry
    before_step: Callable | None = None  # Before each solver step, update the internal forces of the original project; do not advance time
    after_step: Callable | None = None  # After each solver step, synchronize the cached state of the original project; do not advance time
    keepalive: Any = None  # Hold the original model to avoid its Python objects being released too early
    scope: str = ""  # Describes the simulation scope, for example only the timekeeping component
    initial_state: str = ""  # Describes the initial stored energy/preparation state, to avoid wrongly claiming a wind-up from zero
    commit_inputs: Callable | None = None  # Refresh the source force cache after all manual inputs are added; do not advance time
    task_evidence_gaps: dict[str, str] = field(
        default_factory=dict
    )  # Physical evidence missing from the original function; even with numerical values, the whole item must not be upgraded to pass
    # Multiple real contact/plucking events can be recorded per step; a scalar curve is not enough to preserve the identity of parts sounding simultaneously.
    observation_events: list[dict] = field(default_factory=list)
    _default_update_api: str | None = field(default=None, init=False)


def body_pose(body):
    pos, rot = body.GetPos(), body.GetRot()
    return {"position_m": [pos.x, pos.y, pos.z], "rotation_wxyz": [rot.e0, rot.e1, rot.e2, rot.e3]}


class MotionExtrema:
    """Maximum excursions from the initial pose, independent of replay frame rate."""

    def __init__(self, initial):
        self.initial = initial
        self.values = {name: dict(travel_m=0., angle_rad=0., drop_m=0., rise_m=0.) for name in initial}

    def observe(self, name, pose):
        start = self.initial[name]
        a, b = start["position_m"], pose["position_m"]
        q, r = start["rotation_wxyz"], pose["rotation_wxyz"]
        if not all(map(math.isfinite, (*a, *b, *q, *r))):
            raise ValueError("Nonfinite structural motion pose")
        # Opposite quaternions represent the same attitude.
        cosine = abs(sum(x*y for x, y in zip(q, r))) / (math.hypot(*q) * math.hypot(*r))
        row = self.values[name]
        row["travel_m"] = max(row["travel_m"], math.dist(a, b))
        row["angle_rad"] = max(row["angle_rad"], 2 * math.acos(min(1., cosine)))
        row["drop_m"] = max(row["drop_m"], a[2] - b[2])
        row["rise_m"] = max(row["rise_m"], b[2] - a[2])


def run(
    model,
    operations,
    *,
    duration_s,
    step_s,
    output,
    preparation_end_s=None,
    required_signals=(),
    sample_times=(),
    motion_bodies=(),
):
    duration_s = canonical_time(duration_s)
    sample_times = tuple(canonical_time(t) for t in sample_times)
    # 1. Check the required inputs and observations actually declared by this task, without hard-coding a particular machine.
    if not all(math.isfinite(x) and x > 0 for x in (duration_s, step_s)):
        raise ValueError("Positive finite duration/step required")
    if step_s > duration_s:
        raise ValueError("Step exceeds duration")
    for required in required_signals:
        if required not in model.signals:
            raise ValueError(f"Missing required observable: {required}")
    # An unbound second hand is only not recorded; no part is deleted from the original machine model.
    for op in operations:
        op.validate()
        if op.actuator not in model.actuators:
            raise ValueError(f"Missing actuator: {op.actuator}")
    for i, a in enumerate(operations):
        # The same entry cannot receive two conflicting operations at the same time; different entries can be operated in parallel.
        for b in operations[i + 1 :]:
            if a.actuator == b.actuator and max(a.start_s, b.start_s) < min(
                a.end_s, b.end_s
            ):
                raise ValueError(
                    "Overlapping commands on one actuator require a reviewed combined operation"
                )
    if abs(float(model.system.GetChTime())) > 1e-12:
        # The simulation clock starts from 0; this does not require the model stored energy to be 0, and the preload should be recorded in initial_state.
        raise ValueError("Expected a freshly constructed system at t=0")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)  # Use a new directory to avoid overwriting old trials
    from .passive_resistance import ResistanceLoads
    resistance = ResistanceLoads(model, operations)
    # By default the end time of the last preparation operation is regarded as the release of everything.
    prep_end = (
        max((op.end_s for op in operations), default=0.0)
        if preparation_end_s is None
        else preparation_end_s
    )
    # 2. Save this configuration first. protocol is an output record, not a new input format that users are required to fill in.
    protocol = {
        "duration_s": duration_s,
        "step_s": step_s,
        "preparation_end_s": prep_end,
        "operations": [vars(op) for op in operations],
        "scope": model.scope,
        "initial_state": model.initial_state,
        "functional_verdict": None,
        "input_columns": {
            "input.<port>": "requested generalized effort after operation limit",
            "input_actual.<port>": "Port effort after source mapping; implicit resistance uses the qualified accepted-state evaluation described in passive_resistance",
            "input_average_power.<port>": "For implicit resistance ports: accepted-state constitutive torque times step-average angular velocity",
        },
        "passive_resistance": resistance.contract,
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    started = time.perf_counter()  # Record the real elapsed time, as distinct from the seconds in the simulation
    initial = {name: signal.read() for name, signal in model.signals.items()}
    last = initial.copy()
    release_state = initial.copy() if prep_end == 0 else None  # Reading at the instant of release
    stopped, events = set(), []  # The numbers of stopped operations, and events such as stopping
    steps, now = 0, 0.0
    # A step must not cross an operation start/end time; the last step is shortened when necessary.
    boundaries = sorted(
        {
            duration_s,
            *[t for t in sample_times if 0 < t < duration_s],
            *[
                t
                for op in operations
                for t in (op.start_s, op.end_s)
                if 0 < t < duration_s
            ],
        }
    )
    status, error = "running", None
    # Native rigid body poses for review: saved every 20 ms and at trial boundaries, convenient for replay from the original CAD.
    # This is only sampled visual evidence and does not pose as a step-by-step audit of original BRep penetration.
    pose_bodies = getattr(model, "objects", {}).get("bodies", {})
    tracked = {name: pose_bodies[name] for name in motion_bodies}
    motion = MotionExtrema({name: body_pose(body) for name, body in tracked.items()}) if tracked else None
    pose_stream = (
        (output / "body_poses.jsonl").open("w", encoding="utf-8")
        if pose_bodies
        else None
    )
    pose_next = 0.0

    def record_poses(t):
        if pose_stream is None:
            return
        values = {name: body_pose(body) for name, body in pose_bodies.items()}
        sample = {"time_s": t, "bodies": values}
        # Preserve actual conditional support activity for the existing saved-pose
        # source audit. These are source-model observations, not inferred states.
        equivalent = getattr(model, "objects", {}).get("equivalent")
        if equivalent is not None:
            sample["equivalent_elasticity"] = equivalent.sample()
        pose_stream.write(json.dumps(sample) + "\n")
        pose_stream.flush()

    record_poses(0.0)
    pose_next = 0.02
    try:
        # 3. Create the trajectory table: actual time, phase, real observations, and the manual input of each entry.
        with (output / "motion.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "time_s",
                    "native_time_s",
                    "phase",
                    *model.signals,
                    *["input." + name for name in model.actuators],
                    *["input_actual." + name for name in model.actuators],
                    *["input_average_power." + name for name in resistance.loads],
                ]
            )
            writer.writerow(
                [
                    0.0,
                    0.0,
                    "initial",
                    *initial.values(),
                    *[0.0 for _ in model.actuators],
                    *[0.0 for _ in model.actuators],
                    *[0.0 for _ in resistance.loads],
                ]
            )
            while now < duration_s - 1e-12:
                # These very small time tolerances only handle floating-point rounding and are not pass tolerances for mechanical function.
                boundary = next(t for t in boundaries if t > now + 1e-12)
                dt = min(step_s, boundary - now)
                for actuator in model.actuators.values():
                    actuator.clear_input()
                resistance.clear()
                if model.before_step:
                    # The order matters: withdraw old manual input -> update internal forces -> add new manual input.
                    model.before_step(now, dt)
                if abs(float(model.system.GetChTime()) - now) > 1e-10:
                    raise RuntimeError(
                        "Source before_step advanced physics; common runner owns stepping"
                    )
                applied = {name: 0.0 for name in model.actuators}
                for index, op in enumerate(operations):
                    # Operations that have not reached their time, have already ended, or have reached the end of travel apply no more force.
                    if not op.start_s <= now < op.end_s - 1e-12 or index in stopped:
                        continue
                    actuator = model.actuators[op.actuator]
                    q, speed = actuator.coordinate(), actuator.speed()
                    if (
                        op.stop_at is not None
                        and op.stop_direction * (q - op.stop_at) >= 0
                    ):
                        # Remember that it has stopped this time; afterwards, even if the axis rebounds slightly, the operation is not restarted.
                        stopped.add(index)
                        events.append(
                            {
                                "time_s": now,
                                "event": "operation_travel_limit",
                                "operation": index,
                            }
                        )
                        continue
                    applied[op.actuator] = op.effort(q, speed)
                    if op.mode == "resistance" and op.actuator in resistance.loads:
                        resistance.prepare(op.actuator, op, dt)
                    else:
                        actuator.add_input(applied[op.actuator])
                # The native rigid body accumulator needs to be refreshed after all internal forces of the current step plus external operations are in place.
                # The source model can provide a dedicated commit hook; the final force cache must not be captured before adding the manual input.
                if model.commit_inputs:
                    model.commit_inputs(now, dt)
                elif any(
                    getattr(a, "kind", None) in ("body_force", "body_torque")
                    for a in model.actuators.values()
                ):
                    if model._default_update_api == "bool":
                        model.system.Update(True)
                    else:
                        try:
                            model.system.Update()
                            model._default_update_api = "default"
                        except TypeError as exc:
                            if "ChSystem_Update" not in str(exc):
                                raise
                            model.system.Update(True)
                            model._default_update_api = "bool"
                if abs(float(model.system.GetChTime()) - now) > 1e-10:
                    raise RuntimeError("Input commit advanced physics")
                result = model.system.DoStepDynamics(dt)
                # This is the only place in the whole common executor that advances physical time.
                # Verify that the solver indeed advanced dt; the program having run does not mean the physics computation succeeded.
                advanced = float(model.system.GetChTime())
                if (
                    result is False
                    or not math.isfinite(advanced)
                    or abs(advanced - now - dt) > max(1e-10, dt * 1e-6)
                ):
                    raise RuntimeError(
                        "Native solver failed to advance the requested step"
                    )
                resistance.accepted(model.actuators)
                actual_applied = {name: actuator._last_input for name, actuator in model.actuators.items()}
                if model.after_step:
                    model.after_step(advanced, dt)
                if abs(float(model.system.GetChTime()) - advanced) > 1e-10:
                    raise RuntimeError("Source after_step advanced physics")
                # After the real solve reaches the boundary, give the record the exact protocol boundary label;
                # native_time_s separately save the native floating-point time, without changing the physical state or the solver clock.
                now = boundary if abs(advanced - boundary) <= 1e-10 else advanced
                steps += 1
                last = {name: signal.read() for name, signal in model.signals.items()}
                if release_state is None and now >= prep_end - 1e-12:
                    release_state = last.copy()
                # Each row of input is the quantity applied in the small step just completed; the observation is the state after that step ends.
                writer.writerow(
                    [
                        now,
                        advanced,
                        "prepare" if now <= prep_end + 1e-12 else "released",
                        *last.values(),
                        *applied.values(),
                        *actual_applied.values(),
                        *resistance.power.values(),
                    ]
                )
                if motion is not None:
                    for name, body in tracked.items():
                        motion.observe(name, body_pose(body))
                if now >= pose_next - 1e-12 or now in boundaries:
                    record_poses(now)
                    while pose_next <= now + 1e-12:
                        pose_next += 0.02
                if steps % 100 == 0:
                    stream.flush()  # Write to disk periodically, so the completed part can be viewed even in a long run
            status = "completed"
    except Exception as exc:
        # Keep the failure reason and continue to raise the error to the caller; the exception must not be swallowed and treated as success.
        status, error = "execution_error", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if pose_stream is not None:
            pose_stream.close()
        # 4. On success or failure, withdraw the manual input of this executor and save the observations already completed.
        for actuator in model.actuators.values():
            actuator.clear_input()
        resistance.clear()
        report = {
            **protocol,
            "status": status,
            "error": error,
            "actual_time_s": now,
            "steps": steps,
            "wall_s": time.perf_counter() - started,
            "initial": initial,
            "final": last,
            "release_state": release_state,
            # Each channel takes the final value minus the release value separately; a velocity channel yields a velocity difference, not a displacement.
            "delta_after_release": (
                None
                if release_state is None
                else {name: last[name] - release_state[name] for name in last}
            ),
            "events": events,
            "observation_events": list(getattr(model, "observation_events", ())),
        }
        if motion is not None:
            report["motion_extrema"] = motion.values
        (output / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return report


def main():
    # Command-line entry: specify the adapter, the original project directory, the step size and the new output directory.
    # --observe Observe 5 seconds by default; --duration is only for explicitly specifying a shorter start-up prefix.
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", type=float, required=True)
    parser.add_argument(
        "--duration",
        type=float,
        help="Short startup prefix; does not replace the complete F01 trial",
    )
    parser.add_argument("--observe", type=float, default=5.0)
    args = parser.parse_args()
    # Allow the adapter to obtain the same common definitions with from common_runtime import ...
    sys.modules.setdefault("common_runtime", sys.modules[__name__])
    adapter = load_source_module(args.adapter)
    model = adapter.build(
        args.source, args.step
    )  # judge The integration part of: load the original model, bind the objects
    operations = adapter.preparation()  # judge The finite list of preparation operations to fill in
    prep_end = max((op.end_s for op in operations), default=0.0)
    duration = args.duration if args.duration is not None else prep_end + args.observe
    # From here on, follow the common flow uniformly; the judge no longer writes its own time loop or recording logic.
    result = run(
        model,
        operations,
        duration_s=duration,
        step_s=args.step,
        output=args.output,
        preparation_end_s=prep_end,
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("status", "actual_time_s", "steps", "wall_s", "scope")
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    # Started only when this file is executed directly; not started when imported by an adapter.
    main()
