"""Map the unified operation intent to real manual inputs; do not add mechanical joints or output drives."""

import math
from .native import Actuator
from simulation_ready_cad_workflow.validation_pipeline.mechanism.pychrono_core import (
    load_pychrono_core,
)


class PointForceTorquePort(Actuator):
    """Apply force at the actual handle point and provide the angular coordinate/torque interface to the template.

    point_local is the material point in the moving body COM frame; axis_point_reference is the axis center in the reference body COM frame.
    axis is expressed in the reference frame; direction_mode=tangent automatically takes the current tangent, while world/reference uses
    the given force_direction. Each step converts with the real lever arm; a fixed design radius cannot replace the current position.
    This is an external human force and does not automatically apply a reaction force to the reference body. max_force_n is the upper limit of normal hand force; a singular lever arm raises an error.
    """

    def __init__(
        self,
        obj,
        reference,
        *,
        point_local,
        axis_point_reference,
        axis=(0, 0, 1),
        direction_mode="tangent",
        force_direction=None,
        max_force_n,
    ):
        super().__init__(
            obj, "body_torque", reference=reference, axis=tuple(axis), react_on_reference=False
        )
        if direction_mode not in ("tangent", "world", "reference"):
            raise ValueError("unknown hand-force direction mode")
        if not math.isfinite(max_force_n) or max_force_n <= 0:
            raise ValueError("hand-force upper limit must be positive and finite")
        self.material_point = tuple(point_local)
        self.axis_point = tuple(axis_point_reference)
        self.direction_mode = direction_mode
        self.force_direction = force_direction
        self.max_force_n = max_force_n
        self._force_accumulator = None
        self.actual_force_n = 0.0
        self.actual_moment_arm_m = 0.0

    def _geometry(self):
        c = load_pychrono_core()
        point = self.obj.TransformPointLocalToParent(c.ChVector3d(*self.material_point))
        center = self.reference.TransformPointLocalToParent(c.ChVector3d(*self.axis_point))
        axis = self.reference.GetRot().Rotate(c.ChVector3d(*self.axis))
        axis = axis / axis.Length()
        r = point - center
        if self.direction_mode == "tangent":
            direction = axis.Cross(r)
        else:
            if self.force_direction is None:
                raise ValueError("fixed-direction mode lacks force_direction")
            direction = c.ChVector3d(*self.force_direction)
            if self.direction_mode == "reference":
                direction = self.reference.GetRot().Rotate(direction)
        if direction.Length() <= 1e-12:
            raise ValueError("normal input point or direction has no usable rotational lever arm")
        direction = direction / direction.Length()
        lever = r.Cross(direction).Dot(axis)
        if abs(lever) <= 1e-12:
            raise ValueError("hand-force direction produces zero torque about the current axis; this input mapping cannot be completed")
        return point, direction, lever

    def add_input(self, effort):
        if not math.isfinite(effort):
            raise ValueError("manual torque is not finite")
        point, direction, lever = self._geometry()
        force = max(-self.max_force_n, min(self.max_force_n, effort / lever))
        if self._force_accumulator is None:
            self._force_accumulator = self.obj.AddAccumulator()
        self.obj.AccumulateForce(self._force_accumulator, direction * force, point, False)
        self.actual_force_n = force
        self.actual_moment_arm_m = lever
        self._last_input += force * lever

    def clear_input(self):
        if self._force_accumulator is not None:
            self.obj.EmptyAccumulator(self._force_accumulator)
        self._last_input = 0.0
        self.actual_force_n = 0.0
