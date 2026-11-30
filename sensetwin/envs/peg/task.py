"""Round peg acceptance contract (docs/02-tasks §15)."""

import math
from sensetwin.envs.interfaces import Task
from sensetwin.envs.workbench_common import Conditions, workbench_spec


class PegTask(Task):
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = workbench_spec(
            cfg,
            state_dim=18,
            state_terms=("scene_state",),
            success_kind="peg_inserted",
            objects=("peg", "socket"),
            extra={
                name: getattr(cfg, name)
                for name in (
                    "hole_radius",
                    "peg_radius",
                    "peg_half_length",
                    "seat_z",
                    "depth_tolerance",
                    "align_xy",
                    "align_axis_deg",
                    "release_clearance",
                )
            },
        )

    def success_check(self, state):
        delta = [a - b for a, b in zip(state.target_pos, state.reference_pos)]
        x, y, z, w = state.target_quat
        up = 1 - 2 * (x * x + y * y)
        radial = math.hypot(*delta[:2])
        extent = (
            radial
            + self.cfg.peg_half_length * math.sqrt(max(0, 1 - up * up))
            + self.cfg.peg_radius
        )
        v = state.task_values
        return Conditions(
            {
                "aligned": radial < self.cfg.align_xy
                and up > math.cos(math.radians(self.cfg.align_axis_deg)),
                "seated": abs(delta[2] - self.cfg.seat_z) < self.cfg.depth_tolerance,
                "clear_walls": extent < self.cfg.hole_radius + 0.0002,
                "released": state.gripper_open_ratio >= 0.9
                and v.get("jaw_force", float("inf")) < 0.2,
                "withdrawn": v.get("tool_clearance", 0) > self.cfg.release_clearance,
                "settled": math.sqrt(sum(a * a for a in state.target_lin_vel))
                < self.cfg.success_max_object_speed
                and v.get("angular_speed", float("inf")) < 0.1,
            }
        )
