"""Offline pushing acceptance (docs/02-tasks §15)."""

import math
from sensetwin.envs.interfaces import Task
from sensetwin.envs.workbench_common import Conditions, workbench_spec


class PushTask(Task):
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = workbench_spec(
            cfg,
            state_dim=18,
            state_terms=("scene_state",),
            success_kind="push_settled",
            objects=("block",),
            extra={
                "friction": cfg.friction,
                "goal_xy": cfg.goal_xy,
                "goal_tolerance": cfg.goal_tolerance,
                "yaw_tolerance_deg": cfg.yaw_tolerance_deg,
                "block_mass_kg": cfg.block_mass,
                "block_size_m": (0.06, 0.06, 0.04),
            },
        )

    def success_check(self, state):
        x, y, z, w = state.target_quat
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        values = state.task_values
        return Conditions(
            {
                "position": math.dist(state.target_pos[:2], state.reference_pos[:2])
                <= self.cfg.goal_tolerance,
                "orientation": abs(yaw) <= math.radians(self.cfg.yaw_tolerance_deg)
                and 1 - 2 * (x * x + y * y) > 0.98,
                "supported": abs(state.target_pos[2] - state.reference_pos[2]) < 0.003,
                "settled": math.sqrt(sum(v * v for v in state.target_lin_vel))
                < self.cfg.success_max_object_speed
                and values.get("angular_speed", float("inf")) < 0.1,
                "released": values.get("jaw_force", float("inf")) < 0.2,
                "not_lifted": values.get("invalid", True) == False,
            }
        )
