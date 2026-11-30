"""Drawer cycle contract (docs/02-tasks §15)."""

from sensetwin.envs.interfaces import Task
from sensetwin.envs.workbench_common import Conditions, workbench_spec


class DrawerTask(Task):
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = workbench_spec(
            cfg,
            state_dim=8,
            state_terms=("scene_state",),
            success_kind="drawer_cycle",
            objects=("fixture",),
            extra={
                "fixture_origin_m": cfg.scene.drawer.init_state.pos,
                "travel_m": 0.12,
                "open_distance_m": cfg.open_distance,
                "closed_tolerance_m": cfg.closed_tolerance,
                "mechanism": "passive prismatic guide; damping 4 N s/m; fixed cabinet",
            },
        )

    def success_check(self, state):
        v = state.task_values
        return Conditions(
            {
                "opened": bool(v.get("opened", False)),
                "closed": abs(v.get("displacement", float("inf")))
                < self.cfg.closed_tolerance,
                "settled": abs(v.get("joint_speed", float("inf")))
                < self.cfg.success_max_object_speed,
                "released": state.gripper_open_ratio >= 0.9
                and v.get("jaw_force", float("inf")) < 0.2,
                "within_travel": not v.get("invalid", True),
            }
        )
