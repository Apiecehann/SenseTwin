"""Button cycle contract (docs/02-tasks §15)."""

from sensetwin.envs.interfaces import Task
from sensetwin.envs.workbench_common import Conditions, workbench_spec


class ButtonTask(Task):
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = workbench_spec(
            cfg,
            state_dim=9,
            state_terms=("scene_state",),
            success_kind="press_release",
            objects=("fixture",),
            extra={
                "spring_stiffness_N_m": 180,
                "spring_damping_Ns_m": 2,
                "travel_m": 0.02,
                "press_depth_m": cfg.press_depth,
                "press_hold_s": cfg.press_hold_s,
                "return_tolerance_m": cfg.return_tolerance,
                "mechanism": "passive spring; constant zero rest; fixed housing",
            },
        )

    def success_check(self, state):
        v = state.task_values
        return Conditions(
            {
                "pressed_and_held": bool(v.get("pressed", False)),
                "returned": abs(v.get("displacement", float("inf")))
                < self.cfg.return_tolerance,
                "settled": abs(v.get("joint_speed", float("inf")))
                < self.cfg.success_max_object_speed,
                "released": v.get("jaw_force", float("inf")) < 0.2,
                "within_travel": not v.get("invalid", True),
            }
        )
