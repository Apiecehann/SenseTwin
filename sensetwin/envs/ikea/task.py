"""The four-leg assembly contract (docs/02-tasks §14)."""

from sensetwin.envs.interfaces import Task
from sensetwin.envs.workbench_common import Conditions, workbench_spec


class IkeaTableTask(Task):
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = workbench_spec(
            cfg,
            state_dim=74,
            state_terms=("scene_state",),
            success_kind="table_assembled",
            objects=("tabletop", *(f"leg_{i}" for i in range(4))),
            extra={
                "stud_slots": cfg.stud_slots,
                "seat_z": cfg.seat_z,
                "minimum_thread_turn": cfg.minimum_thread_turn,
                "align_xy": cfg.align_xy,
                "align_axis_deg": cfg.align_axis_deg,
                "connection": "weld after measured seating",
            },
        )

    def success_check(self, state):
        v = state.task_values
        return Conditions(
            {
                "four_distinct_attachments": v.get("attached", 0) == 4,
                "four_seated_legs": v.get("seated", 0) == 4,
                "released": state.gripper_open_ratio >= 0.9,
                "settled": v.get("max_leg_speed", float("inf"))
                < self.cfg.success_max_object_speed,
            }
        )
