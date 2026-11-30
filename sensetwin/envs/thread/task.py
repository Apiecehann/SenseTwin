"""Thread cycle contract (docs/02-tasks §15)."""

from sensetwin.envs.interfaces import Task
from sensetwin.envs.workbench_common import Conditions, workbench_spec


class ThreadCycleTask(Task):
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = workbench_spec(
            cfg,
            state_dim=34,
            state_terms=("scene_state",),
            success_kind="thread_cycle",
            objects=("leg_0", "tabletop"),
            extra={
                "connection": "mesh contact only; no weld",
                "lead_m": 0.002,
                "forward_turn_rad": cfg.forward_turn,
                "minimum_advance_m": cfg.minimum_advance,
                "released_retention_s": cfg.retained_hold_s,
                "lead_tolerance_m": cfg.lead_tolerance,
                "entry_height_m": cfg.thread_entry_z,
                "fixture": "supported dynamic tabletop; one original stud and one original leg",
            },
        )

    def success_check(self, state):
        v = state.task_values
        return Conditions(
            {
                "lead": abs(v.get("engagement_lead_error", float("inf")))
                < self.cfg.lead_tolerance,
                "retained": bool(v.get("retained", False)),
                "removed": v.get("relative_height", 0) > 0.08,
                "reversed": v.get("turn", float("inf")) < v.get("entry_turn", 0) + 0.3,
                "settled": sum(x * x for x in state.target_lin_vel) < 0.02**2,
            }
        )
