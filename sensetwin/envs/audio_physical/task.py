"""Robot interaction specification and offline checks (docs/02-tasks §17)."""

from sensetwin.envs.interfaces import Task
from sensetwin.envs.workbench_common import Conditions, workbench_spec


class AudioPhysicalTask(Task):
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = workbench_spec(
            cfg,
            state_dim=28,
            state_terms=("scene_state",),
            success_kind=f"audio_{cfg.interaction}",
            objects=("specimen", "support"),
            extra={
                "interaction": cfg.interaction,
                "actuation": "robot_joint_actions",
                "audio_generation": False,
                "surface_friction": cfg.surface_friction,
                "contact_channel": "solved pair normal load in N at control rate",
                "state_fields": {
                    "specimen_pose": [0, 7],
                    "specimen_velocity": [7, 13],
                    "support_pose": [13, 20],
                    "jaw_force": [20, 22],
                    "lifted": [22, 23],
                    "impacts": [23, 24],
                    "slide_distance": [24, 25],
                    "contact": [25, 26],
                    "invalid": [26, 27],
                    "normal_force_n": [27, 28],
                },
            },
        )

    def success_check(self, state):
        values = state.task_values
        conditions = {
            "lifted": bool(values.get("lifted", False)),
            "valid": values.get("invalid", True) is False,
        }
        if self.cfg.interaction == "place":
            conditions.update(
                contact=bool(values.get("contact", False)),
                impact=values.get("impacts", 0) > 0,
                settled=sum(v * v for v in state.target_lin_vel) ** 0.5
                < self.cfg.success_max_object_speed,
                angular_settled=values.get("angular_speed", float("inf")) < 0.15,
                released=values.get("jaw_force", float("inf")) < 0.2,
                withdrawn=values.get("tool_clearance", 0) > 0.13,
            )
        else:
            conditions["interaction"] = (
                values.get("impacts", 0) >= self.cfg.required_impacts
                if self.cfg.interaction == "tap"
                else values.get("slide_distance", 0) >= self.cfg.minimum_slide
            )
            conditions["withdrawn"] = values.get("gap", 0) > self.cfg.withdrawal_height
        return Conditions(conditions)
