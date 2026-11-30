"""Recorded rigid-motion contract."""

from sensetwin.envs.interfaces import Task
from sensetwin.envs.workbench_common import workbench_spec, Conditions
from sensetwin.envs.audio_motion.mdp import FIELDS
from sensetwin.envs.audio_motion.acceptance import motion_conditions


class MotionTask(Task):
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = workbench_spec(
            cfg,
            state_dim=37,
            state_terms=("scene_state",),
            success_kind=f"audio_{cfg.interaction}",
            objects=("specimen", "support"),
            extra={
                "interaction": cfg.interaction,
                "audio_generation": False,
                "state_fields": {
                    "specimen_rigid_state": [0, 13],
                    "support_rigid_state": [13, 26],
                    "jaw_load_n": [26, 28],
                    **{n: [28 + i, 29 + i] for i, n in enumerate(FIELDS)},
                    "normal_load_n": [36, 37],
                },
            },
        )

    def success_check(self, state):
        v = dict(state.task_values)
        v.update(
            height_m=state.target_pos[2],
            y_m=state.target_pos[1],
            speed_m_s=sum(x * x for x in state.target_lin_vel) ** 0.5,
        )
        v["rolling_ratio"] = (
            0.03 * v.get("rotation_rad", 0) / max(v.get("surface_path_m", 0), 1e-6)
        )
        return Conditions(motion_conditions(self.cfg.interaction, v))
