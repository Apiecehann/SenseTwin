"""Hinge reset and specification."""

import torch
import hashlib
from pathlib import Path
from sensetwin.envs.drawer.env import DrawerEnv
from sensetwin.envs.interfaces import Task
from sensetwin.envs.workbench_common import workbench_spec, Conditions


class HingeTask(Task):
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = workbench_spec(
            cfg,
            state_dim=8,
            state_terms=("scene_state",),
            success_kind="audio_hinge",
            objects=("fixture",),
            extra={
                "mechanism": "passive revolute panel",
                "open_angle_rad": cfg.open_angle,
                "handle_offset_m": list(cfg.handle_offset),
                "hinge_asset_sha256": hashlib.sha256(
                    Path(cfg.scene.hinge.spawn.usd_path).read_bytes()
                ).hexdigest(),
                "audio_generation": False,
            },
        )

    def success_check(self, state):
        v = state.task_values
        return Conditions(
            {
                "opened": bool(v.get("opened", False)),
                "closed": abs(v.get("angle", float("inf"))) < self.cfg.closed_tolerance,
                "settled": abs(v.get("angular_speed", float("inf"))) < 0.04,
                "released": state.gripper_open_ratio > 0.85
                and v.get("jaw_force", float("inf")) < 0.2,
                "valid": not v.get("invalid", True),
            }
        )


class HingeEnv(DrawerEnv):
    task_class = HingeTask
    hydroelastic_bodies = ("panda_leftfinger", "panda_rightfinger", "panel")
    contact_dimension_bodies = hydroelastic_bodies

    def _resample_task(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        q = torch.zeros((len(ids), 1), device=self.device)
        self.scene["hinge"].write_joint_state_to_sim(q, q, env_ids=ids)
        self._target_slot_torch[ids] = 0
        self._reference_slot_torch[ids] = 0
        self._reference_pos_torch[ids] = self.scene.env_origins[ids] + torch.tensor(
            cfg_position(self.cfg), device=self.device
        )
        self._hold_torch[ids] = 0
        self._first_success_torch[ids] = -1
        self._step_count_torch[ids] = 0
        self.opened[ids] = False
        self.invalid[ids] = False
        self.open_ticks[ids] = 0


def cfg_position(cfg):
    return tuple(
        a + b for a, b in zip(cfg.scene.hinge.init_state.pos, cfg.handle_offset)
    )
