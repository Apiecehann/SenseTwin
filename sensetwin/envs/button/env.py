"""Passive joint reset and milestones (docs/02-tasks §15)."""

import torch
from sensetwin.envs.env import ManipulationTaskEnv
from sensetwin.envs.button.task import ButtonTask


class ButtonEnv(ManipulationTaskEnv):
    task_class = ButtonTask
    object_names = ("fixture",)
    object_slots = ("fixture", "fixture", "fixture")
    hydroelastic_bodies = ()
    contact_dimension_bodies = ("Button",)

    def _allocate_task_state(self):
        super()._allocate_task_state()
        self.press_ticks = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.pressed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.invalid = torch.zeros_like(self.pressed)

    def _park_poses(self):
        return torch.tensor(((0.5, 0, 0.003),), device=self.device)

    def _resample_task(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.int64)
        button = self.scene["button"]
        q = torch.zeros((len(ids), 1), device=self.device)
        button.write_joint_state_to_sim(q, q, env_ids=ids)
        button.set_joint_position_target(q, env_ids=ids)
        self._target_slot_torch[ids] = 0
        self._reference_slot_torch[ids] = 0
        self._reference_pos_torch[ids] = self.scene.env_origins[ids] + torch.tensor(
            (0.5, 0, 0.09), device=self.device
        )
        self._hold_torch[ids] = 0
        self._first_success_torch[ids] = -1
        self._step_count_torch[ids] = 0
        self.press_ticks[ids] = 0
        self.pressed[ids] = False
        self.invalid[ids] = False
