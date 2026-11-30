"""Passive drawer reset (docs/02-tasks §15)."""

import torch
from sensetwin.envs.env import ManipulationTaskEnv
from sensetwin.envs.drawer.task import DrawerTask


class DrawerEnv(ManipulationTaskEnv):
    task_class = DrawerTask
    object_names = ("fixture",)
    object_slots = ("fixture", "fixture", "fixture")
    hydroelastic_bodies = ("panda_leftfinger", "panda_rightfinger", "tray")
    contact_dimension_bodies = hydroelastic_bodies

    def _allocate_task_state(self):
        super()._allocate_task_state()
        self.opened = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.invalid = torch.zeros_like(self.opened)
        self.open_ticks = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

    def _park_poses(self):
        return torch.tensor(((0.5, 0, 0.003),), device=self.device)

    def _resample_task(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.int64)
        q = torch.zeros((len(ids), 1), device=self.device)
        self.scene["drawer"].write_joint_state_to_sim(q, q, env_ids=ids)
        self._target_slot_torch[ids] = 0
        self._reference_slot_torch[ids] = 0
        self._reference_pos_torch[ids] = self.scene.env_origins[ids] + torch.tensor(
            (0.42, 0, 0.086), device=self.device
        )
        self._hold_torch[ids] = 0
        self._first_success_torch[ids] = -1
        self._step_count_torch[ids] = 0
        self.opened[ids] = False
        self.invalid[ids] = False
        self.open_ticks[ids] = 0
