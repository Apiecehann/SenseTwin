"""Seeded block resets (docs/02-tasks §15)."""

import torch
from sensetwin.envs.env import ManipulationTaskEnv
from sensetwin.envs.push.task import PushTask


class PushEnv(ManipulationTaskEnv):
    task_class = PushTask
    object_names = ("block",)
    object_slots = ("block", "block", "block")
    hydroelastic_bodies = ()
    contact_dimension_bodies = ("PushBlock",)

    def _allocate_task_state(self):
        super()._allocate_task_state()
        self.invalid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _park_poses(self):
        return torch.tensor(((0.48, -0.12, 0.02),), device=self.device)

    def _resample_task(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.int64)
        pose = (
            torch.tensor((0.48, -0.12, 0.02, 0, 0, 0, 1), device=self.device)
            .expand(len(ids), -1)
            .clone()
        )
        # A small longitudinal offset keeps the same painted goal across seeds.
        pose[:, 1] += (torch.rand(len(ids), device=self.device) - 0.5) * 0.03
        pose[:, :3] += self.scene.env_origins[ids]
        block = self.scene["block"]
        block.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
        block.write_root_link_velocity_to_sim_index(
            root_velocity=torch.zeros((len(ids), 6), device=self.device), env_ids=ids
        )
        self._target_slot_torch[ids] = 0
        self._reference_slot_torch[ids] = 0
        self._reference_pos_torch[ids] = self.scene.env_origins[ids] + torch.tensor(
            (*self.cfg.goal_xy, 0.02), device=self.device
        )
        self._hold_torch[ids] = 0
        self._first_success_torch[ids] = -1
        self._step_count_torch[ids] = 0
        self.invalid[ids] = False
