"""Tabletop peg reset (docs/02-tasks §15)."""

import torch
from sensetwin.envs.env import ManipulationTaskEnv
from sensetwin.envs.peg.task import PegTask


class PegEnv(ManipulationTaskEnv):
    task_class = PegTask
    object_names = ("peg", "socket")
    object_slots = ("peg", "socket", "socket")
    hydroelastic_bodies = ("panda_leftfinger", "panda_rightfinger", "Peg")
    contact_dimension_bodies = ("panda_leftfinger", "panda_rightfinger", "Peg")

    def _allocate_task_state(self):
        super()._allocate_task_state()
        from sensetwin.robots.kinematics import finger_tool_point

        self.release_tool = finger_tool_point(
            self.scene["robot"], self.robot_profile.finger_bodies
        )

    def _park_poses(self):
        return torch.tensor(((0.45, -0.15, 0.04), (0.5, 0.1, 0)), device=self.device)

    def _resample_task(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.int64)
        pose = (
            torch.tensor((0.45, -0.15, 0.04, 0, 0, 0, 1), device=self.device)
            .expand(len(ids), -1)
            .clone()
        )
        pose[:, :2] += (torch.rand((len(ids), 2), device=self.device) - 0.5) * 0.01
        pose[:, :3] += self.scene.env_origins[ids]
        peg = self.scene["peg"]
        peg.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
        peg.write_root_link_velocity_to_sim_index(
            root_velocity=torch.zeros((len(ids), 6), device=self.device), env_ids=ids
        )
        self._target_slot_torch[ids] = 0
        self._reference_slot_torch[ids] = 1
        self._reference_pos_torch[ids] = self.scene[
            "socket"
        ].data.root_link_pose_w.torch[ids, :3]
        self._reference_pos_torch[ids, 2] += self.cfg.place_z_offset
        self._hold_torch[ids] = 0
        self._first_success_torch[ids] = -1
        self._step_count_torch[ids] = 0
