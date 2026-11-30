"""Packing reset and active goal selection (docs/02-tasks §14)."""

import math

import torch

from sensetwin.robots.kinematics import quat_to_matrix
from sensetwin.envs.eggs.cfg import LID_JOINT
from sensetwin.envs.eggs.task import EggCartonTask
from sensetwin.envs.env import ManipulationTaskEnv


class EggCartonEnv(ManipulationTaskEnv):
    task_class = EggCartonTask
    object_names = ("egg_0", "egg_1", "egg_2")
    object_slots = object_names
    hydroelastic_bodies = ("Egg_", "E_body_5", "E_lid_25")
    contact_dimension_bodies = (
        "panda_leftfinger",
        "panda_rightfinger",
        "Egg_",
        "E_body_5",
        "E_lid_25",
    )

    def _allocate_task_state(self):
        super()._allocate_task_state()
        carton = self.scene["carton"]
        self.lid_joint_id = carton.find_joints([LID_JOINT])[0][0]
        self.carton_body_id = carton.find_bodies(["E_body_5"])[0][0]

    def _park_poses(self):
        return torch.tensor(
            [
                getattr(self.cfg.scene, name).init_state.pos
                for name in self.object_names
            ],
            device=self.device,
        )

    def select_egg(self, index, env_ids=None):
        if index not in range(3):
            raise ValueError("egg index must be 0, 1 or 2")
        ids = (
            torch.arange(self.num_envs, device=self.device)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self.device, dtype=torch.int64)
        )
        self._target_slot_torch[ids] = index
        x, y = self.cfg.cavity_centers[(1, 3, 0)[index]]
        local = torch.tensor((x, y, self.cfg.place_z_offset), device=self.device)
        pose = self.scene["carton"].data.body_link_pose_w.torch[
            ids, self.carton_body_id
        ]
        self._reference_pos_torch[ids] = pose[:, :3] + torch.einsum(
            "nij,j->ni", quat_to_matrix(pose[:, 3:]), local
        )

    def _resample_task(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.int64)
        for name in self.object_names:
            obj = self.scene[name]
            cfg = getattr(self.cfg.scene, name)
            pose = (
                torch.tensor(
                    (*cfg.init_state.pos, 0.0, 0.0, 0.0, 1.0), device=self.device
                )
                .expand(len(ids), -1)
                .clone()
            )
            pose[:, :3] += self.scene.env_origins[ids]
            obj.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
            obj.write_root_link_velocity_to_sim_index(
                root_velocity=torch.zeros((len(ids), 6), device=self.device),
                env_ids=ids,
            )
        carton = self.scene["carton"]
        joint = torch.full(
            (len(ids), 1), math.radians(self.cfg.lid_open_deg), device=self.device
        )
        carton.write_joint_state_to_sim(
            joint, torch.zeros_like(joint), joint_ids=[self.lid_joint_id], env_ids=ids
        )
        self._target_slot_torch[ids] = 0
        self._reference_slot_torch[ids] = 0
        self._hold_torch[ids] = 0
        self._first_success_torch[ids] = -1
        self._step_count_torch[ids] = 0
        self.select_egg(0, ids)
