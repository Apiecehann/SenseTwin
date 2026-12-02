"""Measured rigid motion history and seeded reset."""

import torch
from sensetwin.envs.audio_physical.env import AudioPhysicalEnv
from sensetwin.envs.audio_motion.task import MotionTask
from sensetwin.sim.backends.newton_pair_force import PairNormalForce


class MotionEnv(AudioPhysicalEnv):
    task_class = MotionTask

    def _allocate_task_state(self):
        super()._allocate_task_state()
        self.pair_force = PairNormalForce(
            self.sim.physics_manager,
            ("AudioSpecimen",),
            ("AudioSupport", "/Table/"),
            self.num_envs,
            self.device,
        )
        self.robot_pair_force = PairNormalForce(
            self.sim.physics_manager,
            ("AudioSpecimen",),
            ("panda_leftfinger", "panda_rightfinger", "panda_hand"),
            self.num_envs,
            self.device,
        )
        self.motion = torch.zeros((self.num_envs, 8), device=self.device)
        self.prev_pose = torch.zeros((self.num_envs, 7), device=self.device)
        self.prev_vz = torch.zeros(self.num_envs, device=self.device)
        self.release_position = torch.zeros((self.num_envs, 3), device=self.device)
        self.initial_support = torch.zeros((self.num_envs, 3), device=self.device)
        self.was_falling = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

    def _park_poses(self):
        return torch.tensor(
            (
                self.cfg.scene.specimen.init_state.pos,
                self.cfg.scene.support.init_state.pos,
            ),
            device=self.device,
        )

    def _resample_task(self, env_ids):
        super()._resample_task(env_ids)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if self.cfg.interaction == "roll":
            pose = self.scene["specimen"].data.root_link_pose_w.torch[ids].clone()
            pose[:, :3] = self.scene.env_origins[ids] + torch.tensor(
                (0.5, -0.12, 0.04), device=self.device
            )
            self.scene["specimen"].write_root_link_pose_to_sim_index(
                root_pose=pose, env_ids=ids
            )
        if self.cfg.interaction == "roll_ramp":
            pose = self.scene["support"].data.root_link_pose_w.torch[ids].clone()
            pose[:, 3:] = torch.tensor(
                self.cfg.scene.support.init_state.rot, device=self.device
            )
            self.scene["support"].write_root_link_pose_to_sim_index(
                root_pose=pose, env_ids=ids
            )
        self.motion[ids] = 0
        self.prev_pose[ids] = self.scene["specimen"].data.root_link_pose_w.torch[ids]
        self.prev_vz[ids] = 0
        self.was_falling[ids] = False
        self.initial_support[ids] = self.scene["support"].data.root_link_pose_w.torch[
            ids, :3
        ]
        self.release_position[ids] = self.scene["specimen"].data.root_link_pose_w.torch[
            ids, :3
        ]
        if self.cfg.interaction in ("roll", "collide"):
            y = -0.015 if self.cfg.interaction == "roll" else 0.16
            self._reference_pos_torch[ids] = self.scene.env_origins[ids] + torch.tensor(
                (0.5, y, 0.04), device=self.device
            )
