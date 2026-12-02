"""Robot interaction resets and measured history (docs/02-tasks §17)."""

import torch

from sensetwin.robots.kinematics import finger_tool_point
from sensetwin.envs.env import ManipulationTaskEnv
from sensetwin.envs.audio_physical.task import AudioPhysicalTask


class AudioPhysicalEnv(ManipulationTaskEnv):
    task_class = AudioPhysicalTask
    object_names = ("specimen", "support")
    object_slots = ("specimen", "support", "support")
    hydroelastic_bodies = ("panda_leftfinger", "panda_rightfinger", "AudioSpecimen")
    contact_dimension_bodies = hydroelastic_bodies

    def _allocate_task_state(self):
        super()._allocate_task_state()
        from sensetwin.sim.backends.newton_pair_force import PairNormalForce

        self.pair_force = PairNormalForce(
            self.sim.physics_manager,
            ("AudioSpecimen",),
            ("AudioSupport", "AudioRidge"),
            self.num_envs,
            self.device,
        )
        self.normal_force = torch.zeros(self.num_envs, device=self.device)
        self.release_tool = finger_tool_point(
            self.scene["robot"], self.robot_profile.finger_bodies
        )
        for name in ("lifted", "separated", "contact", "invalid"):
            setattr(
                self,
                name,
                torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            )
        self.impacts = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self.slide_distance = torch.zeros(self.num_envs, device=self.device)
        self.previous_relative = torch.zeros((self.num_envs, 3), device=self.device)

    def _park_poses(self):
        return torch.tensor(
            (self.cfg.scene.specimen.init_state.pos, self.cfg.scene.support.init_state.pos), device=self.device
        )

    def _resample_task(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.int64)
        positions = self._park_poses().expand(len(ids), -1, -1).clone()
        positions[:, 0, :2] += (
            torch.rand((len(ids), 2), device=self.device) - 0.5
        ) * 0.01
        self._write_object_poses(positions, ids)
        self._target_slot_torch[ids] = 0
        self._reference_slot_torch[ids] = 1
        self._reference_pos_torch[ids] = self.scene.env_origins[ids] + positions[:, 1]
        self._reference_pos_torch[ids, 2] += self.cfg.place_z_offset
        self._side_sign_torch[ids] = 0
        self._hold_torch[ids] = 0
        self._first_success_torch[ids] = -1
        self._step_count_torch[ids] = 0
        for name in ("lifted", "separated", "contact", "invalid"):
            getattr(self, name)[ids] = False
        self.impacts[ids] = 0
        self.slide_distance[ids] = 0
        self.normal_force[ids] = 0
        self.previous_relative[ids] = positions[:, 0] - positions[:, 1]
