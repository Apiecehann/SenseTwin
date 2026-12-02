"""A physical bulb and a fixed threaded socket (docs/02-tasks §14)."""

from contextlib import ExitStack

import torch

from sensetwin.sim.backends.newton_contact_substeps import refresh_contacts_per_substep

from sensetwin.envs.bulb.task import BulbTask
from sensetwin.envs.env import ManipulationTaskEnv


class BulbEnv(ManipulationTaskEnv):
    task_class = BulbTask
    object_names = ("bulb", "socket")
    object_slots = ("bulb", "socket", "socket")
    hydroelastic_bodies = ("Bulb", "Socket")
    contact_dimension_bodies = (
        "panda_leftfinger",
        "panda_rightfinger",
        "Bulb",
        "Socket",
    )

    def __init__(self, *args, **kwargs):
        self._contact_refresh = ExitStack()
        try:
            self._contact_refresh.enter_context(refresh_contacts_per_substep())
            super().__init__(*args, **kwargs)
        except BaseException:
            self._contact_refresh.close()
            raise

    def close(self):
        try:
            super().close()
        finally:
            self._contact_refresh.close()

    def _allocate_task_state(self):
        super()._allocate_task_state()
        self._thread_turn = torch.zeros(self.num_envs, device=self.device)
        self._last_yaw = torch.zeros(self.num_envs, device=self.device)

    def _park_poses(self):
        return torch.tensor(
            ((0.85, -0.35, -0.004), (0.5, 0.13, 0.0)), device=self.device
        )

    def _resample_task(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.int64)
        for name in ("bulb",):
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
        self._target_slot_torch[ids] = 0
        self._reference_slot_torch[ids] = 1
        self._reference_pos_torch[ids] = self.scene[
            "socket"
        ].data.root_link_pose_w.torch[ids, :3]
        self._reference_pos_torch[ids, 2] += self.cfg.place_z_offset
        self._hold_torch[ids] = 0
        self._first_success_torch[ids] = -1
        self._step_count_torch[ids] = 0
        self._thread_turn[ids] = 0
        self._last_yaw[ids] = 0
