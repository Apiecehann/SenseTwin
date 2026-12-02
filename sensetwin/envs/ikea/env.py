"""Reset and preallocated seating constraints (docs/02-tasks §14)."""

import torch

from sensetwin.sim.backends.newton_welds import Weld, WeldBank
from sensetwin.envs.env import ManipulationTaskEnv
from sensetwin.envs.ikea.mdp import leg_target
from sensetwin.envs.ikea.task import IkeaTableTask


class IkeaTableEnv(ManipulationTaskEnv):
    task_class = IkeaTableTask
    object_names = ("leg_0", "leg_1", "leg_2", "leg_3", "tabletop")
    object_slots = ("leg_0", "leg_1", "leg_2")
    hydroelastic_bodies = ("panda_leftfinger", "panda_rightfinger", "Leg_", "TableTop")
    contact_dimension_bodies = hydroelastic_bodies

    def _build_scene(self, cfg, render_mode=None, **kwargs):
        self.welds = WeldBank(
            [
                Weld(f"leg_{i}", "TableTop", f"Leg_{i}/factory_nut_loose", False)
                for i in range(4)
            ],
            cfg.scene.num_envs,
        ).bind()
        super()._build_scene(cfg, render_mode, **kwargs)

    def _allocate_task_state(self):
        super()._allocate_task_state()
        self.attached = torch.zeros(
            (self.num_envs, 4), dtype=torch.bool, device=self.device
        )
        self.turns = torch.zeros((self.num_envs, 4), device=self.device)
        self.last_yaw = torch.zeros_like(self.turns)
        self.active_leg = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

    def leg_target(self, index):
        return leg_target(self, index)

    def _park_poses(self):
        return torch.tensor(
            [getattr(self.cfg.scene, n).init_state.pos for n in self.object_names],
            device=self.device,
        )

    def _resample_task(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.int64)
        for name in self.object_names:
            obj = self.scene[name]
            cfg = getattr(self.cfg.scene, name)
            pose = (
                torch.tensor(
                    (*cfg.init_state.pos, *cfg.init_state.rot), device=self.device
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
        self.attached[ids] = False
        self.turns[ids] = 0.0
        self.last_yaw[ids] = 0.0
        self.active_leg[ids] = 0
        self.welds.reset(ids.tolist())
        self._target_slot_torch[ids] = 0
        self._reference_slot_torch[ids] = 1
        self._reference_pos_torch[ids] = self.leg_target(0)[ids]
        self._hold_torch[ids] = 0
        self._first_success_torch[ids] = -1
        self._step_count_torch[ids] = 0
