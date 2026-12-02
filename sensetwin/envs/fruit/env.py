"""Physical piece connections, reset and knife geometry (docs/02-tasks §14)."""

import torch

from sensetwin.content.knife_geometry import knife_edge
from sensetwin.sim.backends.newton_welds import Weld, WeldBank
from sensetwin.envs.env import ManipulationTaskEnv
from sensetwin.envs.fruit.mdp import plane_aim
from sensetwin.envs.fruit.task import SliceFruitTask


class SliceFruitEnv(ManipulationTaskEnv):
    task_class = SliceFruitTask
    object_names = ("knife", *(f"piece_{i}" for i in range(8)))
    object_slots = ("knife", "piece_3", "piece_4")
    hydroelastic_bodies = (
        "panda_leftfinger",
        "panda_rightfinger",
        "Knife",
        "Piece_",
        "Board",
    )
    contact_dimension_bodies = (*hydroelastic_bodies, "Piece_")

    def _build_scene(self, cfg, render_mode=None, **kwargs):
        self.welds = WeldBank(
            [Weld(f"cut_{i}", f"Piece_{i}", f"Piece_{i + 1}") for i in range(7)],
            cfg.scene.num_envs,
        ).bind()
        super()._build_scene(cfg, render_mode, **kwargs)

    def _allocate_task_state(self):
        super()._allocate_task_state()
        self.cut = torch.zeros((self.num_envs, 7), dtype=torch.bool, device=self.device)
        self.edge_local = torch.tensor(
            knife_edge(self.cfg.scene.knife.spawn.usd_path), device=self.device
        )

    def plane_aim(self, index):
        return plane_aim(self, index)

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
        self.cut[ids] = False
        self.welds.reset(ids.tolist())
        self._target_slot_torch[ids] = 0
        self._reference_slot_torch[ids] = 1
        self._reference_pos_torch[ids] = self.scene[
            "piece_3"
        ].data.root_link_pose_w.torch[ids, :3]
        self._hold_torch[ids] = 0
        self._first_success_torch[ids] = -1
        self._step_count_torch[ids] = 0
