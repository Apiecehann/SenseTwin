"""An unwelded threaded pair and its measured milestones (docs/02-tasks §15)."""

import torch
from sensetwin.envs.env import ManipulationTaskEnv
from sensetwin.envs.thread.task import ThreadCycleTask
from sensetwin.envs.ikea.mdp import leg_target


class ThreadCycleEnv(ManipulationTaskEnv):
    task_class = ThreadCycleTask
    object_names = ("leg_0", "tabletop")
    object_slots = ("leg_0", "tabletop", "tabletop")
    hydroelastic_bodies = ("panda_leftfinger", "panda_rightfinger", "Leg_", "TableTop")
    contact_dimension_bodies = hydroelastic_bodies

    def _allocate_task_state(self):
        super()._allocate_task_state()
        n = self.num_envs
        self.turns = torch.zeros((n, 4), device=self.device)
        self.last_yaw = torch.zeros(n, device=self.device)
        self.attached = torch.zeros((n, 4), dtype=torch.bool, device=self.device)
        self.active_leg = torch.zeros(n, dtype=torch.long, device=self.device)
        self.entry_z = torch.zeros(n, device=self.device)
        self.entry_turn = torch.zeros(n, device=self.device)
        self.engaged_z = torch.zeros(n, device=self.device)
        self.engagement_lead_error = torch.zeros(n, device=self.device)
        self.entered = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.engaged = torch.zeros_like(self.entered)
        self.retained = torch.zeros_like(self.entered)
        self.retain_ticks = torch.zeros(n, dtype=torch.long, device=self.device)

    def leg_target(self, index):
        if index != 0:
            raise ValueError("the standalone thread has one stud")
        return leg_target(self, 0)

    def _park_poses(self):
        return torch.tensor(
            [getattr(self.cfg.scene, n).init_state.pos for n in self.object_names],
            device=self.device,
        )

    def _resample_task(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.int64)
        for name in self.object_names:
            cfg = getattr(self.cfg.scene, name)
            pose = (
                torch.tensor(
                    (*cfg.init_state.pos, *cfg.init_state.rot), device=self.device
                )
                .expand(len(ids), -1)
                .clone()
            )
            pose[:, :3] += self.scene.env_origins[ids]
            obj = self.scene[name]
            obj.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
            obj.write_root_link_velocity_to_sim_index(
                root_velocity=torch.zeros((len(ids), 6), device=self.device),
                env_ids=ids,
            )
        for name in (
            "turns",
            "last_yaw",
            "entry_z",
            "entry_turn",
            "engaged_z",
            "engagement_lead_error",
            "retain_ticks",
            "active_leg",
        ):
            getattr(self, name)[ids] = 0
        for name in ("attached", "entered", "engaged", "retained"):
            getattr(self, name)[ids] = False
        self._target_slot_torch[ids] = 0
        self._reference_slot_torch[ids] = 1
        self._reference_pos_torch[ids] = self.leg_target(0)[ids]
        self._hold_torch[ids] = 0
        self._first_success_torch[ids] = -1
        self._step_count_torch[ids] = 0
