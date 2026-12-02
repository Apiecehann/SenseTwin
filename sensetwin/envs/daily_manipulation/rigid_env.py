"""Reset and contact instruments for daily manipulation (tasks §52)."""
import torch
from sensetwin.sim.backends.newton_pair_force import PairNormalForce
from sensetwin.envs.audio_physical.env import AudioPhysicalEnv
from sensetwin.envs.interfaces import Task
from sensetwin.envs.workbench_common import Conditions, workbench_spec
from sensetwin.envs.daily_manipulation.rigid_mdp import FIELDS, STATE_DIM, conditions


class DailyTask(Task):
    def __init__(self, cfg):
        from sensetwin.envs.daily_manipulation.product_scene import bind_products
        bind_products(cfg)
        self.cfg = cfg
        from sensetwin.envs.daily_manipulation.product_metrics import extra_fields
        fields = FIELDS+extra_fields(cfg) if cfg.approved_products else FIELDS
        self.spec = workbench_spec(cfg, state_dim=26+len(fields), state_terms=('scene_state',),
            success_kind=cfg.interaction, objects=('specimen', 'support'),
            extra={'metric_fields': {name: 26+i for i, name in enumerate(fields)},
                   'goal_position_m': cfg.goal_position, 'actuation': 'robot_joint_actions'})

    def success_check(self, state):
        return Conditions(conditions(self.cfg, state.task_values))


class DailyEnv(AudioPhysicalEnv):
    task_class = DailyTask
    hydroelastic_bodies = ('panda_leftfinger', 'panda_rightfinger', 'AudioSpecimen')
    contact_dimension_bodies = hydroelastic_bodies

    def __init__(self, cfg, **kwargs):
        from sensetwin.envs.daily_manipulation.product_scene import bind_products
        bind_products(cfg)
        super().__init__(cfg, **kwargs)

    def _allocate_task_state(self):
        super()._allocate_task_state()
        first=('AudioSpecimen/handle_',) if self.cfg.interaction=='mug' else ('AudioSpecimen',)
        second=('AudioSupport/arm','AudioSupport/tip') if self.cfg.interaction=='mug' else ('AudioSupport',)
        if self.cfg.interaction == 'mug' and self.cfg.approved_products:
            second = ('AudioSupport/peg_',)
        self.daily_support = PairNormalForce(self.sim.physics_manager, first, second, self.num_envs, self.device)
        if self.cfg.approved_products:
            self.daily_table = PairNormalForce(self.sim.physics_manager, ('AudioSpecimen',), ('Table',), self.num_envs, self.device)
        if self.cfg.interaction == 'mug' and self.cfg.approved_products:
            self.peg_forces = [PairNormalForce(self.sim.physics_manager, first, (f'AudioSupport/peg_{i}_',),
                                             self.num_envs, self.device) for i in range(6)]
        if self.cfg.interaction == 'pick_place':
            self.daily_barrier = PairNormalForce(self.sim.physics_manager, ('AudioSpecimen', 'panda_'), ('DailyBarrier',), self.num_envs, self.device)
        for name in ('daily_lifted', 'daily_entry', 'daily_route', 'daily_invalid'):
            setattr(self, name, torch.zeros(self.num_envs, device=self.device, dtype=torch.bool))
        self.daily_route_direction = torch.zeros(self.num_envs, device=self.device)

    def step(self, action):
        if self.cfg.approved_products:
            from sensetwin.envs.daily_manipulation.capture import prepare_step
            prepare_step(self)
        return super().step(action)

    def _reset_idx(self, env_ids=None, *, env_mask=None):
        from sensetwin.envs.daily_manipulation.capture import terminal
        terminal(self)
        return super()._reset_idx(env_ids,env_mask=env_mask)

    def close(self):
        from sensetwin.envs.daily_manipulation.capture import save_terminal
        try:
            save_terminal(self)
        finally:
            super().close()

    def _resample_task(self, env_ids):
        super()._resample_task(env_ids)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.int64)
        if self.cfg.approved_products:
            import math
            pose = self.scene['specimen'].data.root_link_pose_w.torch[ids].clone()
            pose[:, :3] = torch.tensor(self.cfg.scene.specimen.init_state.pos, device=self.device)+self.scene.env_origins[ids]
            yaw = math.radians(self.cfg.initial_yaw)
            pose[:, 3:] = torch.tensor((0., 0., math.sin(yaw/2), math.cos(yaw/2)), device=self.device)
            self.scene['specimen'].write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
        if self.cfg.interaction == 'charger' and self.cfg.support_yaw:
            from sensetwin.envs.daily_manipulation.charger_geometry import yaw_quaternion
            support = self.scene['support']
            pose = support.data.root_link_pose_w.torch[ids].clone()
            pose[:, :3] = pose.new_tensor(self.cfg.scene.support.init_state.pos) + self.scene.env_origins[ids]
            pose[:, 3:] = pose.new_tensor(yaw_quaternion(self.cfg.support_yaw))
            support.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
        if self.cfg.interaction == 'charger' and self.cfg.charger_start == 'side':
            pose = self.scene['specimen'].data.root_link_pose_w.torch[ids].clone()
            pose[:,3:] = torch.tensor((0.,-2**-.5,0.,2**-.5),device=self.device)
            self.scene['specimen'].write_root_link_pose_to_sim_index(root_pose=pose,env_ids=ids)
        self._reference_pos_torch[ids] = torch.tensor(self.cfg.goal_position, device=self.device) + self.scene.env_origins[ids]
        for name in ('daily_lifted', 'daily_entry', 'daily_route', 'daily_invalid'):
            getattr(self, name)[ids] = False
        self.daily_route_direction[ids] = 0.
        if self.cfg.interaction == 'pick_place':
            body = self.scene['distractor']
            pose = torch.tensor((.52, -.17, .03, 0, 0, 0, 1), device=self.device).repeat(len(ids), 1)
            pose[:, :3] += self.scene.env_origins[ids]
            body.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
            body.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros((len(ids), 6), device=self.device), env_ids=ids)
