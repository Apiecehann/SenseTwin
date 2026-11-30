"""Contact pickup followed by measured pose waypoints (docs/02-tasks §52)."""
import torch
from sensetwin.envs.controllers.cartesian import held_pose_target
from sensetwin.envs.controllers.daily_trajectory import DailyServo as PoseServo
from sensetwin.envs.controllers.scripted import PickPlaceScriptedController
from sensetwin.robots.kinematics import quat_to_matrix


class DailyController:
    def __init__(self):
        self.reset()

    def reset(self, env_ids=None):
        self.pick = PickPlaceScriptedController(gravity_compensation=True)
        self.servo = None
        self.index = 0
        self.dwell = 0
        self.release_ticks = 0
        self.last_phase = 'pickup'
        self.delegate = None
        self.product_pick = False
        self.progress = 0.
        self.ticks = 0

    @property
    def total_steps(self):
        return 3600

    @property
    def finished(self):
        return False

    def act(self, env):
        env.daily_path_valid=env.daily_tool_target_valid=False
        if env.cfg.approved_products and env.cfg.interaction == 'mug':
            if self.delegate is None:
                from sensetwin.envs.controllers.daily_hang import HangController
                self.delegate = HangController()
            action = self.delegate.act(env)
            self.last_phase = self.delegate.last_phase
            return action
        if env.cfg.approved_products and not getattr(self, 'product_pick', False):
            from sensetwin.envs.controllers.charger_insertion import ChargerPickup
            self.pick = ChargerPickup(gravity_compensation=True)
            self.product_pick = True
        if self.servo is None and self.pick.phase not in ('lift', 'transport', 'place', 'release', 'retreat'):
            action = self.pick.act(env)
            self.last_phase = self.pick.last_phase
            return action
        pose = env.scene['specimen'].data.root_link_pose_w.torch
        if self.servo is None:
            self.servo = PoseServo(env, max_tool_step=.0015)
            inverse = quat_to_matrix(pose[:, 3:]).transpose(1, 2)
            self.offset = torch.einsum('nij,nj->ni', inverse, self.servo.position(env)-pose[:, :3])
            self.relative_rotation = inverse @ self.servo.rotation(env)
            start = (pose[0, :3]-env.scene.env_origins[0]).tolist()
            self.waypoint_start = pose[:, :3].clone()
            goal = env.cfg.goal_position
            if env.cfg.interaction == 'charger':
                self.points = [(start[0], start[1], .15), (goal[0], goal[1], .15), (goal[0], goal[1], .11), goal]
            elif env.cfg.interaction == 'mug':
                self.points = [(start[0], start[1], .215), (goal[0], .04, .215), (goal[0], .135, .215), goal]
            else:
                route = env.cfg.route_position
                self.points = [(start[0], start[1], route[2]), (route[0], start[1], route[2]),
                               (route[0], .11, route[2]), (goal[0], goal[1], route[2]), goal]
        if self.index < len(self.points):
            goal = torch.tensor(self.points[self.index], device=env.device)[None]+env.scene.env_origins
            endpoint = goal
            if env.cfg.approved_products:
                from sensetwin.envs.controllers.daily_trajectory import reference
                goal, self.progress, _ = reference(env,self.waypoint_start, endpoint,
                    pose[:, :3],self.progress,disturb=self.index<len(self.points)-1)
            target = goal + self.offset
            rotation = self.relative_rotation
            if env.cfg.approved_products:
                desired = torch.eye(3, device=env.device)[None].expand(env.num_envs, -1, -1)
                from sensetwin.envs.controllers.daily_trajectory import rotation as disturbed_rotation
                desired=disturbed_rotation(env,desired)
                target, rotation = held_pose_target(self.servo, env, pose, goal, desired)
            final = self.index == len(self.points)-1
            tolerance = .002 if final else .005
            error = (pose[:, :3]-endpoint).norm(dim=1)
            self.dwell = self.dwell+1 if bool((error < tolerance).all()) else 0
            self.last_phase = f'waypoint_{self.index}'
            if self.dwell >= (20 if final else 8):
                self.index += 1
                self.dwell = 0
                self.progress = 0.
                self.waypoint_start = pose[:, :3].clone()
                print('[daily] reached waypoint', self.index-1, pose[0,:3].tolist(), flush=True)
                if self.index == len(self.points):
                    self.release_position = self.servo.position(env).clone()
                    self.release_rotation = self.servo.rotation(env).clone()
            self.ticks += 1
            if self.ticks % 150 == 0:
                print('[daily]',self.last_phase,pose[0,:3].tolist(),flush=True)
            return self.servo.act(env, target, rotation, env.cfg.gripper_closed_q)
        self.release_ticks += 1
        self.last_phase = 'release_withdraw'
        target = self.release_position.clone()
        target[:, 2] += min(max(0, self.release_ticks-35)*.0015, .18)
        return self.servo.act(env, target, self.release_rotation, env.cfg.gripper_open_q)
