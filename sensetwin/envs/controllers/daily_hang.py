"""Thread a real handle onto a selected rod and transfer its weight (tasks §52)."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from sensetwin.envs.controllers.cartesian import held_pose_target
from sensetwin.envs.controllers.daily_trajectory import DailyServo as PoseServo, reference, rotation as disturbed_rotation
from sensetwin.envs.controllers.charger_insertion import ChargerPickup, straight_reference
from sensetwin.sim.deps.daily_product_assets import mug_geometry
from sensetwin.robots.kinematics import quat_to_matrix
from sensetwin.envs.daily_manipulation.product_scene import mug_target


def bounded_orientation(env,measured,nominal,max_angle=.006):
    """Track a disturbed absolute orientation without integrating the noise."""
    desired=disturbed_rotation(env,nominal)[0].detach().cpu().numpy()
    delta=Rotation.from_matrix(desired@measured.T).as_rotvec()
    angle=np.linalg.norm(delta)
    return Rotation.from_rotvec(delta*min(1.,max_angle/max(angle,1e-12))).as_matrix()@measured


class HangController:
    def __init__(self):
        self.pick = ChargerPickup(gravity_compensation=True)
        self.servo = None
        self.index = 0
        self.ticks = 0
        self.dwell = 0
        self.last_phase = 'pickup'
        self.phase = 'waypoints'
        self.progress = 0.
        self.grip_ticks = 0
        self.load_dwell = 0

    def begin_release(self,env):
        self.release_point = self.servo.position(env).clone()
        self.release_rotation = self.servo.rotation(env).clone()
        self.withdraw_direction = -self.release_rotation[:, :, 2].clone()
        self.phase = 'release'; self.ticks = 0

    def act(self, env):
        if self.servo is None and self.pick.phase not in ('lift', 'move', 'place', 'release', 'retreat'):
            action = self.pick.act(env)
            self.last_phase = self.pick.last_phase
            return action
        body = env.scene['specimen'].data.root_link_pose_w.torch
        current = quat_to_matrix(body[:, 3:])
        if self.servo is None:
            self.servo = PoseServo(env, max_tool_step=.0015)
            self.grip_position = self.servo.position(env).clone()
            self.grip_rotation = self.servo.rotation(env).clone()
            self.grip_width = float(env.scene['robot'].data.joint_pos.torch[0,env.finger_joint_ids].mean())
            centre, rotation, outward, a, b = mug_target(env.cfg)
            info = mug_geometry(env.cfg.mug_variant)
            offset = rotation@info['aperture']
            self.rotation = current[0].detach().cpu().numpy()
            self.initial_rotation = self.rotation.copy()
            self.waypoint_start = body[:, :3].clone()
            self.desired = rotation
            self.outward = body.new_tensor(outward)[None]
            # Follow the extension of the rod axis, so its tip crosses the open handle.
            outside = a+(b-a)*((.17-.007)/(.075-.007))-offset
            inside = a+(b-a)*((.052-.007)/(.075-.007))-offset
            start = (body[0, :3]-env.scene.env_origins[0]).detach().cpu().numpy()
            # The approach remains outside the rack and descends along the rod
            # extension. Clear the tilted bowl locally instead of lifting every
            # mug above the entire rack, including for the lowest pair of rods.
            high = max(start[2]+.065, outside[2]+.035)
            self.points = [np.r_[start[:2], high], np.r_[outside[:2], high], outside, inside]
            self.lower_goal = body.new_tensor(inside)[None]+env.scene.env_origins
            self.lower_start = float(inside[2])
            print('[hang] peg', env.cfg.peg_id, 'variant', env.cfg.mug_variant, 'waypoints', self.points, flush=True)
        # The pickup's force threshold establishes contact, not the full carry
        # pressure. Build that pressure at a fixed pose before lifting a cup.
        if self.grip_ticks < 100:
            self.grip_ticks += 1
            self.last_phase = 'hang_grip_settle'
            u=min(1.,self.grip_ticks/60.)
            width=self.grip_width+(env.cfg.gripper_closed_q-self.grip_width)*u
            self.waypoint_start=body[:,:3].clone()
            return self.servo.act(env,self.grip_position,self.grip_rotation,width)
        self.ticks += 1
        width = env.cfg.gripper_closed_q
        if self.phase=='waypoints' and self.index>=2:
            from sensetwin.envs.daily_manipulation.rigid_mdp import measurements
            value=measurements(env)
            loaded=bool((value['support_force']>.35).all() and (value['geometry_valid']>.5).all())
            self.load_dwell=self.load_dwell+1 if loaded else 0
            if self.load_dwell>=15:
                # The handle can settle before the nominal insertion endpoint.
                # Once a real rod carries it, release from the measured hand pose.
                self.begin_release(env)
        if self.phase == 'waypoints':
            self.last_phase = f'hang_waypoint_{self.index}'
            target = body.new_tensor(self.points[self.index])[None]+env.scene.env_origins
            endpoint = target
            target,self.progress,_ = reference(env,self.waypoint_start,endpoint,body[:,:3],self.progress,
                                               disturb=self.index<2)
            desired = self.initial_rotation if self.index == 0 else self.desired
            if self.index == 1:
                # Turn continuously during transfer, with zero angular slope
                # at its ends; do not request the full tilt at the first tick.
                distance=float((endpoint-self.waypoint_start).norm(dim=1).max())
                u=min(1.,float(self.progress)/max(distance,1e-6))
                blend=u*u*u*(10.+u*(-15.+6.*u))
                turn=Rotation.from_matrix(self.desired@self.initial_rotation.T).as_rotvec()
                desired=Rotation.from_rotvec(blend*turn).as_matrix()@self.initial_rotation
            # Bound angular error from the measured cup, so a lagging grip is
            # not asked to catch up with an accumulating open-loop rotation.
            self.rotation=bounded_orientation(env,current[0].detach().cpu().numpy(),body.new_tensor(desired)[None])
            orientation = body.new_tensor(self.rotation)[None]
            error = (body[:, :3]-endpoint).norm(dim=1).max()
            angular_error = np.linalg.norm(Rotation.from_matrix(self.desired@current[0].detach().cpu().numpy().T).as_rotvec())
            threaded_endpoint=self.index==len(self.points)-1 and bool((value['geometry_valid']>.5).all())
            # A threaded aperture can stop short of the nominal point as the
            # real handle meets the rod. Load from that measured pose instead
            # of continuing to twist the cup against the rack.
            tolerance=.012 if threaded_endpoint else .002
            self.dwell = self.dwell+1 if error < tolerance and (self.index == 0 or angular_error < .035 or threaded_endpoint) else 0
            if self.dwell >= 12:
                self.index += 1; self.dwell = 0
                self.progress = 0.; self.waypoint_start = body[:, :3].clone()
                print('[hang] reached waypoint',self.index-1,flush=True)
                if self.index == len(self.points):
                    # A reachable aperture pose can differ from the nominal
                    # orientation at a wrist limit. Preserve the actual threaded
                    # pose while transferring weight to the rod.
                    self.load_rotation=current.detach().clone()
                    self.lower_goal=body[:,:3].detach().clone()
                    self.lower_start=float(body[0,2])
                    self.phase = 'load_rod'; self.ticks = 0
            point, hand_rotation = held_pose_target(self.servo, env, body, target, orientation)
        elif self.phase == 'load_rod':
            from sensetwin.envs.daily_manipulation.rigid_mdp import measurements
            self.last_phase = 'hang_load_rod'
            v = measurements(env)
            loaded = bool((v['support_force'] > .35).all() and (v['geometry_valid'] > .5).all())
            self.dwell = self.dwell+1 if loaded else 0
            if not loaded and float((body[:, :3]-self.lower_goal).norm(dim=1).max()) < .002:
                self.lower_goal[:, 2] = torch.maximum(self.lower_goal[:, 2]-.00025,
                    env.scene.env_origins[:, 2]+self.lower_start-.030)
            point, hand_rotation = held_pose_target(self.servo, env, body, self.lower_goal,
                                                   self.load_rotation)
            if self.dwell >= 15:
                self.begin_release(env)
        else:
            width = env.cfg.gripper_open_q
            point = self.release_point.clone()
            hand_rotation = self.release_rotation
            if self.phase == 'release':
                self.last_phase = 'hang_release'
                if self.ticks >= 40:
                    self.phase = 'withdraw'; self.ticks = 0
            else:
                self.last_phase = 'hang_withdraw'
                # Leave along the gripper's approach axis. Moving along the rod
                # while the palm overlaps the bowl can pull the handle off it.
                point += self.withdraw_direction*min(.20, self.ticks*.0012)
        if self.ticks % 150 == 0:
            print('[hang]', self.last_phase, body[0, :3].tolist(), flush=True)
        return self.servo.act(env, point, hand_rotation, width)
