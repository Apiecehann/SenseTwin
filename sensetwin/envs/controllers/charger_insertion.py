"""Short upright pickup, horizontal transfer and straight insertion (tasks §52)."""
import torch
from sensetwin.envs.controllers.cartesian import held_pose_target
from sensetwin.envs.controllers.daily_trajectory import DailyServo as PoseServo
from sensetwin.envs.controllers.scripted import PickPlaceScriptedController
from sensetwin.robots.kinematics import quat_to_matrix
from sensetwin.envs.daily_manipulation.rigid_mdp import charger_pins_fit


class ChargerPickup(PickPlaceScriptedController):
    """Centre before contact, then hold station while the fingers close."""
    def _target_for(self,phase,env):
        target=super()._target_for(phase,env)
        if phase.target=='cup_grasp' and env.cfg.robot=='franka_panda' and self._closing_axis is not None:
            # Calibrated pad centre differs from the finger-origin midpoint.
            target=target-.0022*self._closing_axis
            offset = getattr(env.cfg, 'grasp_offset_x', 0.)
            if offset:
                tangent = torch.zeros_like(self._closing_axis)
                tangent[:, 0], tangent[:, 1] = -self._closing_axis[:, 1], self._closing_axis[:, 0]
                target = target + offset * torch.nn.functional.normalize(tangent, dim=1)
        return target

    def _reference(self,phase):
        target=super()._reference(phase)
        if phase.name in ('descend','close') and hasattr(self,'centre_bias'):
            target=target+self.centre_bias
        return target

    def _reaim_in_plane(self, phase, env):
        if phase.name=='close':
            return self._phase_goal.clone()
        return super()._reaim_in_plane(phase,env)

    def _advance_if_done(self, phase, current):
        if phase.name=='descend':
            error=self._phase_goal-current
            if not hasattr(self,'centre_bias'):
                self.centre_bias=torch.zeros_like(current)
            near=(error.norm(dim=1)<.004)[:,None]
            self.centre_bias=(self.centre_bias+.05*error*near).clamp(-.004,.004)
            centred=bool((error.norm(dim=1)<.0003).all())
            aligned=max(self.last_approach_error,self.last_closing_error)<.005
            self.centred_ticks=getattr(self,'centred_ticks',0)+1 if centred and aligned else 0
            if self.centred_ticks<10:
                self._phase_steps+=1
                return
        super()._advance_if_done(phase,current)


def straight_reference(start,end,measured,progress):
    """Advance along a line only while the object follows within 2 mm."""
    travel=end-start
    distance=travel.norm(dim=1).clamp(min=1e-6)
    fraction=(progress/distance).clamp(max=1.)
    reference=start+fraction[:,None]*travel
    if bool(((measured-reference).norm(dim=1)<.002).all()):
        progress+=.001
    fraction=(progress/distance).clamp(max=1.)
    return start+fraction[:,None]*travel,progress,bool((progress>=distance).all())


class ChargerController:
    insertion_step = .00025

    def __init__(self):self.reset()
    def reset(self,env_ids=None):
        self.pick=ChargerPickup(gravity_compensation=True)
        self.servo=None;self.phase='pickup';self.last_phase='pickup'
        self.dwell=0;self.tick=0;self.transfer_progress=0.;self.lift_progress=0.
    @property
    def total_steps(self):return 2250
    @property
    def finished(self):return False
    def transition(self,phase):
        self.phase=phase;self.dwell=0;self.tick=0
        print('[charger] '+phase,flush=True)
    def target_pose(self, env):
        goal = env.scene.env_origins + env.scene.env_origins.new_tensor(env.cfg.goal_position)
        rotation = quat_to_matrix(env.scene['support'].data.root_link_pose_w.torch[:, 3:7])
        return goal, rotation

    def pins_fit(self, rotation, current, displacement, margin=0.):
        inverse = rotation.transpose(1, 2)
        return charger_pins_fit(inverse @ current, (inverse @ displacement.unsqueeze(-1)).squeeze(-1), margin=margin)

    def act(self,env):
        env.daily_path_valid=env.daily_tool_target_valid=False
        if self.servo is None and self.pick.phase not in ('lift','move','place','release','retreat'):
            action=self.pick.act(env)
            if self.last_phase!=self.pick.last_phase:
                print('[charger] pickup '+self.pick.last_phase,flush=True)
            self.last_phase=self.pick.last_phase
            return action
        body=env.scene['specimen'].data.root_link_pose_w.torch
        current=quat_to_matrix(body[:,3:])
        if self.servo is None:
            self.servo=PoseServo(env,max_tool_step=.002)
            inverse=current.transpose(1,2)
            self.offset=torch.einsum('nij,nj->ni',inverse,self.servo.position(env)-body[:,:3])
            self.relative_rotation=inverse@self.servo.rotation(env)
            self.lift_origin=body[:,:3].clone()
            self.lift_goal=body[:,:3].clone();self.lift_goal[:,2]=env.scene.env_origins[:,2]+.11
            self.alignment_bias=torch.zeros((env.num_envs,2),device=env.device)
            self.transition('lift_upright')
        self.tick+=1;self.last_phase=self.phase
        if self.tick%150==0:
            print('[charger]',self.phase,'position',body[0,:3].tolist(),flush=True)
        goal, desired = self.target_pose(env)
        goal_rotation = desired
        width=env.cfg.gripper_closed_q
        if self.phase=='lift_upright':
            goal=self.lift_goal
            arrived=(body[:,:3]-goal).norm(dim=1)<.0005
            if getattr(env.cfg,'approved_products',False):
                from sensetwin.envs.controllers.daily_trajectory import reference, rotation
                goal,self.lift_progress,_=reference(env,self.lift_origin,self.lift_goal,body[:,:3],self.lift_progress)
                desired=rotation(env,desired)
            else:
                goal,self.lift_progress,_=straight_reference(self.lift_origin,goal,body[:,:3],self.lift_progress)
        elif self.phase=='align_above':
            goal=goal.clone();goal[:,2]=self.lift_goal[:,2]
            arrived=((body[:,:3]-goal).norm(dim=1)<.0005)&self.pins_fit(goal_rotation,current,body[:,:3]-goal,margin=.00008)
            # Follow one horizontal line instead of chasing a distant endpoint.
            if getattr(env.cfg,'approved_products',False):
                from sensetwin.envs.controllers.daily_trajectory import reference, rotation
                goal,self.transfer_progress,self.transfer_complete=reference(env,self.lift_goal,goal,body[:,:3],self.transfer_progress)
                desired=rotation(env,desired)
            else:
                goal,self.transfer_progress,self.transfer_complete=straight_reference(self.lift_goal,goal,body[:,:3],self.transfer_progress)
        elif self.phase=='insert':
            # Limit the descending reference while retaining enough arm
            # correction authority to compensate gravity and centring error.
            self.servo.max_tool_step=.002
            goal=goal.clone();goal[:,2]=self.insert_z
            aligned=self.pins_fit(goal_rotation,current,body[:,:3]-goal,margin=.00008)
            if bool(aligned.all()):
                self.insert_z=torch.maximum(self.insert_z-self.insertion_step,torch.tensor(env.cfg.goal_position[2]-.0002,device=env.device)+env.scene.env_origins[:,2])
            target=torch.tensor(env.cfg.goal_position,device=env.device)[None]+env.scene.env_origins
            arrived=((body[:,:3]-target).norm(dim=1)<.0003)&self.pins_fit(goal_rotation,current,body[:,:3]-target)&(env.daily_support.read()>.3)
        else:
            width=env.cfg.gripper_open_q
            target=self.release_position.clone()
            if self.phase=='withdraw':
                self.servo.max_tool_step=.002
                target[:,2]+=min(self.tick*.0015,.11)
            if self.phase=='release' and self.tick>=40:self.transition('withdraw')
            return self.servo.act(env,target,self.release_rotation,width)
        self.dwell=self.dwell+1 if bool(arrived.all()) else 0
        point=goal+torch.einsum('nij,nj->ni',desired,self.offset)
        orientation=desired@self.relative_rotation
        if self.phase in ('lift_upright','align_above','insert'):
            # Correct the observed object pose as the grip deflects under load.
            error=goal[:,:2]-body[:,:2]
            near=(error.norm(dim=1)<.004)[:,None]
            if self.phase=='align_above' and not self.transfer_complete:
                near=torch.zeros_like(near)
            self.alignment_bias=(self.alignment_bias+.05*error*near).clamp(-.004,.004)
            corrected=goal.clone();corrected[:,:2]+=self.alignment_bias
            point,orientation=held_pose_target(self.servo,env,body,corrected,desired)
        if self.dwell>=15:
            if self.phase=='lift_upright':self.transition('align_above')
            elif self.phase=='align_above':
                self.insert_z=body[:,2].clone();self.transition('insert')
            else:
                self.release_position=self.servo.position(env).clone()
                self.release_rotation=self.servo.rotation(env).clone()
                self.transition('release')
        return self.servo.act(env,point,orientation,width)
