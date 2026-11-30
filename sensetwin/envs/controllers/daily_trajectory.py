"""Smooth disturbances applied to the actual Cartesian reference (§52)."""
import math
import torch
from sensetwin.envs.controllers.cartesian import PoseServo


class DailyServo(PoseServo):
    def act(self,env,target,rotation,width,**kwargs):
        env.daily_tool_target_valid=True
        env.daily_tool_target=target.detach().clone()
        env.daily_tool_rotation=rotation.detach().clone()
        return super().act(env,target,rotation,width,**kwargs)


def reference(env,start,end,measured,progress,*,disturb=True):
    """Advance only while the measured object follows the disturbed reference."""
    travel=end-start
    distance=travel.norm(dim=1).clamp(min=1e-6)
    tangent=travel/distance[:,None]
    axis=torch.zeros_like(tangent);axis[:,2]=1.
    first=torch.cross(tangent,axis,dim=1)
    vertical=first.norm(dim=1)<1e-5
    first[vertical]=first.new_tensor((1.,0,0))
    first=first/first.norm(dim=1,keepdim=True)
    second=torch.cross(tangent,first,dim=1)
    phase=(int(env.cfg.seed)%997)*2*math.pi/997
    amplitude=float(env.cfg.trajectory_amplitude) if disturb else 0.

    def evaluate(p):
        u=(p/distance).clamp(max=1.)
        envelope=torch.sin(math.pi*u).square()
        delta=amplitude*envelope[:,None]*(torch.sin(2*math.pi*u+phase)[:,None]*first
                    +.5*torch.sin(4*math.pi*u+phase/2)[:,None]*second)/math.sqrt(1.25)
        nominal=start+u[:,None]*travel
        return nominal,delta,u,envelope

    nominal,delta,u,envelope=evaluate(progress)
    if bool(((measured-nominal-delta).norm(dim=1)<.002).all()):
        progress+=.001*float(env.cfg.trajectory_speed)
    nominal,delta,u,envelope=evaluate(progress)
    angle=float(env.cfg.trajectory_angle) if disturb else 0.
    rotvec=angle*(envelope*torch.sin(2*math.pi*u+phase))[:,None]*second
    env.daily_path_trace=torch.cat((nominal,delta,nominal+delta,rotvec,u[:,None]),dim=1).detach().clone()
    env.daily_path_valid=True
    env.daily_path_rotvec=rotvec
    return nominal+delta,progress,bool((progress>=distance).all())


def rotation(env,nominal):
    """Rodrigues rotation of the sampled small angular disturbance."""
    v=getattr(env,'daily_path_rotvec',None)
    if v is None:
        return nominal
    angle=v.norm(dim=1)
    axis=v/angle[:,None].clamp(min=1e-8)
    skew=torch.zeros_like(nominal)
    skew[:,0,1]=-axis[:,2];skew[:,0,2]=axis[:,1]
    skew[:,1,0]=axis[:,2];skew[:,1,2]=-axis[:,0]
    skew[:,2,0]=-axis[:,1];skew[:,2,1]=axis[:,0]
    identity=torch.eye(3,device=v.device)[None].expand_as(nominal)
    correction=identity+torch.sin(angle)[:,None,None]*skew+(1-torch.cos(angle))[:,None,None]*(skew@skew)
    return correction@nominal
