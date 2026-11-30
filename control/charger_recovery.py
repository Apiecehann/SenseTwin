"""A socket-contact expert. Probe actions and policy actions are marked at the time of issue."""
import math

import torch
from control.cartesian import held_pose_target
from control.charger_insertion import ChargerController
from control.daily_trajectory import DailyServo
from hardware.kinematics import quat_to_matrix


class ChargerRecovery(ChargerController):
    def __init__(self, probes=(), policy=None):
        self.probes = tuple(probes)
        self.policy = policy
        super().__init__()

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.index = 0
        self.touches = 0
        self.contact_age = 0
        self.stage = 'policy' if self.policy is not None else 'nominal'
        self.label = 'policy' if self.policy is not None else 'expert'
        if self.policy is not None:
            self.policy.reset(env_ids)

    def target_pose(self, env):
        goal, rotation = super().target_pose(env)
        if self.index < len(self.probes) and self.stage != 'unload':
            dx, dy, angle = self.probes[self.index]
            goal = goal + (rotation @ goal.new_tensor([dx, dy, 0.]))
            c, s = math.cos(angle), math.sin(angle)
            rotation = rotation @ rotation.new_tensor([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        return goal, rotation

    def capture(self, env, body, current):
        inverse = self.servo.rotation(env).transpose(1, 2)
        position = (inverse @ (body[:,:3]-self.servo.position(env)).unsqueeze(-1)).squeeze(-1)
        return position, inverse @ current

    def begin_unload(self, env, body, current):
        self.stage = 'unload'
        inverse = current.transpose(1, 2)
        self.offset = (inverse @ (self.servo.position(env)-body[:, :3]).unsqueeze(-1)).squeeze(-1)
        self.relative_rotation = inverse @ self.servo.rotation(env)
        self.anchor = body[:, :3].clone()
        self.hold_rotation = current.clone()
        self.height = self.anchor[:, 2].clone()
        self.alignment_bias = torch.zeros_like(self.anchor[:, :2])
        self.dwell = 0
        self.contact_age = 0
        self.touches += 1
        self.index += 1

    def act(self, env):
        if env.num_envs != 1:
            raise ValueError('Charger recovery uses one independent episode per worker')
        body = env.scene['specimen'].data.root_link_pose_w.torch
        current = quat_to_matrix(body[:, 3:])
        true_goal, _ = super().target_pose(env)
        force = env.daily_support.read().item()
        dz = (body[:, 2]-true_goal[:, 2]).item()
        contact = (.018 <= dz <= .024 and force > 1. and bool(env.daily_lifted[0]) and
                   (body[:, :2]-true_goal[:, :2]).norm().item() < .020)
        if self.stage == 'policy':
            if not contact:
                self.label = 'policy'
                return self.policy.act(env)
            self.servo = DailyServo(env,max_tool_step=.002)
            self.begin_unload(env, body, current)
        probing = self.index < len(self.probes)
        if self.stage == 'nominal' and probing and self.phase=='insert' and (contact or self.contact_age):
            grasp, orientation = self.capture(env, body, current)
            if self.contact_age == 0:
                self.initial_grasp, self.initial_orientation = grasp.clone(), orientation.clone()
            self.contact_age += 1
            cosine = ((self.initial_orientation.transpose(1,2) @ orientation).diagonal(dim1=1,dim2=2).sum()-1)/2
            if (self.contact_age >= 5 or force >= 12 or
                    (grasp-self.initial_grasp).norm().item() >= .00020 or
                    cosine.item() < math.cos(math.radians(.22))):
                self.begin_unload(env, body, current)
        if self.stage == 'unload':
            self.label = 'recovery'
            target = self.anchor.clone()
            top = true_goal[:, 2]+.030
            self.height = torch.minimum(self.height+.0004, top)
            target[:, 2] = self.height
            if bool((body[:, 2]>=top-.0005).all()) and force < .2:
                self.stage = 'realign'
                self.alignment_bias.zero_()
                self.dwell = 0
            target_rot = self.hold_rotation
        elif self.stage == 'realign':
            self.label = 'probe' if probing else 'recovery'
            goal, target_rot = self.target_pose(env)
            goal[:, 2] += .030
            error = goal[:, :2]-body[:, :2]
            target = goal.clone()
            norm = error.norm(dim=1,keepdim=True).clamp_min(1e-9)
            self.alignment_bias = (self.alignment_bias+.05*error*(norm<.004)).clamp(-.004,.004)
            target[:, :2] = body[:, :2]+error*(.0004/norm).clamp(max=1)+self.alignment_bias
            aligned = self.pins_fit(target_rot,current,body[:, :3]-goal,margin=.00008)
            self.dwell = self.dwell+1 if bool(aligned.all()) and abs(dz-.030)<.0005 else 0
            if self.dwell >= 10:
                self.stage = 'nominal'
                self.insert_z = body[:,2].clone()
                self.transition('insert')
        else:
            self.label = ('probe' if probing and self.phase in ('align_above','insert') else
                          'recovery' if self.touches else 'expert')
            return super().act(env)
        position, rotation = held_pose_target(self.servo,env,body,target,target_rot)
        return self.servo.act(env,position,rotation,env.cfg.gripper_closed_q)
