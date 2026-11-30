"""Charger recovery through a seeded socket-frame entry and a converging descent."""
import math

import numpy as np
import torch

from control.cartesian import held_pose_target
from control.charger_insertion import ChargerController
from control.charger_recovery import ChargerRecovery
from hardware.kinematics import quat_to_matrix


def sample_entry(rng, direct):
    low, high = (.030, .040) if direct else (.028, .036)
    height = rng.uniform(low, high)
    radius = rng.uniform(.001, .0035) if direct else rng.uniform(.0008, .003)
    phi = rng.uniform(0, 2*math.pi)
    yaw_range = 2.5 if direct else 2.
    return (height, radius*math.cos(phi), radius*math.sin(phi),
            math.radians(rng.uniform(-yaw_range, yaw_range)))


def residual_fraction(height, entry_height):
    return max(0., min(1., (height-.0235)/(entry_height-.0235))) ** 1.8


def rotated(reference, angle):
    c, s = math.cos(angle), math.sin(angle)
    return reference @ reference.new_tensor([[c,-s,0.],[s,c,0.],[0.,0.,1.]])


class ChargerFunnel(ChargerRecovery):
    # Initial and intermediate intentional probes press at the same rate as their approach.
    insertion_step = .00012

    def __init__(self, probes, seed):
        self.seed = seed
        super().__init__(probes)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, 6]))
        self.motion = 'pickup'
        self.ref_dz = self.entry_height = float('nan')
        self.entry_xy = (0., 0.)
        self.entry_yaw = 0.
        self.bottom_count = 0

    def start_entry(self, body, current, goal, orientation, direct):
        height, dx, dy, yaw = sample_entry(self.rng, direct)
        self.entry_height, self.entry_xy, self.entry_yaw = height, (dx, dy), yaw
        self.start_delta = (orientation.transpose(1, 2) @ (body[:, :3]-goal).unsqueeze(-1))[0,:,0]
        relative = orientation.transpose(1, 2) @ current
        self.start_yaw = math.atan2(relative[0,1,0].item(), relative[0,0,0].item())
        self.start_dz = (body[:,2]-goal[:,2]).item()
        self.ref_dz = self.start_dz
        distance = math.hypot(self.start_delta[0].item()-dx, self.start_delta[1].item()-dy)
        self.approach_step = (self.start_dz-height)/max(1, math.ceil(max(distance/.00085, (self.start_dz-height)/.00042)))
        self.stage = 'approach_funnel' if direct else 'unload_to_funnel'
        self.alignment_bias = torch.zeros_like(goal[:,:2])
        self.bottom_count = 0

    def press_complete(self, env, body, current, force):
        grasp, rotation = self.capture(env, body, current)
        if self.contact_age == 0:
            self.initial_grasp, self.initial_orientation = grasp.clone(), rotation.clone()
        cosine = ((self.initial_orientation.transpose(1,2) @ rotation).diagonal(dim1=1,dim2=2).sum()-1)/2
        risky = ((grasp-self.initial_grasp).norm().item() >= .0005
                 or cosine.item() < math.cos(math.radians(.30)))
        if self.contact_age >= 3 or risky:
            return True
        self.contact_age += 1
        return False

    def act(self, env):
        if env.num_envs != 1:
            raise ValueError('Funnel collection requires one independent scene per worker')
        body = env.scene['specimen'].data.root_link_pose_w.torch
        current = quat_to_matrix(body[:,3:])
        true_goal, socket = ChargerController.target_pose(self, env)
        dz = (body[:,2]-true_goal[:,2]).item()
        distance = (body[:,:2]-true_goal[:,:2]).norm().item()
        force = env.daily_support.read().item()
        probing = self.index < len(self.probes)
        contact = (probing and (self.phase == 'insert' or self.stage == 'funnel_insert')
                   and .018 <= dz <= .024 and force > 1. and distance < .020 and bool(env.daily_lifted[0]))
        if probing and self.stage in ('nominal','funnel_insert') and (contact or self.contact_age):
            if self.press_complete(env, body, current, force):
                self.touches += 1
                self.index += 1
                self.contact_age = 0
                goal, orientation = self.target_pose(env)
                self.start_entry(body, current, goal, orientation, False)
        if self.stage == 'nominal' and not self.probes and self.phase == 'align_above' and distance < .035:
            self.start_entry(body, current, true_goal, socket, True)
        if self.stage == 'nominal' or self.phase in ('release','withdraw'):
            self.motion = self.phase
            self.ref_dz = float('nan')
            self.label = 'probe' if self.probes and self.phase in ('align_above','insert') and distance <= .040 else 'expert'
            return ChargerController.act(self,env)
        goal, orientation = self.target_pose(env)
        self.label = 'probe' if self.index < len(self.probes) else 'recovery' if self.probes else 'expert'
        if self.stage == 'unload_to_funnel' and dz >= self.entry_height-.0005 and force < .2:
            self.stage = 'funnel_insert'
        if self.stage == 'approach_funnel' and self.ref_dz <= self.entry_height + 1e-9:
            self.stage = 'funnel_insert'
        self.motion = self.stage
        if self.stage == 'funnel_insert':
            # The intermediate, deliberately biased probe approaches and presses at one speed.
            # A fully supervised final funnel always descends at 0.42 mm per control tick.
            step = self.insertion_step if probing and self.ref_dz <= .025 else .00042
            next_z = max(-.00020, self.ref_dz-step)
            fits = bool(self.pins_fit(orientation,current,body[:,:3]-goal,margin=.00006).all())
            if next_z < .0228 and not fits:
                next_z = min(self.ref_dz, max(.0228,next_z)) if self.ref_dz >= .0228 else self.ref_dz
            self.ref_dz = next_z
            fraction = residual_fraction(next_z,self.entry_height)
            xy = goal.new_tensor(self.entry_xy)*fraction
            yaw = self.entry_yaw*fraction
        else:
            if self.stage == 'unload_to_funnel':
                self.ref_dz += .00045
            else:
                self.ref_dz = max(self.entry_height, self.ref_dz-self.approach_step)
            progress = min(1., max(0., (self.ref_dz-self.start_dz)/(self.entry_height-self.start_dz)))
            xy = torch.lerp(self.start_delta[:2],goal.new_tensor(self.entry_xy),progress)
            yaw = self.start_yaw + progress*math.remainder(self.entry_yaw-self.start_yaw,2*math.pi)
        offset = torch.cat((xy,xy.new_zeros(1)))
        target = goal + orientation @ offset
        target[:,2] = goal[:,2] + self.ref_dz
        error = target[:,:2] - body[:,:2]
        self.alignment_bias = (self.alignment_bias + .05*error*(error.norm(dim=1,keepdim=True)<.004)).clamp(-.004,.004)
        target[:,:2] += self.alignment_bias
        target_rot = rotated(orientation,yaw)
        if self.stage == 'funnel_insert' and self.index == len(self.probes) and dz < .0003 and force > .5:
            relative = socket.transpose(1,2) @ current
            err = body[:,:3]-true_goal
            ready = (err.norm().item()<.00018 and bool(self.pins_fit(socket,current,err,margin=.00010).all())
                     and abs(math.atan2(relative[0,1,0].item(),relative[0,0,0].item()))<math.radians(.6))
            self.bottom_count = self.bottom_count + 1 if ready else 0
        else:
            self.bottom_count = 0
        if self.bottom_count == 10:
            self.release_position = self.servo.position(env).clone()
            self.release_rotation = self.servo.rotation(env).clone()
            self.transition('release')
        point,rotation = held_pose_target(self.servo,env,body,target,target_rot)
        return self.servo.act(env,point,rotation,env.cfg.gripper_closed_q)
