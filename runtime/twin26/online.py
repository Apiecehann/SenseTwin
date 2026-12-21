"""Pre-action Twin26 policy adapter. The base executor owns the four-step prefix."""
from collections import deque

import numpy as np
import torch
from sensetwin.learning.twin26.adapter import UnifiedTwin26PolicyAdapter
from encoders import touch_tokens
from foundation import PcmRing
from inputs import AudioRing
import a02_index
from policy import actions


def owned(x,shape,dtype):
    t = torch.as_tensor(x)
    if t.shape!=shape or t.dtype!=dtype or (t.is_floating_point() and not t.isfinite().all()):
        raise ValueError(f'Expected {shape} {dtype}, got {tuple(t.shape)} {t.dtype}')
    return t.detach().cpu().clone()


class TactileRing:
    """Two overlapping four-frame clips. Repeat the reset frame only at startup."""
    def __init__(self,cfg,blank=None):
        self.omni = cfg['code'][0]=='O'
        self.shape = (len(cfg['pads']),*( (224,224) if self.omni else (240,320) ),3)
        self.frames = deque(maxlen=5)
        self.blank = None
        if self.omni:
            if blank is not None:
                raise ValueError('Omni uses the first raw frame as background')
        elif blank is None:
            raise ValueError('Pass the per-pad T sensor calibration at reset')
        else:
            self.blank = owned(blank,self.shape,torch.uint8)

    def push(self,frame):
        frame = owned(frame,self.shape,torch.uint8)
        if not self.frames:
            if self.omni:
                self.blank = frame.clone()
            self.frames.extend([frame]*4)
        self.frames.append(frame)

    def pair(self,net,device):
        if len(self.frames)!=5:
            raise ValueError('No tactile reset')
        raw = torch.stack(tuple(self.frames)).to(device)
        return touch_tokens(net,raw,self.blank.to(device),torch.tensor([3,4],device=device))


class LivePolicy(UnifiedTwin26PolicyAdapter):
    """Clean evaluation only. Supply one raw observation before each act_step."""
    def __init__(self,model,rgb,*,touch=None,point_net=None,audio_net=None):
        self.cfg = cfg = model.obs_encoder.recipe
        if cfg['schema']!='enc_v1.2' or rgb.name!=cfg['rgb']:
            raise ValueError('Wrong encoder configuration')
        if cfg['code']=='A02' and cfg['goals']!=a02_index.GOALS:
            raise ValueError('A02 requires the three-goal policy head')
        if model.training:
            raise ValueError('Use the EMA eval model')
        device = next(model.parameters()).device
        mode = 'franka_robotiq' if cfg['dim']==8 else 'aloha_bimanual'
        super().__init__('dp_unet',model,robot_mode=mode,device=device,execute_steps=4)
        self.rgb,self.touch,self.point_net,self.audio_net = rgb,touch,point_net,audio_net
        for enabled,net in [(True,rgb),(bool(cfg['pads']),touch),
                            (cfg['point']=='point_mae',point_net),(cfg['audio']=='atst_frame',audio_net)]:
            if enabled and (net is None or net.training or next(net.parameters()).device!=device
                            or any(p.requires_grad for p in net.parameters())):
                raise ValueError('Missing or incompatible frozen encoder')
        self.tick = None

    def reset(self,*,blank=None,seed=None,geometry_only=False,**kwargs):
        self.tick = None
        super().reset(seed=seed,geometry_only=geometry_only,**kwargs)
        cfg = self.cfg
        self.frames = deque(maxlen=2)
        self.goal = None
        self.tactile = TactileRing(cfg,blank) if cfg['pads'] else None
        self.spectral = AudioRing(cfg) if cfg['audio']=='tcn' else None
        self.pcm = PcmRing(cfg['history']) if cfg['audio']=='atst_frame' else None
        self.tick = -1
        self.last_action_tick = -1
        self.sample_seeds = []

    def observe_tick(self,obs,*,tick=None,**kwargs):
        if self.tick is None:
            raise ValueError('Reset before observing')
        cfg = self.cfg
        t = self.tick+1
        if tick is not None and tick!=t:
            raise ValueError('Repeated or dropped control observation')
        if 'tick' in obs:
            # Omni records absolute solver ticks, not 30 Hz decision indices.
            hz = int(obs.get('hz',30))
            if hz<30 or obs['tick']!=t*hz//30:
                raise ValueError('Misaligned solver observation')
        images = obs.get('images')
        if images is None and cfg['code'].startswith('T'):
            images = dict(zip(cfg['views'],obs['cameras'],strict=True))
        if images is None or set(images)!=set(cfg['views']):
            raise ValueError('Missing or unexpected camera')
        frame = dict(state=owned(np.asarray(obs['state'],dtype=np.float32),(cfg['dim'],),torch.float32),
                     images=torch.stack([owned(images[v],(224,224,3),torch.uint8) for v in cfg['views']]))
        if cfg['point']:
            cloud = torch.as_tensor(obs['pointcloud'])
            if cloud.ndim!=2 or cloud.shape[1] not in (3,6):
                raise ValueError('Expected XYZ or XYZRGB')
            frame['points'] = owned(cloud[:,:3].float(),(cfg['points'],3),torch.float32)
        if cfg['goals']:
            index = cfg['goals'].index(obs['goal']) if 'goal' in obs else None
            hot = obs.get('goal_onehot')
            if cfg['code']=='A02':
                if index is None or ('instruction' in obs and obs['instruction']!=a02_index.instruction(obs['goal'])):
                    raise ValueError('Inconsistent A02 instruction')
                if hot is not None:
                    # Audio48 reserves four wire slots. Slot four is never an instruction.
                    if not np.array_equal(hot,np.eye(4)[index]):
                        raise ValueError('Inconsistent Audio48 goal')
                    hot = hot[:3]
            if hot is None and index is not None:
                hot = np.eye(len(cfg['goals']),dtype=np.float32)[index]
            if hot is None:
                raise ValueError('Missing task goal')
            goal = owned(np.asarray(hot,dtype=np.float32),(len(cfg['goals']),),torch.float32)
            if goal.sum()!=1 or not ((goal==0)|(goal==1)).all() or (index is not None and goal[index]!=1):
                raise ValueError('Inconsistent task goal')
            if self.goal is not None and not torch.equal(goal,self.goal):
                raise ValueError('Task goal changed within episode')
            self.goal = goal
        if self.tactile is not None:
            key = 'raw' if 'raw' in obs and cfg['code'][0]=='T' else 'tactile_raw'
            pads = obs[key]
            if isinstance(pads,dict):
                if set(pads)!=set(cfg['pads']):
                    raise ValueError('Wrong tactile pad names')
                pads = np.stack([pads[p] for p in cfg['pads']])
            raw = owned(pads,self.tactile.shape,torch.uint8)
        if self.spectral is not None:
            mic = torch.as_tensor(obs['audio:mic'])
            if mic.shape==(64,16):
                mic = mic[...,None]
            self.spectral.push(t,owned(mic,(64,16,1),torch.float32),
                               owned(obs['audio:pitch_narrow'],(64,4,1),torch.float32))
        if self.pcm is not None:
            self.pcm.push(t,owned(obs['audio:pcm48k'],(1600,),torch.int16))
        if self.tactile is not None:
            self.tactile.push(raw)
        if not self.frames:
            self.frames.append(frame)
        self.frames.append(frame)
        self.tick = t

    @torch.no_grad()
    def policy_inputs(self):
        if self.tick is None or self.tick<0:
            raise ValueError('Missing observation')
        device = self.device
        def pair(key):
            return torch.stack([frame[key] for frame in self.frames]).to(device)
        obs = dict(tokens=self.rgb(pair('images')),state=pair('state'))
        if self.goal is not None:
            obs['goal'] = self.goal.expand(2,-1).to(device)
        if self.cfg['point']=='point_mae':
            obs['point_mae'] = self.point_net(pair('points'),self.cfg)
        elif self.cfg['point']=='dp3':
            obs['points'] = pair('points')
        if self.tactile is not None:
            obs['pads'] = self.tactile.pair(self.touch,device)
        if self.spectral is not None:
            obs.update({k:v.to(device) for k,v in self.spectral.pair().items()})
        if self.pcm is not None:
            obs['atst_frame'] = self.audio_net(self.pcm.pair().to(device))
        return {k:v.unsqueeze(0) for k,v in obs.items()}

    @torch.no_grad()
    def predict_chunk(self,*,sample_seed=0):
        inputs = self.policy_inputs()
        devices = [self.device.index] if self.device.type=='cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(int(sample_seed))
            if devices:
                torch.cuda.default_generators[devices[0]].manual_seed(int(sample_seed))
            chunk = actions(self.model,inputs)
        self.action_contract.validate_chunk(chunk,batch_size=1)
        return chunk

    def act_step(self,*,sample_seed=0,return_sim_target=False):
        if self.tick is None or self.tick!=self.last_action_tick+1:
            raise ValueError('One fresh observation required per action')
        cmd = super().act_step(sample_seed=sample_seed,return_sim_target=return_sim_target)
        self.last_action_tick = self.tick
        return cmd

    def run_plant(self,env,steps,seed=0):
        """Tactile Plant supplies calibrated raw pads and ordered camera frames."""
        if self.cfg['code'][0]!='T' or list(env.views)!=self.cfg['views'] or steps<1:
            raise ValueError('Wrong plant, camera order or horizon')
        self.reset(seed=seed,blank=env.sensor.blank[env.sensor.indices] if self.cfg['pads'] else None)
        for i in range(steps):
            self.observe_tick(env.observe(),tick=i)
            env.advance(self.act_step(sample_seed=seed))
        return self.replan_count
