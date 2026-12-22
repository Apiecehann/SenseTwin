"""Twin26 candidate. Frozen feature extraction is intentionally outside the optimizer."""
from pathlib import Path
from contextlib import contextmanager
from threading import RLock
import os
import sys

import torch
from torch import nn
from torch.nn import functional as F
from paths import file_sha256, ASSETS, MODELS

HERE = Path(__file__).resolve().parent
TOUCH = ASSETS
DINO = 'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'
CONFIG = '1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d'
POINT = 'd1fbe151475a8b055af588533206249881f1387c3f12ee0f069d0d30838ea5d7'
GRIDS = {'dino': (16, 384)}
_precision_lock = RLock()


@contextmanager
def frozen_precision():
    """Same FP32 operations for offline batches and live inference, even under AMP."""
    with _precision_lock:
        previous = torch.get_float32_matmul_precision()
        convolution = torch.backends.cudnn.allow_tf32
        try:
            torch.set_float32_matmul_precision('highest')
            torch.backends.cudnn.allow_tf32 = False
            with torch.autocast('cuda',enabled=False),torch.autocast('cpu',enabled=False):
                yield
        finally:
            torch.backends.cudnn.allow_tf32 = convolution
            torch.set_float32_matmul_precision(previous)


def verify(path, expected):
    if file_sha256(Path(path)) != expected:
        raise ValueError(f'Changed input {path}')


class FrozenRGB(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        if name == 'dino':
            from transformers import Dinov2Model
            from safetensors.torch import load_file
            from transformers import Dinov2Config
            p = MODELS / 'dino'
            verify(p/'config.json', CONFIG)
            verify(p/'model.safetensors', DINO)
            self.net = Dinov2Model(Dinov2Config.from_json_file(str(p/'config.json')))
            self.net.load_state_dict(load_file(str(p/'model.safetensors')), strict=True)
        else:
            raise ValueError(name)
        self.requires_grad_(False).eval()

    @torch.no_grad()
    @frozen_precision()
    def forward(self, frames):
        if self.training or frames.dtype != torch.uint8 or frames.shape[2:] != (224,224,3):
            raise ValueError('Expected frozen eval and [N,V,224,224,3] RGB8')
        # Keep vision kernel shapes identical during extraction and control.
        # The batch dimension consists of the cameras for exactly one decision.
        if len(frames)>1:
            return torch.cat([self.forward(frame) for frame in frames.split(1)])
        x = frames.flatten(0,1).float().div(255)
        x = ((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,3,1,2)
        z = self.net(pixel_values=x).last_hidden_state
        side, dim = GRIDS[self.name]
        if z.shape[1:] != (1+side**2,dim):
            raise ValueError(z.shape)
        return z.reshape(*frames.shape[:2],1+side**2,dim).half()


@torch.no_grad()
@frozen_precision()
def touch_tokens(net, raw, blank, times):
    import twin_touch as at
    if raw.shape[1:] != blank.shape or raw.dtype != blank.dtype or raw.dtype != torch.uint8:
        raise ValueError('Tactile RGB and blank must correspond')
    # Batch by simultaneous pads only. Batch-dependent attention kernels can
    # move a denoised action even when the raw feature error is below 1e-5.
    if len(times)>1:
        return torch.cat([touch_tokens(net,raw[max(0,i-3):i+1],blank,
                                       times.new_tensor([min(3,i)]))
                          for i in times.tolist()])
    if raw.shape[2:] == (240,320,3):
        return at.encode(net, raw, blank, times).reshape(len(times),len(blank),512)
    if raw.shape[2:] != (224,224,3) or net.training:
        raise ValueError(raw.shape)
    x = (raw.float()-blank.float()+130).clamp(0,255).div(255)
    x = (x-x.new_tensor([.48145466,.4578275,.40821073]))/x.new_tensor([.26862954,.26130258,.27577711])
    clips = x.permute(0,1,4,2,3)[at.indices(times)].transpose(1,2).flatten(0,1)
    sensors = times.new_full((len(clips),),at.SENSOR)
    return at.forward_clips(net,clips,sensors).reshape(len(times),len(blank),512)


class Spatial(nn.Module):
    def __init__(self, name):
        super().__init__()
        n, dim = GRIDS[name]
        centers = (torch.arange(n)+.5)*2/n-1
        yy,xx = torch.meshgrid(centers,centers,indexing='ij')
        self.register_buffer('xy', torch.stack([xx,yy],-1).reshape(-1,2))
        self.heat = nn.Conv2d(dim,32,1,bias=False)
        self.global_proj = nn.Linear(dim,64)
        self.global_norm = nn.LayerNorm(64)
        self.n = n

    def coordinates(self, z):
        grid = z[:,1:].transpose(1,2).reshape(len(z),-1,self.n,self.n)
        logits = self.heat(grid).flatten(2)
        with torch.autocast(device_type=z.device.type, enabled=False):
            return (logits.float().softmax(-1) @ self.xy.float()).flatten(1)

    def forward(self, tokens):
        z = tokens.float().flatten(0,1)
        out = torch.cat([self.coordinates(z),self.global_norm(self.global_proj(z[:,0]))],-1)
        return out.reshape(len(tokens),-1)


def xyz_encoder():
    root = Path(os.environ['SENSETWIN_THIRD_PARTY'])/'3D-Diffusion-Policy/3D-Diffusion-Policy'
    sys.path.insert(0,str(root))
    p = root/'diffusion_policy_3d/model/vision/pointnet_extractor.py'
    verify(p, POINT)
    from diffusion_policy_3d.model.vision import pointnet_extractor as pointnet
    if Path(pointnet.__file__).resolve() != p.resolve():
        raise ValueError('Unexpected DP3 source')
    return pointnet.PointNetEncoderXYZ(in_channels=3, out_channels=64,
                                       use_layernorm=True, final_norm='layernorm')


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(64,bias=False)
        self.dw = nn.Conv1d(64,64,3,dilation=d,groups=64,bias=False)
        self.mix = nn.Conv1d(64,64,1,bias=False)
        self.left = d*2

    def forward(self, x, valid):
        h = F.silu(self.norm(x.transpose(1,2)).transpose(1,2))*valid
        return (x+self.mix(self.dw(F.pad(h,(self.left,0)))))*valid


class Stream(nn.Module):
    def __init__(self, k, depth, floor):
        super().__init__()
        if floor not in (-8,-10,-16):
            raise ValueError('Missing calibrated log-power silence level')
        self.floor = float(floor)
        self.stem = nn.Conv1d(64,64,k,bias=False)
        self.blocks = nn.ModuleList(Residual(2**i) for i in range(depth))
        self.out = nn.Linear(512,64,bias=False)

    def forward(self,x,mask):
        valid = mask[:,None,:].repeat_interleave(x.size(-1)//mask.size(-1),-1).bool()
        # Mask only after centering. Left padding and digital silence must be
        # indistinguishable, including after the residual weights are trained.
        x = ((x-self.floor)/abs(self.floor)).masked_fill(~valid,0)
        x = self.stem(F.pad(x,(self.stem.kernel_size[0]-1,0)))*valid
        for block in self.blocks:
            x = block(x,valid)
        # Fixed-width bins. Do not expose valid-history length via a divisor or
        # make max depend on whether a zero is padding or received silence.
        x = x.unflatten(-1,(4,-1))
        avg,peak = x.mean(-1),x.amax(-1)
        return self.out(torch.cat([avg,peak],1).transpose(1,2).flatten(1))


class Fusion(nn.Module):
    def __init__(self, recipe):
        super().__init__()
        self.recipe = recipe
        if recipe['rgb']!='dino':
            raise ValueError('New policies require DINOv2-S/14')
        self.rgb = Spatial(recipe['rgb'])
        self.width = 128*len(recipe['views'])+recipe['dim']+len(recipe['goals'])
        self.keys = {'tokens','state'}
        if recipe['goals']:
            self.keys.add('goal')
        modes = recipe['extra']
        if recipe['point']=='point_mae':
            self.xyz = nn.Sequential(nn.Linear(768,64),nn.LayerNorm(64))
            self.keys.add('point_mae')
        elif 'xyz' in modes:
            self.xyz = xyz_encoder()
            self.keys.add('points')
        if 'touch' in modes:
            self.pad = nn.Linear(512,32)
            self.touch = nn.Sequential(nn.Linear(len(recipe['pads'])*32,64),nn.LayerNorm(64))
            self.keys.add('pads')
        if recipe['audio']=='atst_frame':
            self.audio = nn.Sequential(nn.Linear(768,64),nn.LayerNorm(64))
            self.keys.add('atst_frame')
        elif 'audio' in modes:
            self.fast = Stream(5,8,-8)
            self.slow = Stream(3,7,recipe['pitch_floor'])
            self.audio = nn.Sequential(nn.Linear(128,64,bias=False),nn.LayerNorm(64,bias=False))
            self.keys.update(('wide','pitch','valid'))
        self.width += 64*len(modes)

    def output_shape(self):
        return (self.width,)

    def forward(self,obs):
        if set(obs) != self.keys:
            raise ValueError(set(obs)^self.keys)
        out = [self.rgb(obs['tokens'])]
        if 'points' in obs:
            out.append(self.xyz(obs['points']))
        if 'point_mae' in obs:
            out.append(self.xyz(obs['point_mae']))
        if 'pads' in obs:
            out.append(self.touch(self.pad(obs['pads']).flatten(1)))
        if 'wide' in obs:
            a,b = self.fast(obs['wide'],obs['valid']),self.slow(obs['pitch'],obs['valid'])
            out.append(self.audio(torch.cat([a,b],-1)))
        if 'atst_frame' in obs:
            out.append(self.audio(obs['atst_frame']))
        out.append(obs['state'])
        if 'goal' in obs:
            out.append(obs['goal'])
        result = torch.cat(out,-1)
        if result.shape[1] != self.width:
            raise ValueError(result.shape)
        return result
