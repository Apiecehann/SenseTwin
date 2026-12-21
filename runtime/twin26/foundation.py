"""Frozen Point-MAE ShapeNet and ATST-Frame Small teacher for Twin26.

Only pooled frozen tokens are cached. Trainable 64-D projections live in Fusion.
Reference implementations and weight origins are pinned by setup_weights.py.
"""
from collections import deque
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from paths import MODELS as HERE
from encoders import verify,frozen_precision

POINT_SHA = '27ded932bb0a2625d5a8eb006df199b2578598c774aee6d86b985300b6a5fd20'
AUDIO_SHA = '1d85b290632dd26b8725f0ae73f53f990a898888cfc2c4794c3055a8130ff5f1'
AUDIO_WHEEL = '2354248848d06a9ae1e7a12165f800f0dda7df60ecac9fca892322b722b922c0'


def weights(module,name,digest,field,prefix):
    path = HERE/'weights'/name
    verify(path,digest)
    # Lightning also stores a NumPy scalar in the optimizer metadata.
    with torch.serialization.safe_globals([(np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.dtype,
                                           np.dtypes.Float64DType,np.dtypes.Float32DType]):
        obj = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    state = {k[len(prefix):]:v for k,v in obj[field].items() if k.startswith(prefix)}
    if field=='state_dict':
        h = obj['hyper_parameters']
        if tuple(h[k] for k in ['arch','patch_h','patch_w','nprompt'])!=('small',64,4,0):
            raise ValueError('ATST-Frame configuration')
    module.load_state_dict(state,strict=True)
    module.requires_grad_(False).eval()
    if not all(torch.isfinite(v).all() for v in module.state_dict().values()):
        raise ValueError('Nonfinite pretrained weights')


class Block(nn.Module):
    """Common inference-only 384-D, six-head pre-norm transformer block."""
    def __init__(self,eps):
        super().__init__()
        self.norm1 = nn.LayerNorm(384,eps=eps)
        self.norm2 = nn.LayerNorm(384,eps=eps)
        self.attn = nn.ModuleDict(dict(qkv=nn.Linear(384,1152,bias=False),proj=nn.Linear(384,384)))
        self.mlp = nn.ModuleDict(dict(fc1=nn.Linear(384,1536),fc2=nn.Linear(1536,384)))

    def forward(self,x):
        b,n,_ = x.shape
        q,k,v = self.attn.qkv(self.norm1(x)).view(b,n,3,6,64).permute(2,0,3,1,4)
        z = ((q@k.transpose(-1,-2))*.125).softmax(-1)@v
        x = x+self.attn.proj(z.transpose(1,2).reshape(b,n,384))
        return x+self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


def bounds(code):
    if code.startswith('D'):
        return [[-.18,-.58,-.025],[.855,.58,.62]]
    if not code.startswith('O'):
        raise ValueError('No XYZ in '+code)
    # Match cloud7.fused world-space box, expressed in the recorded base frame.
    base = [0.,0.,.004] if code<='O03' else [.155,.2825,.020]
    return (np.array([[-.145,-.675,-.002],[.815,.675,.65]])-base).tolist()


def normalize_xyz(points,cfg):
    if points.shape[1:]!=(cfg['points'],3) or not torch.isfinite(points).all():
        raise ValueError('Expected metric XYZ, no colors')
    x = points.float()
    if cfg['point_norm']=='sphere':
        x = x-x.mean(1,keepdim=True)
        r = x.norm(dim=-1).amax(1)[:,None,None]
        if (r<=1e-8).any():
            raise ValueError('Collapsed cloud')
        return x/r
    if cfg['point_norm']!='workspace' or cfg['bounds']!=bounds(cfg['code']):
        raise ValueError('Invalid workspace')
    lo,hi = x.new_tensor(cfg['bounds'])
    # Isotropic scaling preserves distances and translation. Never clip/remove points.
    return (x-(lo+hi)/2)/((hi-lo).norm()/2)


def group(x):
    # Deterministic farthest point sampling, starting with the point farthest
    # from the centroid. Squared differences avoid cancellation for close KNN.
    b,n,_ = x.shape
    rows = torch.arange(b,device=x.device)
    idx = (x-x.mean(1,keepdim=True)).square().sum(-1).argmax(1)
    nearest = x.new_full((b,n),torch.inf)
    centers = []
    for _ in range(64):
        c = x[rows,idx]
        centers.append(c)
        nearest = torch.minimum(nearest,(x-c[:,None]).square().sum(-1))
        idx = nearest.argmax(-1)
    centers = torch.stack(centers,1)
    dist = torch.cdist(centers,x,compute_mode='donot_use_mm_for_euclid_dist')
    knn = dist.topk(32,dim=-1,largest=False).indices
    return x[rows[:,None,None],knn]-centers[:,:,None],centers


class PointMAE(nn.Module):
    def __init__(self):
        super().__init__()
        def local(inc,hid,out):
            return nn.Sequential(nn.Conv1d(inc,hid,1),nn.BatchNorm1d(hid),nn.ReLU(),nn.Conv1d(hid,out,1))
        self.encoder = nn.ModuleDict(dict(first_conv=local(3,128,256),second_conv=local(512,512,384)))
        self.pos_embed = nn.Sequential(nn.Linear(3,128),nn.GELU(),nn.Linear(128,384))
        self.blocks = nn.ModuleDict(dict(blocks=nn.ModuleList(Block(1e-5) for _ in range(12))))
        self.norm = nn.LayerNorm(384)
        weights(self,'pretrain.pth',POINT_SHA,'base_model','module.MAE_encoder.')

    def tokens(self,patches,centers):
        x = self.encoder.first_conv(patches.flatten(0,1).transpose(1,2))
        x = torch.cat([x.amax(-1,keepdim=True).expand_as(x),x],1)
        x = self.encoder.second_conv(x).amax(-1).reshape(len(centers),64,384)
        pos = self.pos_embed(centers)
        for block in self.blocks.blocks:
            x = block(x+pos)
        return self.norm(x)

    @torch.no_grad()
    @frozen_precision()
    def forward(self,points,cfg):
        if self.training:
            raise RuntimeError('Frozen Point-MAE must run in eval mode')
        x = self.tokens(*group(normalize_xyz(points,cfg)))
        return torch.cat([x.mean(1),x.amax(1)],-1)


def pcm_windows(pcm,t,k):
    if pcm.dtype!=torch.int16 or pcm.ndim!=2 or pcm.size(1)!=1600 or k not in (60,120):
        raise ValueError('PCM16, 1600 samples per control tick')
    if t.min()<0 or t.max()>=len(pcm):
        raise IndexError('Invalid endpoint')
    ix = t[:,None]+torch.arange(1-k,1,device=pcm.device)
    return pcm[ix.clamp_min(0)].masked_fill((ix<0)[:,:,None],0).flatten(1)


class PcmRing:
    """Push the real reset block once, then one received PCM block every tick."""
    def __init__(self,k=60):
        if k not in (60,120):
            raise ValueError(k)
        self.k = k
        self.blocks = deque(maxlen=k+1)
        self.tick = -1

    def push(self,t,block):
        if t!=self.tick+1 or block.shape!=(1600,) or block.dtype!=torch.int16:
            raise ValueError('PCM timing or type')
        self.blocks.append(block.clone())
        self.tick = t

    def pair(self):
        if self.tick<0:
            raise ValueError('Missing reset')
        x = torch.stack(tuple(self.blocks))
        i = len(x)-1
        return pcm_windows(x,torch.tensor([max(i-1,0),i],device=x.device),self.k)


class ATSTFrame(nn.Module):
    def __init__(self):
        super().__init__()
        self.mask_embed = nn.Parameter(torch.empty(1,1,384))
        self.pos_embed = nn.Parameter(torch.empty(1,251,384))
        self.patch_embed = nn.ModuleDict(dict(patch_embed=nn.Linear(256,384)))
        self.blocks = nn.ModuleList(Block(1e-6) for _ in range(12))
        self.norm_frame = nn.LayerNorm(384,eps=1e-6)
        weights(self,'atstframe_small.ckpt',AUDIO_SHA,'state_dict','model.teacher.encoder.')
        deps = HERE/'upstream/deps'
        verify(HERE/'upstream/audio.whl',AUDIO_WHEEL)
        sys.path.insert(0,str(deps))
        try:
            import torchaudio
        finally:
            sys.path.pop(0)
        if not Path(torchaudio.__file__).resolve().is_relative_to(deps.resolve()):
            raise RuntimeError('Unexpected torchaudio')
        ta = torchaudio.transforms
        self.frontend = nn.Sequential(
            ta.Resample(48000,16000),
            ta.MelSpectrogram(16000,n_fft=1024,win_length=1024,hop_length=160,
                              f_min=60,f_max=7800,n_mels=64),
            ta.AmplitudeToDB(stype='power',top_db=80)).eval()

    def mel(self,pcm):
        if pcm.ndim!=2 or pcm.dtype!=torch.int16 or pcm.size(1) not in (96000,192000):
            raise ValueError('ATST needs one complete past window per endpoint')
        # B,1,F,T ensures the dB floor is independent for each example.
        db = self.frontend(pcm[:,None].float()/32768.)
        return (db+79.6482)/(50.6842+79.6482)*2.-1.

    def tokens(self,mel):
        # As in FrameAST.patch_embed, discard only an incomplete trailing patch.
        x = mel[:,0].unfold(-1,4,4).transpose(1,2).flatten(2)
        x = self.patch_embed.patch_embed(x)+self.pos_embed[:,1:1+x.size(1)]
        for block in self.blocks:
            x = block(x)
        return self.norm_frame(x)

    @torch.no_grad()
    @frozen_precision()
    def forward(self,pcm):
        if self.training:
            raise RuntimeError('Frozen ATST-Frame must run in eval mode')
        x = self.tokens(self.mel(pcm))
        return torch.cat([x.mean(1),x.amax(1)],-1)
