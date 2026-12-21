"""Read only train shards. One index means the observation before issuing action t."""
import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from collections import deque
import h5py
import numpy as np
import torch
from paths import sources, CODE, DATA, A02_ROOT
import a02_index
from encoders import HERE, verify, file_sha256, touch_tokens, DINO
from foundation import POINT_SHA,AUDIO_SHA,bounds,pcm_windows

GOALS = {'D03':['lower','upper'],'D04':['left','right'],'A02':a02_index.GOALS}
MODES = {'D':['xyz'],'T':['touch'],'A':['audio'],'O':['xyz','touch','audio']}

def calibrated_bins():
    # Audio48 scale48: seven adjacent bins around each partial, fill largest gaps.
    pool = [round(440*j*8192/48000)+i for j in range(1,6) for i in range(-3,4)]+[35,426]
    while len(pool)<64:
        pool.append(max(range(35,427),key=lambda i:min(abs(i-j) for j in pool)))
    return sorted(pool)


PITCH = calibrated_bins()


def recipe(code,rgb='dino',extra=None,k=60,*,point='dp3',audio='tcn',point_norm='workspace'):
    if rgb!='dino':
        raise ValueError('Only DINOv2-S/14 is registered for new runs')
    digest,_ = sources(code)
    return _config(code,digest,rgb,extra,k,point,audio,point_norm)


def _config(code,digest,rgb='dino',extra=None,k=60,point='dp3',audio='tcn',point_norm='workspace'):
    family = code[0]
    extra = MODES[family] if extra is None else extra
    modes = [x for x in MODES[family] if x in extra]
    if sorted(modes)!=sorted(extra) or k not in (60,120):
        raise ValueError((extra,k))
    if point not in ('dp3','point_mae') or audio not in ('tcn','atst_frame'):
        raise ValueError((point,audio))
    if point_norm not in ('workspace','sphere') or (point=='dp3' and point_norm!='workspace'):
        raise ValueError(point_norm)
    mae,atst = point=='point_mae',audio=='atst_frame'
    if (mae and 'xyz' not in modes) or (atst and 'audio' not in modes):
        raise ValueError('Missing requested modality')
    dual = code in 'A05 O04 O05 D06 D07 D08 T06 T07 T08'.split()
    views = ['scene','wrist_left','wrist_right'] if dual else ['scene','wrist']
    pads = [a+'pad_'+p for a in (['left_','right_'] if dual else ['']) for p in ('left','right')]
    post = family=='A'
    return dict(schema='enc_v1.2',code=code, rgb=rgb, extra=modes, dim=14 if dual else 8, views=views,
                pads=pads if 'touch' in modes else [], goals=GOALS.get(code,[]), dataset=digest,
                phase='post_action' if post else 'pre_action', history=k,
                vision_sha=DINO,point=point if 'xyz' in modes else None,
                audio=audio if 'audio' in modes else None,
                point_norm=point_norm if mae else None,bounds=bounds(code) if mae else None,
                point_sha=POINT_SHA if mae else None,audio_sha=AUDIO_SHA if atst else None,
                pitch_bins=(PITCH if post else list(range(1,65))) if 'audio' in modes and not atst else [],
                pitch_floor=-16 if post else -10, points=8192 if family=='D' else 512,
                xyz_frame='world' if family=='D' else 'base')


def check_pitch(cfg,attrs):
    if cfg['phase']=='post_action':
        bins = np.asarray(attrs['frequencies_hz'])*8192/48000
        ok = (np.array_equal(bins,cfg['pitch_bins']) and attrs['n_fft']==8192 and attrs['alignment']=='right')
    else:
        ok = attrs['bins']=='1..64' and attrs['nfft']==8192 and attrs['rate']==48000
    if not ok or attrs['hop']!=400:
        raise ValueError('Narrow spectrum calibration mismatch')


@lru_cache(maxsize=32)
def _train_index(code,dataset):
    """Manifest lookup for provenance only. Nothing here enters the observation."""
    if code=='A02' and dataset==a02_index.PREVIEW:
        return {p:(r['seed'],str(r['goal'])) for p,r in a02_index.preview(A02_ROOT,file_sha256).items()}
    digest,rows = sources(code)
    if digest!=dataset:
        raise ValueError('Training manifest changed')
    specs = {}
    goals = json.loads((CODE/'goals.json').read_bytes())
    for i,(path,_,seeds) in enumerate(rows):
        key = Path(path).resolve()
        if key in specs:
            raise ValueError('Duplicate shard in training manifest')
        if code=='A02':
            specs[key] = (seeds[0],str(1+i%3))
        elif code.startswith('D'):
            specs[key] = (seeds[0],goals.get(Path(path).relative_to(DATA).as_posix()))
        else:
            specs[key] = tuple(seeds)
    return specs


def _check_source(g,cfg):
    code = cfg['code']
    expected = _train_index(code,cfg['dataset']).get(Path(g.file.filename).resolve())
    if expected is None:
        raise ValueError('Shard not in training manifest for '+code)
    manifest = json.loads(g.file.attrs['manifest'])
    source = manifest['source']
    family = code[0]
    prefix = dict(D='3d',T='tac',A='aud',O='omni')[family]+'_'+code[1:]+'_'
    if not source['task_id'].startswith(prefix) or manifest['observation_phase']!=cfg['phase']:
        raise ValueError('Wrong task or observation phase')
    if family=='T':
        seed = int(g.attrs['layout_seed'])
        ok = (seed in expected and g.name==f'/episode_{seed:04d}' and
              source['code']==g.attrs['task']==code)
    else:
        meta = json.loads(g.attrs['meta'])
        ok = g.name=='/episode_0000'
        if family=='D':
            ok &= (source['code']==code and (source['episode'],meta.get('goal') or None)==expected)
        else:
            if code=='A02':
                a02_index.check_metadata(manifest,meta,expected[1])
                ok &= meta['seed']==expected[0] and cfg['goals']==a02_index.GOALS
            else:
                ok &= (meta['seed'],)==expected
            if family=='O':
                ok &= source['seed']==meta['seed'] and g.attrs['task_number']==int(code[1:])
            else:
                ok &= manifest['code']==code
    if not ok:
        raise ValueError('Episode identity differs from training manifest for '+code)


def check_episode(g,cfg):
    _check_source(g,cfg)
    views = sorted(k.split('.')[-1] for k in g if k.startswith('observation.images.'))
    if views!=cfg['views'] or g['action'].shape != g['observation.state'].shape or g['action'].shape[1]!=cfg['dim']:
        raise ValueError('Wrong camera set or robot')
    if cfg['audio']=='atst_frame':
        pcm = g['observation.sensors/audio:pcm48k/values']
        if pcm.shape!=(len(g['action']),1600) or pcm.dtype!=np.int16:
            raise ValueError('48 kHz PCM16 required')
    if cfg['audio']=='tcn':
        check_pitch(cfg,g['observation.sensors/audio:pitch_narrow/values'].attrs)
    if cfg['pads']:
        pads = sorted(k.split(':')[1] for k in g['observation.sensors'] if k.startswith('tactile_raw:'))
        if pads!=cfg['pads']:
            raise ValueError('Pad order')
    if cfg['goals']:
        return cfg['goals'].index(json.loads(g.attrs['meta'])['goal'])


def read(g,cfg,key,start,end):
    if not 0<=start<end<=len(g['action']):
        raise IndexError((start,end))
    if key in cfg['views']:
        path = 'observation.images.'+key
    elif key=='state':
        path = 'observation.state'
    elif key in ('audio:mic','audio:pitch_narrow','audio:pcm48k','pointcloud_fused:workspace') or key.startswith('tactile_raw:'):
        path = 'observation.sensors/'+key+'/values'
    else:
        raise KeyError(key)
    raw = g[path]
    if cfg['phase']=='pre_action':
        return raw[start:end]
    if start:
        return raw[start-1:end-1]
    return np.concatenate((g['reset'][key][()][None],raw[:end-1]),0)


def audio_table(g,cfg):
    n = len(g['action'])
    wide = read(g,cfg,'audio:mic',0,n)[...,0]
    slow = read(g,cfg,'audio:pitch_narrow',0,n)[...,0]
    if wide.shape!=(n,64,16) or slow.shape!=(n,64,4):
        raise ValueError('Audio shape')
    if not np.array_equal(wide[:-1,:,8:],wide[1:,:,:8]):
        raise ValueError('Discontinuous mic history')
    return torch.from_numpy(wide[:,:,8:].copy()),torch.from_numpy(slow)


def windows(wide,slow,t,cfg):
    k = cfg['history']
    ix = t[:,None]+torch.arange(1-k,1,device=t.device)
    def gather(x,floor):
        v = x[ix.clamp_min(0)].masked_fill((ix<0)[:,:,None,None],floor)
        return v.transpose(1,2).flatten(2)
    return dict(wide=gather(wide,-8),pitch=gather(slow,cfg['pitch_floor']),valid=(ix>=0).float())


class AudioRing:
    """Push exactly once per control tick, including non-replanning ticks."""
    def __init__(self,cfg):
        self.cfg = cfg
        self.q = deque(maxlen=cfg['history']+1)
        self.tick = -1

    def push(self,t,mic,pitch):
        if t!=self.tick+1 or mic.shape!=(64,16,1) or pitch.shape!=(64,4,1):
            raise ValueError('Dropped tick or sensor shape')
        if self.q and not torch.equal(self.q[-1][0],mic[:,:8,0]):
            raise ValueError('Shifted mel')
        self.q.append((mic[:,8:,0].clone(),pitch[:,:,0].clone()))
        self.tick = t

    def pair(self):
        if not self.q:
            raise ValueError('Missing reset')
        wide,slow = [torch.stack(x) for x in zip(*self.q)]
        t = torch.tensor([max(len(self.q)-2,0),len(self.q)-1],device=wide.device)
        return windows(wide,slow,t,self.cfg)


@torch.no_grad()
def frozen(g,cfg,rgb,touch,start,end,*,point_net=None,audio_net=None):
    check_episode(g,cfg)
    if rgb.name!=cfg['rgb'] or cfg['rgb']!='dino':
        raise ValueError('Wrong RGB backbone')
    frames = np.stack([read(g,cfg,v,start,end) for v in cfg['views']],1)
    z = {'tokens':rgb(torch.from_numpy(frames).cuda()).cpu()}
    if cfg['pads']:
        lo = max(start-3,0)
        pads = ['tactile_raw:'+p for p in cfg['pads']]
        raw = np.stack([read(g,cfg,p,lo,end) for p in pads],1)
        if cfg['code'][0]=='T':
            blank = np.stack([g['observation.sensors/'+p+'/blank'][:] for p in pads])
        else:
            blank = np.stack([read(g,cfg,p,0,1)[0] for p in pads])
        times = torch.arange(start-lo,end-lo,device='cuda')
        z['pads'] = touch_tokens(touch,torch.from_numpy(raw).cuda(),torch.from_numpy(blank).cuda(),times).cpu()
    if cfg['point']=='point_mae':
        if point_net is None:
            raise ValueError('Missing Point-MAE')
        def encode_xyz(i,j):
            xyz = read(g,cfg,'pointcloud_fused:workspace',i,j)[:,:,:3]
            return point_net(torch.from_numpy(xyz).cuda(),cfg).cpu()
        z['point_mae'] = torch.cat([encode_xyz(i,min(i+16,end)) for i in range(start,end,16)])
    if cfg['audio']=='atst_frame':
        if audio_net is None:
            raise ValueError('Missing ATST-Frame')
        k = cfg['history']
        lo = max(0,start-k+1)
        pcm = torch.from_numpy(read(g,cfg,'audio:pcm48k',lo,end)).cuda()
        times = torch.arange(start-lo,end-lo,device=pcm.device)
        z['atst_frame'] = torch.cat([audio_net(pcm_windows(pcm,t,k)).cpu() for t in times.split(32)])
    if not all(torch.isfinite(x).all() for x in z.values()):
        raise ValueError('Nonfinite frozen features')
    z['contract'] = (deepcopy(cfg),start,end,g.file.filename,g.name)
    return z


class Episode:
    """Prepare once per training episode. batch() requires no open HDF5 handles."""
    def __init__(self,g,cfg):
        self.cfg = deepcopy(cfg)
        self.source = (g.file.filename,g.name)
        self.goal = check_episode(g,cfg)
        self.action = torch.from_numpy(g['action'][:]).float()
        self.state = torch.from_numpy(read(g,cfg,'state',0,len(self.action))).float()
        if not torch.isfinite(self.state).all() or not torch.isfinite(self.action).all():
            raise ValueError('Nonfinite state or command')
        if cfg['point']=='dp3':
            raw = g['observation.sensors/pointcloud_fused:workspace/values']
            n = len(self.action)
            if raw.shape!=(n,cfg['points'],6) or raw.dtype!=np.float32:
                raise ValueError('Expected float32 XYZRGB')
            # Keep only metric XYZ. Bound staging memory even for D07.
            xyz = np.empty((n,cfg['points'],3),dtype=np.float32)
            for start in range(0,n,64):
                block = xyz[start:start+64]
                raw.read_direct(block,np.s_[start:start+len(block),:,:3])
                if not np.isfinite(block).all():
                    raise ValueError('Nonfinite point coordinates')
            self.points = torch.from_numpy(xyz)
        if cfg['audio']=='tcn':
            self.audio = audio_table(g,cfg)

    def batch(self,ids,cache,offset=0):
        cfg = self.cfg
        ids = torch.as_tensor(ids,dtype=torch.long)
        n = len(self.action)
        if ids.min()<0 or ids.max()>=n:
            raise IndexError(ids)
        seq = (ids[:,None]+torch.arange(-1,15)).clamp(0,n-1)
        t = seq[:,:2].flatten()
        if cache['contract']!=(cfg,offset,offset+len(cache['tokens']),*self.source):
            raise ValueError('Feature cache differs from episode, recipe or clock')
        if (t-offset).min()<0 or (t-offset).max()>=len(cache['tokens']):
            raise IndexError('Cache range')
        obs = {key:cache[key][t-offset] for key in (['tokens','pads'] if cfg['pads'] else ['tokens'])}
        obs['state'] = self.state[t]
        if cfg['goals']:
            obs['goal'] = torch.eye(len(cfg['goals']))[self.goal].expand(len(t),-1)
        for key in ('point_mae','atst_frame'):
            if key in (cfg['point'],cfg['audio']):
                if cache[key].shape!=(len(cache['tokens']),768):
                    raise ValueError('Wrong frozen token width')
                obs[key] = cache[key][t-offset]
        if cfg['audio']=='tcn':
            obs.update(windows(*self.audio,t,cfg))
        if cfg['point']=='dp3':
            obs['points'] = self.points.index_select(0,t)
        return {'obs':{key:x.unflatten(0,(-1,2)).cuda() for key,x in obs.items()},
                'action':self.action[seq].cuda()}
