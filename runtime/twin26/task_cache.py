"""Build a task once. Retain the SHA-256 manifest after removing tensors."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time

import h5py
import torch
import twin_touch
from encoders import HERE, TOUCH, FrozenRGB, verify
from foundation import ATSTFrame, PointMAE
from inputs import Episode, recipe, sources, frozen, check_episode


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


def save_json(path, data):
    tmp = path.with_suffix('.json.part')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def load(path):
    return json.loads(path.read_bytes())


def source_lock():
    paths = [HERE/(n+'.py') for n in ('inputs', 'encoders', 'foundation', 'task_cache', 'paths', 'a02_index', 'a02_reader', 'a02_reset')]
    paths += [Path(twin_touch.__file__)]
    return {p.name: sha(p) for p in paths}


def configs(code, variants, history):
    require(len(variants) > 0 and len(set(variants)) == len(variants), 'Empty or duplicated configuration')
    result = {}
    for v in variants:
        if v == 'rgb':
            kw = {'extra': []}
        elif v == 'main':
            kw = {}
        elif v == 'atst':
            kw = {'audio': 'atst_frame'}
        elif v == 'mae':
            kw = {'point': 'point_mae'}
        elif v == 'foundation':
            kw = {}
            if code[0] in 'DO':
                kw['point'] = 'point_mae'
            if code[0] in 'AO':
                kw['audio'] = 'atst_frame'
            require(kw, 'No alternative backbone for this task')
        else:
            raise ValueError(v)
        result[v] = recipe(code, k=history, **kw)
    require(len(set(map(digest, result.values()))) == len(result), 'Identical recipes')
    return result


def backbones(cfg):
    return dict(rgb=FrozenRGB('dino').cuda(),
                touch=twin_touch.load(TOUCH) if cfg['pads'] else None,
                point_net=PointMAE().cuda() if cfg['point']=='point_mae' else None,
                audio_net=ATSTFrame().cuda() if cfg['audio']=='atst_frame' else None)


def combined(configurations):
    group = list(configurations.values())
    modes = sorted(set().union(*(c['extra'] for c in group)))
    # Only frozen encoders in the union. DP3 and TCN inputs are stored separately.
    return recipe(group[0]['code'], extra=modes, k=group[0]['history'],
                  point='point_mae' if any(c['point']=='point_mae' for c in group) else 'dp3',
                  audio='atst_frame' if any(c['audio']=='atst_frame' for c in group) else 'tcn')


class Writer:
    def __init__(self, folder, stack):
        self.folder, self.stack = folder, stack
        self.files = {}
        self.columns = {}
        self.hashes = {}

    def append(self, key, tensor, start):
        x = tensor.detach().cpu().contiguous().numpy()
        if key not in self.files:
            self.files[key] = self.stack.enter_context((self.folder/(key+'.bin')).open('xb'))
            self.columns[key] = dict(dtype=x.dtype.name, shape=[0,*x.shape[1:]])
            self.hashes[key] = hashlib.sha256()
        col = self.columns[key]
        require(col['shape']==[start,*x.shape[1:]] and col['dtype']==x.dtype.name, key+' discontinuity')
        data = memoryview(x).cast('B')
        require(self.files[key].write(data)==len(data), 'Short cache write')
        self.hashes[key].update(data)
        col['shape'][0] += len(x)


def build_cache(root, configurations, block=48):
    require(__debug__ and 0 < block <= 128, 'Invalid extraction settings')
    require(not (root/'manifest.json').exists(), 'Already built')
    folder = root/'features'
    folder.mkdir()
    cfg = combined(configurations)
    code = cfg['code']
    dataset, rows = sources(code)
    require(dataset == cfg['dataset'], 'Manifest changed')
    lock = source_lock()
    nets = backbones(cfg)
    episodes, cursor = [], 0
    t0 = time.monotonic()
    with ExitStack() as stack:
        writer = Writer(folder, stack)
        for path, expected, seeds in rows:
            path = Path(path)
            verify(path,expected)
            with h5py.File(path,'r') as h:
                require(len(h)==len(seeds), 'Shard count mismatch')
                for g in h.values():
                    for c in configurations.values():
                        check_episode(g,c)
                    ep = Episode(g,cfg)
                    n = len(ep.action)
                    require(n>0, 'Empty training demonstration')
                    record = dict(file=str(path), sha256=expected, group=g.name, start=cursor,
                                  length=n, goal=ep.goal)
                    episodes.append(record)
                    writer.append('state',ep.state,cursor)
                    writer.append('action',ep.action,cursor)
                    if any(c['point']=='dp3' for c in configurations.values()):
                        raw = ep if cfg['point']=='dp3' else Episode(g,next(c for c in configurations.values() if c['point']=='dp3'))
                        writer.append('points',raw.points,cursor)
                    if any(c['audio']=='tcn' for c in configurations.values()):
                        raw = ep if cfg['audio']=='tcn' else Episode(g,next(c for c in configurations.values() if c['audio']=='tcn'))
                        for key,x in zip(('wide','pitch'),raw.audio,strict=True):
                            require(torch.isfinite(x).all(), 'Nonfinite audio')
                            writer.append(key,x,cursor)
                    for start in range(0,n,block):
                        end = min(n,start+block)
                        features = frozen(g,cfg,start=start,end=end,**nets)
                        require(features.pop('contract')==(cfg,start,end,g.file.filename,g.name),
                                'Source/clock mismatch')
                        for key,x in features.items():
                            writer.append(key,x,cursor+start)
                    cursor += n
                    if len(episodes)==1 or len(episodes)%10==0:
                        print(code,len(episodes),cursor,round(time.monotonic()-t0,1),'s',flush=True)
    require(len(episodes)==len({(e['file'],e['group']) for e in episodes})==100, 'Expected 100 distinct demos')
    for key,col in writer.columns.items():
        require(col['shape'][0]==cursor, 'Truncated feature')
        col['sha256'] = writer.hashes[key].hexdigest()
        col['bytes'] = (folder/(key+'.bin')).stat().st_size
    require(source_lock()==lock, 'Source changed during extraction')
    meta = dict(format=1, code=code, dataset=dataset, recipes=configurations, frames=cursor,
                touch_sha=twin_touch.CHECKPOINT if cfg['pads'] else None,
                extraction=cfg, block=block, sources=lock, episodes=episodes, columns=writer.columns)
    save_json(root/'manifest.json',meta)
    print('BUILT',digest(meta),cursor,flush=True)
    return meta
