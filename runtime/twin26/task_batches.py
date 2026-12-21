"""One uniform draw per decision, with episode-local action and audio padding."""
from concurrent.futures import ThreadPoolExecutor
import math
import torch
from inputs import sources
from task_cache import combined, load, require, sha, source_lock


def verify_cache(root, recipes):
    m = load(root/'manifest.json')
    code = m['code']
    dataset,rows = sources(code)
    require(m['format']==1 and m['dataset']==dataset and m['recipes']==recipes and
            m['extraction']==combined(recipes) and m['sources']==source_lock(), 'Stale cache identity')
    episodes = m['episodes']
    require(len(episodes)==100 and len({(e['file'],e['group']) for e in episodes})==100,
            'Expected 100 training episodes')
    require([(e['file'],e['sha256']) for e in episodes]==
            [(str(p),h) for p,h,seeds in rows for _ in seeds], 'Wrong shard list')
    total = 0
    for e in episodes:
        require(e['length']>0 and e['start']==total, 'Clock gap')
        total += e['length']
    require(total==m['frames'], 'Wrong cache size')
    folder = root/'features'
    require(not folder.is_symlink() and set(folder.iterdir())==
            {folder/(key+'.bin') for key in m['columns']}, 'Unexpected cache paths')
    for key,spec in m['columns'].items():
        require(key in ('action','state','wide','pitch','pads','tokens','points','point_mae','atst_frame'),
                'Unexpected column')
        p = folder/(key+'.bin')
        dtype = getattr(torch,spec['dtype'])
        require(not p.is_symlink() and p.is_file() and spec['shape'][0]==total and
                p.stat().st_size==spec['bytes']==math.prod(spec['shape'])*dtype.itemsize
                and sha(p)==spec['sha256'], 'Corrupt column '+key)
    return m


class Table:
    def __init__(self, root, meta, placement):
        self.meta = meta
        self.data = {}
        self.size = sum(x['bytes'] for x in meta['columns'].values())
        room = torch.cuda.mem_get_info()[0] - 22*2**30
        if placement=='auto':
            placement = 'gpu' if self.size<room else 'mmap'
        require(placement in ('gpu','mmap') and (placement!='gpu' or self.size<room),
                'Insufficient device memory. Use mmap.')
        self.placement = placement
        self.device = 'cuda' if placement=='gpu' else 'cpu'
        for key,col in meta['columns'].items():
            x = torch.from_file(str(root/'features'/(key+'.bin')),shared=False,
                                size=math.prod(col['shape']),dtype=getattr(torch,col['dtype']))
            self.data[key] = x.view(col['shape']).to(self.device)
        self.starts = torch.tensor([e['start'] for e in meta['episodes']],device=self.device)
        self.ends = torch.tensor([e['start']+e['length']-1 for e in meta['episodes']],device=self.device)
        if meta['extraction']['goals']:
            labels = torch.tensor([e['goal'] for e in meta['episodes']],device=self.device)
            self.goals = torch.eye(len(meta['extraction']['goals']),device=self.device)[labels]
        print('Storage',placement,round(self.size/2**30,3),'GiB',flush=True)

    def gather(self, ids, cfg):
        require(cfg in self.meta['recipes'].values(), 'Recipe not in this task group')
        ids = ids.to(self.device)
        ep = torch.searchsorted(self.ends, ids)
        floor = self.starts[ep,None]
        seq = ids[:,None]+torch.arange(-1,15,device=self.device)
        seq = seq.maximum(floor).minimum(self.ends[ep,None])
        t = seq[:,:2]
        cols = ['tokens','state']
        if cfg['pads']:
            cols.append('pads')
        if cfg['point']:
            cols.append('points' if cfg['point']=='dp3' else 'point_mae')
        if cfg['audio']=='atst_frame':
            cols.append('atst_frame')
        obs = {k:self.data[k][t] for k in cols}
        if cfg['goals']:
            obs['goal'] = self.goals[ep,None].expand(-1,2,-1)
        if cfg['audio']=='tcn':
            ix = t[:,:,None]+torch.arange(1-cfg['history'],1,device=self.device)
            valid = ix >= floor[:,:,None]
            obs['valid'] = valid.float()
            for key,fill in [('wide',-8),('pitch',cfg['pitch_floor'])]:
                v = self.data[key][ix.maximum(floor[:,:,None])]
                v.masked_fill_(~valid[...,None,None],fill)
                obs[key] = v.transpose(2,3).flatten(3)
        return {'action':self.data['action'][seq], 'obs':obs}

    def batches(self, cfg, draws):
        if self.placement=='gpu':
            for ids in draws:
                yield self.gather(ids,cfg)
            return

        def transfer(b,fn):
            return dict(action=fn(b['action']),obs={k:fn(x) for k,x in b['obs'].items()})

        def stage(ids):
            return transfer(self.gather(ids,cfg),lambda x:x.pin_memory())

        # At most two random batches are resident in pinned host memory.
        it = iter(draws)
        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(stage,next(it))
            for ids in it:
                batch = job.result()
                job = pool.submit(stage,ids)
                yield transfer(batch,lambda x:x.cuda(non_blocking=True))
            yield transfer(job.result(),lambda x:x.cuda(non_blocking=True))
