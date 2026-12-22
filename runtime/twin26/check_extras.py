"""Small real-source cross-track probes of the union encoder and pinned gather."""
from contextlib import ExitStack
import gc
from pathlib import Path
import tempfile
import argparse

import h5py
import torch
from inputs import Episode, check_episode, frozen, sources
from task_cache import Writer, backbones, combined, configs, require, save_json, verify
from task_batches import Table


def case(code,names):
    recipes = configs(code,names,60)
    cfg = combined(recipes)
    path,lock,_ = sources(code)[1][0]
    verify(path,lock)
    with h5py.File(path) as h, tempfile.TemporaryDirectory() as tmp:
        g = next(iter(h.values()))
        for recipe in recipes.values():
            check_episode(g,recipe)
        main = Episode(g,recipes['main'])
        n = min(5,len(main.action))
        frozen_data = frozen(g,cfg,start=0,end=n,**backbones(cfg))
        require(frozen_data.pop('contract')==(cfg,0,n,g.file.filename,g.name),'Source')
        fields = dict(frozen_data,state=main.state[:n],action=main.action[:n])
        if cfg['point']:
            fields['points'] = main.points[:n]
        if cfg['audio']:
            fields.update(wide=main.audio[0][:n],pitch=main.audio[1][:n])
        root = Path(tmp)
        folder = root/'features'
        folder.mkdir()
        with ExitStack() as stack:
            writer = Writer(folder,stack)
            for key,value in fields.items():
                writer.append(key,value,0)
        for key,col in writer.columns.items():
            col['bytes'] = (folder/(key+'.bin')).stat().st_size
        meta = dict(columns=writer.columns,recipes=recipes,extraction=cfg,
                    episodes=[dict(start=0,length=n,goal=main.goal)])
        table = Table(root,meta,'mmap')
        # Compare observations at real prefix endpoints. Future action padding
        # is checked on complete A05 trajectories in check_batches.py.
        ids = torch.tensor([0,1,n-1])
        for name,recipe in recipes.items():
            ep = main if name=='main' else Episode(g,recipe)
            ref = ep.batch(ids,dict(frozen_data,contract=(recipe,0,n,*ep.source)))
            got = next(table.batches(recipe,iter([ids])))
            torch.testing.assert_close(ref['obs'],got['obs'],rtol=0,atol=0)
            torch.testing.assert_close(ref['action'][:,1],got['action'][:,1],rtol=0,atol=0)
        return dict(task=code,source=lock,configs=names,frames=n,
                    shapes={k:list(v.shape) for k,v in fields.items()},mmap_observation_max_abs=0)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    result = []
    for code,names in [('D07',['rgb','main','mae']),('T01',['rgb','main']),
                       ('O05',['rgb','main','mae','atst','foundation'])]:
        result.append(case(code,names))
        print(result[-1],flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    save_json(args.output,result)
