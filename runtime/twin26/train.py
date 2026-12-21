"""Train one sealed task group. Default is a short engineering run."""
import argparse
import fcntl
import gc
import hashlib
import os
from pathlib import Path
import random
import subprocess
import sys

import h5py
import numpy as np
import torch
from diffusers.optimization import get_cosine_schedule_with_warmup

from task_cache import (HERE, backbones, build_cache, configs, digest, load, require,
                        save_json, sha)
from task_batches import Table, verify_cache
from deployment import LivePolicy, check_model, precision, replay, runtime_lock
from inputs import Episode, read
from policy import build, optimizer


def save_tensor(path, value):
    tmp = path.with_suffix('.pt.part')
    torch.save(value,tmp)
    tmp.replace(path)


def make_probe(root, meta):
    # A short raw prefix is evidence, not a feature cache. No simulator state or actions.
    cfg = meta['extraction']
    e = meta['episodes'][0]
    require(sha(e['file'])==e['sha256'], 'Probe source changed')
    with h5py.File(e['file'],'r') as h:
        g = h[e['group']]
        n = 5
        if cfg['audio']:
            hits = np.flatnonzero(read(g,cfg,'audio:pcm48k',0,e['length']).any(1))
            if len(hits):
                n = max(n,min(int(hits[0])+4,160,e['length']))
        def raw(key):
            return torch.from_numpy(read(g,cfg,key,0,n).copy())
        fields = dict(state=raw('state'))
        views = {k:raw(k) for k in cfg['views']}
        if cfg['audio']:
            for key in ('audio:mic','audio:pitch_narrow','audio:pcm48k'):
                fields[key] = raw(key)
        if cfg['point']:
            fields['pointcloud'] = raw('pointcloud_fused:workspace')
        probe = dict(frames=[],episode=e)
        if cfg['pads']:
            keys = ['tactile_raw:'+pad for pad in cfg['pads']]
            fields['tactile_raw'] = torch.stack([raw(k) for k in keys],1)
            if cfg['code'].startswith('T'):
                probe['blank'] = torch.from_numpy(np.stack([g['observation.sensors/'+k+'/blank'][:] for k in keys]))
        for i in range(n):
            frame = dict(images={k:v[i] for k,v in views.items()})
            frame.update({k:v[i] for k,v in fields.items()})
            if cfg['goals']:
                frame['goal'] = cfg['goals'][e['goal']]
            probe['frames'].append(frame)
    save_tensor(root/'probe.pt',probe)


def compare_boundaries(table, recipes):
    """Compare flattened gathers to the original per-episode loader at seams."""
    for e in table.meta['episodes'][:2]:
        with h5py.File(e['file'],'r') as h:
            for cfg in recipes.values():
                ep = Episode(h[e['group']],cfg)
                n = e['length']
                ids = torch.tensor([0,1,min(n-1,cfg['history']),n//2,n-1])
                if cfg['audio']=='tcn':
                    ids = torch.cat((ids,ep.audio[0].amax((1,2)).argmax().view(1)))
                # Use the same frozen tokens. Original Episode.batch independently
                # reads controls, goal, state, XYZ and spectra from the source.
                sub = {k:v[e['start']:e['start']+n] for k,v in table.data.items()
                       if k in ('tokens','pads','point_mae','atst_frame')}
                sub['contract'] = (cfg,0,n,*ep.source)
                ref = ep.batch(ids,sub)
                actual = table.gather(ids+e['start'],cfg)
                torch.testing.assert_close(actual,ref,rtol=0,atol=0,check_device=False)


def draws(frames, count, batch, trace):
    rng = torch.Generator().manual_seed(0)
    for _ in range(count):
        ids = torch.randint(frames,(batch,),generator=rng)
        trace.update(ids.numpy().tobytes())
        yield ids


def train_one(root, table, name, cfg, plan):
    precision()
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    out = root/name
    out.mkdir(exist_ok=True)
    meta = table.meta
    steps = plan['steps']
    # Per-task normalization over every aligned frame, never individual episodes.
    state,action = (table.data[k] for k in ('state','action'))
    stats = {k:dict(min=x.amin(0).tolist(),max=x.amax(0).tolist())
             for k,x in [('state',state),('action',action)]}
    config = dict(plan,recipe=cfg,variant=name,cache_sha256=digest(meta),frames=meta['frames'],
                  probe_sha256=sha(root/'probe.pt'),normalization=stats,placement=table.placement)
    if (out/'training.json').exists():
        prev = load(out/'training.json')['config']
        require(all(prev[k]==v for k,v in config.items()),'Resume configuration mismatch')
        return
    model = build(cfg,state,action).train()
    opt,ema = optimizer(model)
    sched = get_cosine_schedule_with_warmup(opt,500,100000)
    resume = out/'resume.pt'
    start = 0
    if resume.exists():
        old = torch.load(resume,weights_only=True,map_location='cpu',mmap=True)
        require(old['config']==config, 'Wrong resume checkpoint')
        model.load_state_dict(old['model'],strict=True)
        ema.averaged_model.load_state_dict(old['ema'],strict=True)
        opt.load_state_dict(old['opt'])
        sched.load_state_dict(old['sched'])
        start = ema.optimization_step = old['step']
        torch.set_rng_state(old['cpu'])
        torch.cuda.set_rng_state(old['gpu'])
        del old
    trace = hashlib.sha256()
    stream = draws(meta['frames'],steps,plan['batch'],trace)
    for _ in range(start):
        next(stream)
    for step,batch in enumerate(table.batches(cfg,stream),start+1):
        opt.zero_grad(set_to_none=True)
        loss = model.compute_loss(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(step)
        loss.backward()
        opt.step()
        sched.step()
        ema.step(model)
        if step==start+1 or step%100==0 or step==steps:
            print(name,'step',step,'loss',loss.item(),flush=True)
        if step<steps and (step==500 or step%2500==0):
            save_tensor(resume,dict(config=config,step=step,model=model.state_dict(),
                        ema=ema.averaged_model.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
                        cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()))
    require(ema.optimization_step==steps,'Interrupted training')
    deployed = ema.averaged_model.eval()
    check_model(deployed,stats)
    config['sample_sha256'] = trace.hexdigest()
    live = LivePolicy(deployed,**backbones(cfg))
    config['reference_actions'] = replay(live,torch.load(root/'probe.pt',weights_only=True,map_location='cpu'))
    path = out/'policy.pt'
    save_tensor(path,dict(config=config,model=deployed.state_dict(),step=steps))
    save_json(out/'training.json',dict(config=config,completed=steps,sha256=sha(path)))


def validate(root, recipes, plan, after):
    results = []
    for name in recipes:
        args = [sys.executable,'-Bu',str(HERE/'deployment.py'),str(root),name]
        if not after:
            args.append('--before')
        if plan['scope']=='smoke':
            args.append('--allow-smoke')
        subprocess.run(args,check=True)
        r = load(root/name/('after.json' if after else 'before.json'))
        require(r['after_cleanup']==after and r['steps']==plan['steps'] and r['max_abs']==0,
                'Failed policy replay')
        results.append(r)
    require(len({r['sample_sha256'] for r in results})==1 and
            len({r['cache_sha256'] for r in results})==1,'Unpaired sampling or cache')
    return results


def run(args, root):
    recipes = configs(args.code,args.variants,args.history)
    plan = dict(format=1,scope=args.mode,steps=8 if args.mode=='smoke' else 100000,
                batch=128,seed=0,hz=30,history=2,horizon=16,chunk=8,execute=4,inference_steps=100,
                demos=100,runtime=runtime_lock(),trainer=sha(__file__),reader=sha(HERE/'task_batches.py'),
                variants=args.variants,torch=str(torch.__version__),optimizer='AdamW',lr=1e-4,
                betas=[.95,.999],weight_decay=1e-6,warmup=500,cosine_steps=100000,ema_power=.75)
    ticket = root/'plan.json'
    if ticket.exists():
        require(load(ticket)==plan,'Run identity changed')
    else:
        require(not (root/'manifest.json').exists() or args.resume, 'Existing cache requires --resume')
        save_json(ticket,plan)
    manifest = root/'manifest.json'
    if not manifest.exists():
        build_cache(root,recipes)
    meta = verify_cache(root,recipes)
    make_probe(root,meta)
    table = Table(root,meta,args.placement)
    compare_boundaries(table,recipes)
    for name,cfg in recipes.items():
        train_one(root,table,name,cfg,plan)
        gc.collect()
        torch.cuda.empty_cache()
    del table
    gc.collect()
    torch.cuda.empty_cache()
    before = validate(root,recipes,plan,False)
    # Recheck all bytes and all model receipts before unlinking only these columns.
    require(meta==verify_cache(root,recipes) and load(ticket)==plan,'Changed during training')
    for r in before:
        out = root/r['variant']
        require(sha(out/'policy.pt')==r['policy_sha256'] and
                load(out/'training.json')['sha256']==r['policy_sha256'] and
                r['cache_sha256']==digest(meta),'Commit changed')
    save_json(root/'verified.json',before)
    folder = root/'features'
    for key in meta['columns']:
        (folder/(key+'.bin')).unlink()
    folder.rmdir()
    after = validate(root,recipes,plan,True)
    for a,b in zip(before,after,strict=True):
        require(a['policy_sha256']==b['policy_sha256'] and a['pid']!=b['pid'],'Reload evidence mismatch')
    save_json(root/'complete.json',dict(plan=plan,cache_sha256=digest(meta),before=before,after=after,
              manifest_sha256=sha(manifest),training_sha256={n:sha(root/n/'training.json') for n in recipes},
              cache_bytes=sum(v['bytes'] for v in meta['columns'].values()),frames=meta['frames']))
    print('COMPLETE',root,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('code')
    p.add_argument('--root',type=Path,required=True,help='Unique output directory for this task group')
    p.add_argument('--variants',nargs='+',default=['rgb','main'])
    p.add_argument('--history',type=int,choices=(60,120),default=60)
    p.add_argument('--placement',choices=('auto','gpu','mmap'),default='auto')
    p.add_argument('--mode',choices=('smoke','train'),default='smoke')
    p.add_argument('--resume',action='store_true')
    args = p.parse_args()
    require(__debug__ and torch.cuda.device_count()==1, 'Select exactly one GPU via CUDA_VISIBLE_DEVICES')
    root = args.root.resolve()
    if not args.resume:
        root.mkdir(parents=True)
    require(root.is_dir() and not (root/'complete.json').exists(),'Use an unfinished run directory')
    with (root/'group.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args,root)
