"""Load an EMA policy and run its raw-input replay without the training filesystem."""
import argparse
from pathlib import Path

import torch
import numpy as np
from paths import DP_COMMIT
from online import LivePolicy
from policy import build
from task_cache import HERE, backbones, load, sha, require, digest, source_lock


def runtime_lock():
    paths = [HERE/(name+'.py') for name in ('policy','online','deployment')]
    return dict(source_lock(), **{p.name:sha(p) for p in paths}, dp=DP_COMMIT)


def precision():
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False


def check_model(model, stats):
    with torch.no_grad():
        require(all(bool(torch.isfinite(v).all()) for v in model.state_dict().values()),
                'Nonfinite model parameters')
        for field in ('state','action'):
            values = model.normalizer[field].get_input_stats()
            for name in ('min','max'):
                require(values[name].detach().cpu().tolist()==stats[field][name],
                        'Mismatched normalization '+field+' '+name)


def load_policy(directory, *, expected_sha=None, allow_smoke=False):
    """Directory contains policy.pt and training.json. No manifest or probe required."""
    precision()
    directory = Path(directory)
    doc = load(directory/'training.json')
    path = directory/'policy.pt'
    require(sha(path)==doc['sha256'] and expected_sha in (None,doc['sha256']), 'Checkpoint SHA-256')
    ck = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    cfg = ck['config']
    require(doc==dict(config=cfg,completed=ck['step'],sha256=doc['sha256']), 'Receipt differs from checkpoint')
    require(cfg['runtime']==runtime_lock() and cfg['format']==1, 'Runtime changed')
    require(cfg['steps']==ck['step'] and (cfg['steps']==100000 or
            (allow_smoke and cfg['steps']==8)), 'Incomplete or nonproduction policy')
    require(cfg['scope']==('smoke' if ck['step']==8 else 'train'), 'Wrong run scope')
    stats = cfg['normalization']
    def endpoints(field):
        return torch.tensor([stats[field]['min'],stats[field]['max']],dtype=torch.float32)
    # Instantiate the shapes, then strictly restore every fitted normalizer tensor from EMA.
    model = build(cfg['recipe'],endpoints('state'),endpoints('action'))
    model.load_state_dict(ck['model'],strict=True)
    model.requires_grad_(False).eval()
    check_model(model,stats)
    return LivePolicy(model,**backbones(cfg['recipe']))


@torch.no_grad()
def replay(live, probe):
    """Exercise reset, both sides of the prefix boundary and one later chunk."""
    live.reset(seed=0,blank=probe.get('blank') if live.cfg['pads'] else None)
    result = []
    for i,ob in enumerate(probe['frames']):
        live.observe_tick(ob,tick=i)
        if i<5:
            result.append(live.act_step(sample_seed=73).tolist())
    require(live.replan_count==2, 'Prefix replay mismatch')
    result.extend(live.predict_chunk(sample_seed=75)[0].cpu().tolist())
    x = np.asarray(result)
    require(x.shape==(13,live.cfg['dim']) and np.isfinite(x).all(), 'Invalid replay actions')
    return result


def audit(root, variant, *, after, allow_smoke=False):
    root = Path(root)
    require((root/'features').exists()!=after, 'Wrong cache lifecycle stage')
    meta = load(root/'manifest.json')
    require(variant in meta['recipes'], 'Unknown configuration')
    path = root/variant
    doc = load(path/'training.json')
    cfg = doc['config']
    require(cfg['recipe']==meta['recipes'][variant] and cfg['variant']==variant and
            cfg['cache_sha256']==digest(meta) and cfg['frames']==meta['frames'] and
            cfg['probe_sha256']==sha(root/'probe.pt'), 'Evidence identity')
    live = load_policy(path,expected_sha=doc['sha256'],allow_smoke=allow_smoke)
    probe = torch.load(root/'probe.pt',weights_only=True,map_location='cpu')
    got = replay(live,probe)
    delta = float(np.abs(np.asarray(got)-np.asarray(cfg['reference_actions'])).max())
    require(delta==0., f'Action mismatch {delta}')
    return dict(variant=variant,policy_sha256=doc['sha256'],cache_sha256=digest(meta),
                max_abs=delta,steps=doc['completed'],after_cleanup=after,raw_frames=len(probe['frames']),
                sample_sha256=cfg['sample_sha256'],pid=__import__('os').getpid())


if __name__=='__main__':
    from task_cache import save_json
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('variant')
    parser.add_argument('--before',action='store_true')
    parser.add_argument('--allow-smoke',action='store_true')
    args = parser.parse_args()
    result = audit(args.root,args.variant,after=not args.before,allow_smoke=args.allow_smoke)
    print(result,flush=True)
    save_json(args.root/args.variant/('before.json' if args.before else 'after.json'),result)
