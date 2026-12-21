"""Before training, compare both storage paths on the same paired samples."""
import argparse
from pathlib import Path
import hashlib
import torch

from task_batches import Table
from task_cache import load, require, save_json, digest
from train import compare_boundaries, draws


def compare(root):
    meta = load(root/'manifest.json')
    recipes = meta['recipes']
    mmap = Table(root,meta,'mmap')
    gpu = Table(root,meta,'gpu')
    compare_boundaries(mmap,recipes)
    trace = hashlib.sha256()
    idx = list(draws(meta['frames'],2,128,trace))
    idx[0][:6] = torch.tensor([0,1,meta['episodes'][1]['start']-1,meta['episodes'][1]['start'],
                               meta['frames']-2,meta['frames']-1])
    for cfg in recipes.values():
        for host,device in zip(mmap.batches(cfg,iter(idx)),gpu.batches(cfg,iter(idx)),strict=True):
            torch.testing.assert_close(host,device,rtol=0,atol=0)
    other = dict(next(iter(recipes.values())),dataset='stale')
    try:
        gpu.gather(idx[0],other)
    except ValueError:
        pass
    else:
        raise AssertionError('Accepted invalid recipe')
    report = dict(cache_sha256=digest(meta),max_abs=0,configs=list(recipes),batch=128,batches=2,
                  first_two_episodes_vs_reference=True,stale_rejected=True,first_last_seams=True)
    save_json(root/'batch_check.json',report)
    print(report)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    compare(p.parse_args().root)
