"""Scan the whole training catalog. Pass --sha for a full data-byte audit."""
import argparse
import json
from pathlib import Path
import h5py
import torch
from inputs import recipe, Episode
from paths import sealed_codes, sources, file_sha256


def check(code, sha=False):
    cfg=recipe(code)
    _, files=sources(code)
    count=frames=0
    for path,digest,seeds in files:
        if sha and file_sha256(path)!=digest:
            raise RuntimeError(f"Checksum mismatch {path}")
        with h5py.File(path,"r") as f:
            if len(f)!=len(seeds):
                raise ValueError(path)
            for name in sorted(f):
                g=f[name]
                ep=Episode(g,cfg)
                n=len(ep.state)
                if not (n and torch.isfinite(ep.state).all() and torch.isfinite(ep.action).all()):
                    raise ValueError((path,name))
                for v in cfg["views"]:
                    a=g["observation.images."+v]
                    if a.shape!=(n,224,224,3) or a.dtype!="uint8":
                        raise ValueError((path,v))
                if cfg['point'] and g['observation.sensors/pointcloud_fused:workspace/values'].shape!=(n,cfg["points"],6):
                    raise ValueError((path,"xyz"))
                for p in cfg['pads']:
                    a=g['observation.sensors/tactile_raw:'+p]
                    if len(a['values'])!=n or (code.startswith('T') and a['blank'].shape!=a['values'].shape[1:]):
                        raise ValueError((path,p))
                count+=1
                frames+=n
    return dict(files=len(files),episodes=count,steps=frames,sha=sha)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--sha",action="store_true")
    args=parser.parse_args()
    out={k:check(k,args.sha) for k in sealed_codes()}
    print(json.dumps(out,indent=2))
