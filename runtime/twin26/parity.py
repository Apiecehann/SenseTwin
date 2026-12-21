"""Compare training batches with an independently clocked live stream. No optimizer step."""
import argparse
import json
import h5py
import numpy as np
import torch

from encoders import FrozenRGB, Fusion
from inputs import Episode, frozen, recipe
from online import LivePolicy
from paths import sealed_codes, sources, ASSETS
import policy
import twin_touch


def stream(g,cfg,t):
    # Independent of inputs.read: Audio reset precedes stored step zero.
    index=t-int(cfg["phase"]=="post_action")
    def get(key,path=None):
        if index<0:
            return g["reset"][key][()]
        return g[path or ("observation.sensors/"+key+"/values")][index]
    obs=dict(state=get("state","observation.state"),
             images={k:get(k,"observation.images."+k) for k in reversed(cfg["views"])})
    if cfg["point"]:
        obs["pointcloud"]=get("pointcloud_fused:workspace")
    if cfg["pads"]:
        obs["tactile_raw"]={p:get("tactile_raw:"+p) for p in reversed(cfg["pads"])}
    if cfg["audio"]:
        for key in ("audio:mic","audio:pitch_narrow"):
            obs[key]=get(key)
    return obs


def compare(a,b,key):
    delta=(a.float()-b.float()).abs()
    tol={"tokens":(.008,.0001),"pads":(.0001,.0001),"fusion":(.002,.0002),"chunk":(.0005,.0001)}
    atol,mae=tol.get(key,(0,0))
    if a.shape!=b.shape or a.dtype!=b.dtype or not (delta.max()<=atol and delta.mean()<=mae):
        raise AssertionError((key,a.shape,b.shape,a.dtype,b.dtype,delta.max(),delta.mean()))
    return float(delta.max())


def run(code,g,rgb,touch,fuse,with_dp,*,cfg=None):
    if cfg is None:
        cfg=recipe(code,extra=None if fuse else [])
    ep=Episode(g,cfg)
    blank=None
    if cfg["pads"] and code.startswith("T"):
        blank=np.stack([g["observation.sensors/tactile_raw:"+p+"/blank"][:] for p in cfg["pads"]])
    goal=cfg["goals"][ep.goal] if cfg["goals"] else None
    cache=frozen(g,cfg,rgb,touch,0,5)
    report={}
    model=policy.build(cfg,ep.state,ep.action).eval() if with_dp else None
    online=LivePolicy(model,rgb,touch=touch)
    online.reset(blank=blank)
    enc=model.obs_encoder if with_dp else Fusion(cfg).cuda().eval()
    for t in range(5):
        ob=stream(g,cfg,t)
        if goal is not None:
            ob['goal']=goal
            if code=='A02':
                meta=json.loads(g.attrs['meta'])
                ob.update(instruction=meta['instruction'],goal_onehot=np.array(meta['goal_onehot'],dtype=np.float32))
        online.observe_tick(ob,tick=t)
        live=online.policy_inputs()
        batch=ep.batch([t],cache)
        offline=batch["obs"]
        assert live.keys()==offline.keys()
        torch.testing.assert_close(batch["action"][0,1],ep.action[t].cuda(),atol=0,rtol=0)
        for k in live:
            report[k]=max(report.get(k,0),compare(live[k],offline[k],k))
        def features(x):
            return enc({k:v.flatten(0,1) for k,v in x.items()})
        report["fusion"]=max(report.get("fusion",0),compare(features(live),features(offline),"fusion"))
        if with_dp and t==4:
            y=online.predict_chunk(sample_seed=710)
            torch.cuda.manual_seed(710)
            expected=policy.actions(model,offline)
            report["chunk"]=compare(y,expected,"chunk")
    if model is not None:
        with torch.enable_grad():
            model.train()
            loss=model.compute_loss(ep.batch([0,4],cache))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            grad=enc.rgb.heat.weight.grad
            if grad is None or not torch.isfinite(grad).all() or not grad.abs().max():
                raise ValueError("No gradient to DINO spatial head")
            if any(p.grad is not None or p.requires_grad for p in rgb.parameters()):
                raise ValueError("Backbone not frozen")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("codes",nargs="*")
    args=parser.parse_args()
    torch.manual_seed(209)
    rgb=FrozenRGB("dino").cuda()
    touch=None
    codes=args.codes or sealed_codes()
    for code in codes:
        if code[0] in "TO" and touch is None:
            touch=twin_touch.load(ASSETS)
        with h5py.File(sources(code)[1][0][0],"r") as f, torch.no_grad():
            for fuse in (False,True):
                result=run(code,f[sorted(f)[0]],rgb,touch,fuse,True)
                print(json.dumps(dict(code=code,fusion_mode=fuse,max_abs=result)),flush=True)
