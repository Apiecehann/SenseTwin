"""Real closed-loop integration test on an unreserved Omni scene, without fitting."""
import json
import os
from pathlib import Path

import h5py
import torch
from adapter6 import LiveOmniAdapter
from sensetwin.envs.sim2real_bench import resolve_task
from encoders import FrozenRGB
from inputs import Episode, recipe
from online import LivePolicy
from paths import ASSETS, sources
import policy
import twin_touch


def run(code,shadow=False):
    cfg=recipe(code)
    offset,limit={"O02":(719000,360),"O03":(319000,900)}[code]
    seed=945
    base=Path(os.environ["SENSETWIN_OMNI7"]).parent
    for tier in ("omni7","reserve"):
        plan=json.loads((base/tier/"omni7-seeds.json").read_bytes())["tasks"][code]
        assert offset+seed not in plan["train"]+list(plan["test"].values())
    torch.manual_seed(873)
    with h5py.File(sources(code)[1][0][0]) as f:
        ep=Episode(f["episode_0000"],cfg)
        model=policy.build(cfg,ep.state,ep.action).eval()
    window=LivePolicy(model,FrozenRGB("dino").cuda(),touch=twin_touch.load(ASSETS))
    window.reset(seed=seed)
    env=LiveOmniAdapter.for_policy(resolve_task(code),"cuda:0")
    try:
        obs=env.reset(seed=seed)
        hold=obs["state"].copy()
        for t in range(limit):
            window.observe_tick(obs,tick=t)
            if t%4==0:
                cmd=window.predict_chunk(sample_seed=500+t)[0,:4].cpu().numpy()
            obs,done,info=env.step(hold if shadow else cmd[t%4])
            if done:
                break
        if not done:
            obs,done,info=env.finish()
        assert done and info["command_protocol"]=="omni-issued-v9"
        print("outcome",info["outcome"],str(info["fem_failures"])[:300],flush=True)
        if info["outcome"]=="sensor_failure":
            raise RuntimeError(f"Sensor failure at frame {t+1}, exclude from policy scores")
        assert info["outcome"] in ("physical_failure","success","contact_failure"),(t+1,info["outcome"])
        print("physical terminal",t+1,info["failure"],info["metrics"].get("abort"),info["fem_fallback_frames"],flush=True)
        assert info["fem_fallback_frames"]==0 and t>=4
        if shadow:
            assert t+1==limit
        print(json.dumps(dict(shadow=shadow,scene=info["scene_seed"],frames=t+1,queries=t//4+1,
                              terminal=done,outcome=info["outcome"],untrained=True)))
    finally:
        env.close()


if __name__=="__main__":
    import sys
    run(sys.argv[1] if len(sys.argv)>1 else "O02","--shadow" in sys.argv)
