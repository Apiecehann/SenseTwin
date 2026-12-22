"""Exercise real policy sensors and the terminal path, never an official layout."""
import json
import os
from pathlib import Path
import sys
import numpy as np
from adapter6 import LiveOmniAdapter
from sensetwin.envs.sim2real_bench import resolve_task


def run(i):
    root = Path(os.environ["SENSETWIN_OMNI7"])
    code = f"O0{i}"
    seed = 945
    scene = [0,619000,719000,319000,819000,919000][i] + seed
    for tier in ("omni7","reserve"):
        plan = json.loads((root.parent/tier/"omni7-seeds.json").read_bytes())["tasks"][code]
        if scene in plan["train"] + list(plan["test"].values()):
            raise ValueError("Reserved scene")
    env = LiveOmniAdapter.for_policy(resolve_task(code),"cuda:0")
    try:
        obs = env.reset(seed=seed)
        cmd = obs["state"].copy()
        for step in range(4):
            obs,done,_ = env.step(cmd)
            assert not done and obs["tactile_valid"]
            for key in ("pointcloud","state","tactile_raw","audio:mic","audio:pitch_narrow","audio:pcm48k"):
                assert np.isfinite(obs[key]).all()
            assert all(x.shape==(224,224,3) and x.std()>5 for x in obs["images"].values())
            assert obs["tactile_raw"].shape == (2 if i<=3 else 4,224,224,3)
            assert obs["audio:pcm48k"].shape==(1600,)
            np.testing.assert_allclose(obs["normal_load_N"]+obs["off_gel_N"],obs["physical_load_N"])
        _,done,info=env.finish()
        assert done and info["strict"] is False
        print(code,root.name,obs["tick"],list(obs["images"]),obs["pointcloud"].shape,"PASS",flush=True)
    finally:
        env.close()


if __name__=="__main__":
    for i in (list(map(int,sys.argv[1:])) or range(1,6)):
        run(i)
