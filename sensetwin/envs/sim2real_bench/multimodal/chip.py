"""Render recorded T01 states from an exact pickup run. Never advance a rejected simulator."""

import json
from itertools import islice
from pathlib import Path
import sys
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from rig import FOV, WRIST_FOV, lab_pose
from fr3_camera import verify_housing, wrist as wrist_pose
from rose import prepare_lab, render


def capture(case, path, dest):
    import run_batch as expert

    key, job = next(islice(expert.scenes(), case // 4, None))
    event = next(islice(expert.events(job), case % 4, None))
    verdict = json.loads(path.with_name("metrics.json").read_text())
    with np.load(path, allow_pickle=False) as z:
        q, cmd, q0 = z["qpos"], z["ctrl"], z["q0"]
        rows = SimpleNamespace(qpos=q, commands=cmd, poses=z["poses"])
        n = len(q) // 4
        contacts = z["contacts"]
        origin = str(z["platform"])
        if (
            str(z["pickup"]) != key
            or str(z["mujoco"]) != mj.__version__
            or str(z["numpy"]) != np.__version__
            or verdict["id"] != key
            or verdict["event"] != event.kind
            or verdict["policy"] != "touch"
            or not verdict["passed"]
            or int(z["prefix"]) != verdict["start"]
            or str(z["prefix_sha"]) != verdict["prefix_sha"]
            or expert.digest(rows, verdict["start"]) != verdict["prefix_sha"]
        ):
            raise ValueError("Unverified T01 pickup or mismatched event")
    # Original prefix checks must pass in the producing process. Repeat them on the recorded states.
    with np.load(expert.BASE / "pickup.npz", allow_pickle=False) as a:
        i = len(a[key]) * 4 - 1
        np.testing.assert_array_equal(q[i], a[key + "_q"])
        np.testing.assert_array_equal(cmd[i], a[key + "_ctrl"])
        trial = expert.Trial(job, donor=a[key])
    if len(cmd) != len(q) or not np.allclose(q0, trial.d.qpos, atol=1e-12, rtol=0):
        raise ValueError("Unexpected T01 source scene")
    m, d = trial.m, trial.d
    states = np.vstack([q0, q[3 : n * 4 - 1 : 4]])
    prepare_lab(m, "T01")
    for j in range(m.ngeom):
        g = m.geom(j)
        name = m.body(g.bodyid[0]).name
        if name == "table":
            g.rgba[:3] = [0.235, 0.25, 0.27]
        elif name.startswith("fr3_"):
            g.rgba[:3] = [0.81, 0.82, 0.8]
        elif name == "blackDish":
            g.rgba[:3] = [0.09, 0.12, 0.16]
        elif name == "whiteDish":
            g.rgba[:3] = [0.88, 0.86, 0.79]
        elif name in ("C", "N", "P"):
            g.rgba[:3] = [0.92, 0.58, 0.16]
    verify_housing(m, mj)
    flange = []
    hand = m.body("base").id
    rgb, depths, poses = [], [], []
    fov = [FOV, WRIST_FOV]
    with mj.Renderer(m, height=224, width=224, max_geom=3000) as renderer:
        for state in states:
            d.qpos[:] = state
            mj.mj_forward(m, d)
            np.testing.assert_array_equal(d.qpos, state)
            p, R = d.xpos[hand], d.xmat[hand].reshape(3, 3)
            flange.append(np.c_[R, p])
            wrist = wrist_pose(p, R)
            cams = [lab_pose(), wrist]
            views = [render(renderer, m, d, t, a) for t, a in zip(cams, fov)]
            rgb.append(np.stack([v[0] for v in views]))
            depths.append(np.stack([v[1] for v in views]))
            poses.append(cams)
    with dest.open("xb") as out:
        np.savez_compressed(
            out,
            rgb=rgb,
            flange=flange,
            depth_mm=depths,
            T=poses,
            fov=fov,
            contacts=contacts,
            max_q_error=float(np.max(abs(states[1:] - q[3 : n * 4 - 1 : 4]))),
            index=np.arange(n),
            robot=states[:, :15],
            origin=origin,
        )


if __name__ == "__main__":
    capture(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
