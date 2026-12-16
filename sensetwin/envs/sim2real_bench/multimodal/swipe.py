"""T05 120 Hz expert replay with measured pad contacts and grouped native controls."""

from pathlib import Path
import sys
from itertools import islice
from unittest.mock import patch
import numpy as np
import mujoco as mj
from rose import render, prepare_lab
from rig import FOV, WRIST_FOV, lab_pose, look_at


def capture(case, path, dest):
    import batch

    cfg = next(islice(batch.design("regular"), case, None))
    trial = batch.Swipe(cfg, "touch")
    m = trial.m
    with np.load(path, allow_pickle=False) as z:
        q, cmd = z["qpos"], z["ctrl"]
    with np.load(path.with_name("pad.npz"), allow_pickle=False) as z:
        initial = z["q0"]
    if not np.array_equal(initial, trial.d.qpos) or trial.nsub != 24 or batch.v1.FREQ != 120:
        raise ValueError("Mismatched T05 initial condition or control rate")
    n = len(q) // 4
    ids = dict(trial.pad_pairs)
    advance = mj.mj_step
    tick = 0
    contacts = []

    def step(model, d):
        nonlocal tick
        advance(model, d)
        tick += 1
        if tick % 96 or tick >= 96 * n:
            return
        for i, c in enumerate(d.contact):
            for geom in c.geom:
                if geom not in ids:
                    continue
                wrench = np.empty(6)
                mj.mj_contactForce(model, d, i, wrench)
                if wrench[0] <= 0:
                    continue
                body = model.geom_bodyid[geom]
                local = d.xmat[body].reshape(3, 3).T @ (c.pos - d.xpos[body])
                contacts.append([tick // 96, ids[geom], local[0] * 1000, local[2] * 1000 - 18.75, wrench[0]])

    with patch.object(mj, "mj_step", step):
        trial.run()
    if tick != len(q) * 24 or not np.array_equal(q, trial.qpos) or not np.array_equal(cmd, trial.commands):
        raise ValueError("T05 qpos/command drift")
    print(tick, n, len(contacts), flush=True)
    d = mj.MjData(m)
    prepare_lab(m, "T05")
    hand = m.body("base").id
    for j in range(m.ngeom):
        g = m.geom(j)
        body = m.body(g.bodyid[0]).name
        if body == "table":
            g.rgba[:3] = [0.235, 0.25, 0.27]
        elif body == "WhitePVC":
            g.rgba[:3] = [0.95, 0.93, 0.88]
        elif body.startswith("fr3_"):
            g.rgba[:3] = [0.81, 0.82, 0.80]
        elif body in ("Reader", "ReadHead"):
            g.group[0] = 0
            g.rgba[:3] = [0.13, 0.27, 0.37]
    states = np.vstack([initial, q[3 : n * 4 - 1 : 4]])
    rgb, z, poses = [], [], []
    fov = [FOV, WRIST_FOV]
    with mj.Renderer(m, height=224, width=224, max_geom=3000) as renderer:
        for row in states:
            d.qpos[:] = row
            mj.mj_forward(m, d)
            p, A = d.xpos[hand], d.xmat[hand].reshape(3, 3)
            wrist = look_at(p + A @ [0.09, 0, 0.06], p + A @ [0.0, 0.0, 0.215], A[:, 0])
            cameras = [lab_pose(), wrist]
            pairs = [render(renderer, m, d, t, a) for t, a in zip(cameras, fov)]
            rgb.append(np.stack([x[0] for x in pairs]))
            z.append(np.stack([x[1] for x in pairs]))
            poses.append(cameras)
    with dest.open("xb") as out:
        np.savez_compressed(
            out,
            rgb=rgb,
            depth_mm=z,
            T=poses,
            fov=fov,
            contacts=contacts,
            max_q_error=0.0,
            index=np.arange(n),
            robot=states[:, :15],
        )


if __name__ == "__main__":
    capture(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
