"""O02 exact 4 kHz insertion replay, including snap-through latch dynamics."""

from pathlib import Path
import math
import sys
import mujoco as mj
import numpy as np
from fixture_replay import contacts
from aligned import LabView
from rig import FOV, WRIST_FOV, lab_pose, look_at
from rose import prepare_lab, render


def capture(case, source, dest):
    import plant

    with np.load(source, allow_pickle=False) as z:
        a = z["trace"]
    trial = plant.Trial(plant.scene(case))
    m, d = trial.m, trial.d
    if len(a) != plant.TICKS or plant.HZ != 4000:
        raise ValueError("O02 incomplete replay")
    x, z, g, y = a[:, [1, 2, 3, 38]].T
    control = np.column_stack([x, y - g / 2 - 1, z + 24, x, y + g / 2 + 1, z + 24]) * 0.001
    ids = {m.geom("pad" + str(side)).id: j for j, side in enumerate((-1, 1))}
    # No initialized jaw poses before tick zero. Preserve its controls and start at t=1/30.
    ticks = np.arange(1, len(a) * 30 // 4000 + 1) * 4000 // 30
    choose = {k: i for i, k in enumerate(ticks[:-1])}
    rows = []
    loads = []
    max_err = 0.0
    for i, u in enumerate(control):
        d.qpos[9:15] = u
        d.qvel[8:14] = 0.0 if not i else (u - control[i - 1]) * 4000
        for j in range(2):
            d.qfrc_applied[6 + j] = trial.k[j] * math.tanh((d.qpos[7 + j] - trial.k[2 + j]) / 0.035)
        mj.mj_step(m, d)
        # xpos and xquat are the step's pre-integration pose, as in step.cpp.
        err = max(np.max(abs(d.xpos[1] - a[i, 4:7])), np.max(abs(d.xquat[1] - a[i, 7:11])))
        if not np.isfinite(err) or err > 1.0e-8:
            raise ValueError(f"O02 memory pose drift at {i}: {err}")
        max_err = max(max_err, float(err))
        if i + 1 in choose:
            rows.append(d.qpos.copy())
            observed = list(contacts(m, d, ids, choose[i + 1]))
            f = np.zeros(2)
            for _, pad, _, _, force in observed:
                f[pad] += force
            if not np.allclose(f, a[i, 15:17], rtol=1.0e-6, atol=1.0e-7):
                raise ValueError(f"O02 pad loads disagree at {i}")
            loads.extend(observed)
    print(len(a), len(rows), len(loads), max_err, flush=True)
    prepare_lab(m, "O02")
    for j in range(m.ngeom):
        g = m.geom(j)
        body = m.body(g.bodyid[0]).name
        if body == "memory":
            g.rgba[:3] = [0.13, 0.42, 0.25] if not g.name.startswith("ic") else [0.1, 0.14, 0.15]
        elif body.startswith("jaw"):
            g.rgba[:3] = [0.1, 0.11, 0.13]
        elif body.startswith("latch"):
            g.rgba[:3] = [0.82, 0.76, 0.55]
        else:
            g.rgba[:3] = [0.36, 0.4, 0.46]
    fixed = np.eye(4)
    fixed[0, 3] = 0.4
    # Place the long edge across the scene view, without changing native dynamics.
    fixed[:2, :2] = [[0, -1], [1, 0]]
    fov = [FOV, WRIST_FOV]
    images, depths, poses = [], [], []
    with mj.Renderer(m, height=224, width=224, max_geom=2000) as renderer:
        view = LabView(renderer, fixed)
        for q in rows:
            d.qpos[:] = q
            mj.mj_forward(m, d)
            center = d.geom_xpos[list(ids)].mean(0)
            wrist = look_at(center + [0.015, -0.104, 0.073], center, [0, 0, 1])
            cams = [lab_pose(), fixed @ wrist]
            pairs = [render(view, m, d, c, f) for c, f in zip(cams, fov)]
            images.append(np.stack([it[0] for it in pairs]))
            depths.append(np.stack([it[1] for it in pairs]))
            poses.append(cams)
    with dest.open("xb") as out:
        np.savez_compressed(
            out,
            rgb=images,
            depth_mm=depths,
            T=poses,
            fov=fov,
            contacts=loads,
            lab_from_native=fixed,
            decision_ticks=ticks,
            motor_controls=control,
            max_part_error=max_err,
            index=np.arange(len(rows)),
            state=np.asarray(rows)[:, 9:15],
            target=control[ticks[:-1]],
            hz=4000,
        )


if __name__ == "__main__":
    capture(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
