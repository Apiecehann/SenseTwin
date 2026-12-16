"""Replay O05's native two-attempt fixture at 4 kHz with the original command stream."""

from pathlib import Path
from itertools import islice
import sys

import mujoco as mj
import numpy as np

from rig import FOV, WRIST_FOV, lab_pose, look_at
from rose import prepare_lab, render
from aligned import LabView


def microphone(forces, n):
    # Same three resonant contact groups as the native O05 decision window.
    # Use nominal resonances, no label or future-dependent gain normalization.
    total = n * 1600
    t = np.arange(240) / 4000
    wave = np.zeros(len(forces))
    for span, hz, scale in [(slice(1, 5), 485, 0.06), (slice(5, 7), 1440, 0.18), (slice(7, 10), 960, 0.1)]:
        load = forces[:, span].sum(1)
        ir = np.exp(-t / 0.013) * np.sin(2 * np.pi * hz * t)
        wave += scale * np.convolve(np.diff(load, prepend=load[0]), ir)[: len(load)]
    # Solved force 0 belongs to the end of the first physics tick.
    return np.repeat(np.r_[0.0, np.tanh(wave)], 12)[:total].astype("f")


def capture(case, source, dest):
    import batch as b

    scene, action, index, _ = next(islice(b.schedule("train"), case, None))
    with np.load(source, allow_pickle=False) as z:
        if (scene, action, index) != (int(z["scene"]), int(z["act"]), int(z["id"])):
            raise ValueError("Wrong retry schedule")
    ctx = b.prefix(scene, action)
    after, second, u2, f2 = b.branch(scene, ctx, b.CFG)
    first, f1 = ctx[-1], ctx[-2]
    u1 = b.command(b.draw(scene), action)
    controls = np.vstack([u1, u2])
    F = np.vstack([f1, f2])
    with np.load(source.parent / "data" / f"{index}-extra.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["qpos"], np.vstack([first, second[1:]]))
        np.testing.assert_array_equal(z["hands"], np.vstack([u1[::20, :28], u2[20::20, :28]]))
        np.testing.assert_array_equal(z["force"], np.vstack([f1[1:], f2[1:]]).reshape(-1, 20, 12).mean(1))
    m, d, _ = b.b.model(b.draw(scene))
    if abs(m.opt.timestep - 0.00025) > 1e-10 or np.any(np.ptp(controls[:, 14:28], axis=0)):
        raise ValueError("O05 rate or support fixture changed")
    start_time = float(d.time)
    n = len(controls) * 30 // 4000
    ticks = np.arange(n + 1) * 4000 // 30
    ids = {m.geom(a + f"f{k}grip_pad").id: 2 * j + k for j, a in enumerate(("L", "")) for k in range(2)}
    # The O05 hull is the PiPER hull rotated by pi around mesh Y. Its origin
    # is the asymmetric mesh centroid, not the centre of the optical face.
    mid = {}
    for geom in ids:
        mesh = m.geom_dataid[geom]
        a = m.mesh_vertadr[mesh]
        z = m.mesh_vert[a : a + m.mesh_vertnum[mesh], 2].astype(float)
        if not np.isclose(np.ptp(z), 0.025, atol=2.0e-6):
            raise ValueError("O05 pad dimensions changed")
        mid[geom] = 0.5 * (z.max() + z.min())
    choose = {k: j for j, k in enumerate(ticks[:-1])}
    states = []
    contacts = []
    for i, u in enumerate(controls):
        if i in choose:
            states.append(d.qpos.copy())
        d.qpos[22:] = u[:28]
        d.qvel[19:] = u[28:]
        mj.mj_step(m, d)
        k = i if i < len(u1) else i - len(u1)
        if k % 20 == 0:
            ref = (first if i < len(u1) else second)[k // 20]
            if not np.array_equal(d.qpos[:22], ref):
                raise ValueError(f"O05 drift at {i}")
        if i + 1 not in choose:
            continue
        measured = np.zeros(4)
        for ci, c in enumerate(d.contact):
            for geom in c.geom:
                if geom not in ids:
                    continue
                w = np.empty(6)
                mj.mj_contactForce(m, d, ci, w)
                if w[0] <= 0:
                    continue
                xyz = d.geom_xmat[geom].reshape(3, 3).T @ (c.pos - d.geom_xpos[geom])
                side = ids[geom]
                measured[side] += w[0]
                contacts.append(
                    [
                        choose[i + 1],
                        side,
                        (mid[geom] - xyz[2]) * 1000,
                        xyz[1] * (1000 if side % 2 == 0 else -1000),
                        w[0],
                    ]
                )
        if not np.allclose(measured, F[i, [3, 4, 1, 2]], atol=1.0e-7):
            raise ValueError(f"O05 unconfirmed loads at tick {i}")
    states = np.array(states)
    print(len(controls), n, len(contacts), flush=True)
    transform = np.eye(4)
    table = m.geom("table")
    transform[:3, 3] = [0.4, 0, -(table.pos[2] + table.size[2])]
    prepare_lab(m, "O05")
    for i in range(m.ngeom):
        g = m.geom(i)
        if g.name == "outer":
            g.group[0] = 5
        elif g.name == "b_cell":
            g.rgba[:3] = [0.85, 0.65, 0.26]
        elif g.name in ("b_nipple", "b_endcap", "pos", "neg"):
            g.rgba[:3] = [0.67, 0.68, 0.70]
        elif g.name != "table":
            g.rgba[:3] = [0.16, 0.21, 0.26]
    rgb, depth, poses = [], [], []
    fov = [FOV, WRIST_FOV, WRIST_FOV]
    observer = mj.MjData(m)
    with mj.Renderer(m, height=224, width=224, max_geom=3000) as renderer:
        view = LabView(renderer, transform)
        for q in states:
            observer.qpos[:] = q
            mj.mj_forward(m, observer)
            cameras = [lab_pose()]
            for arm in ("L", ""):
                pair = [m.geom(arm + f"f{j}grip_pad").id for j in (0, 1)]
                center = observer.geom_xpos[pair].mean(0)
                R = observer.geom_xmat[pair[0]].reshape(3, 3)
                # Camera offset lives in the first finger's local basis.
                cameras.append(transform @ look_at(center + R @ [0.07, -0.06, 0.12], center, R[:, 0]))
            pairs = [render(view, m, observer, t, a) for t, a in zip(cameras, fov)]
            rgb.append(np.stack([x[0] for x in pairs]))
            depth.append(np.stack([x[1] for x in pairs]))
            poses.append(cameras)
    with dest.open("xb") as out:
        np.savez_compressed(
            out,
            rgb=rgb,
            depth_mm=depth,
            T=poses,
            fov=fov,
            contacts=contacts,
            lab_from_native=transform,
            decision_ticks=ticks,
            motor_controls=controls[:, :28],
            finger_velocity=controls[:, 28:],
            force_stream=F,
            pcm=microphone(F, n),
            origin_s=start_time,
            index=np.arange(n),
            state=states[:, 22:],
            target=controls[ticks[:-1], :28],
            hz=4000,
        )


if __name__ == "__main__":
    capture(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
