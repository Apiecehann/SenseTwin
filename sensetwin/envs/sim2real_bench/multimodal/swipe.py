"""T04/T05 FR3 expert replay with measured pad contacts and grouped native controls."""

from pathlib import Path
import sys
from itertools import islice
from unittest.mock import patch
import numpy as np
import mujoco as mj
from rose import render, prepare_lab
from rig import FOV, WRIST_FOV, lab_pose
from fr3_camera import verify_housing, wrist as wrist_pose


def pad_contacts(model, d, ids, decision):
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
            yield [decision, ids[geom], local[0] * 1000, local[2] * 1000 - 18.75, wrench[0]]


def replay_bulb(case, path):
    # The isolated T04 interpreter must import its own thread-v4/rig.py.
    # The render helpers have already bound the camera constants by value.
    if Path(sys.modules["rig"].__file__).resolve() != Path(__file__).with_name("rig.py").resolve():
        raise ImportError("Unexpected camera module")
    del sys.modules["rig"]
    import batch13 as expert

    trial = expert.Arm(next(islice(expert.schedule(), case, None)))
    m = trial.m
    initial = trial.d.qpos.copy()
    if abs(m.opt.timestep - 1 / 600) > 1e-10:
        raise ValueError("Unexpected T04 clock")
    with np.load(path, allow_pickle=False) as z:
        n = len(z["arm_rad"]) // 2
    advance = mj.mj_step
    tick = 0
    contacts = []

    def step(model, d):
        nonlocal tick
        advance(model, d)
        tick += 1
        if tick % 20 == 0 and tick < n * 20:
            contacts.extend(pad_contacts(model, d, trial.pads, tick // 20))

    with patch.object(mj, "mj_step", step):
        trial.execute()
        final, *args = expert.terminal(trial, "touch")
        checked = expert.record(trial, final, *args)
    with np.load(path, allow_pickle=False) as z:
        for key in ("arm_rad", "time_s", "pads", "command", "tip_mm", "xyzw", "obs", "tcp_mm", "grip_n"):
            if not np.array_equal(checked[key], z[key]):
                raise ValueError(f"T04 original trace mismatch in {key}")
    if tick != len(checked["time_s"]) * 10 or not contacts:
        raise ValueError("Incomplete T04 integration or no contacts")
    if not np.array_equal(m.body_pos, final.m.body_pos) or not np.array_equal(m.body_quat, final.m.body_quat):
        raise ValueError("Scene changed at T04 controller handoff")
    q = np.vstack([trial.joints, final.joints])
    cmd = np.vstack([trial.controls, final.controls])
    if not np.array_equal(q[:, :7], checked["arm_rad"]):
        raise ValueError("T04 arm state mismatch")
    print("T04", tick, len(q), len(contacts), flush=True)
    return m, np.vstack([initial, q[1 : n * 2 - 1 : 2]]), contacts, cmd


def replay_swipe(case, path):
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
        contacts.extend(pad_contacts(model, d, ids, tick // 96))

    with patch.object(mj, "mj_step", step):
        trial.run()
    if tick != len(q) * 24 or not np.array_equal(q, trial.qpos) or not np.array_equal(cmd, trial.commands):
        raise ValueError("T05 qpos/command drift")
    print(tick, n, len(contacts), flush=True)
    return m, np.vstack([initial, q[3 : n * 4 - 1 : 4]]), contacts, cmd


def capture(code, case, path, dest):
    if code == "T04":
        # Restore the camera module after the native policy imports its own rig.
        with patch.dict(sys.modules):
            m, states, contacts, cmd = replay_bulb(case, path)
    else:
        m, states, contacts, cmd = replay_swipe(case, path)
    n = len(states)
    d = mj.MjData(m)
    prepare_lab(m, code)
    verify_housing(m, mj)
    flange = []
    hand = m.body("base").id
    for j in range(m.ngeom):
        g = m.geom(j)
        body = m.body(g.bodyid[0]).name
        if body == "table":
            g.rgba[:3] = [0.235, 0.25, 0.27]
        elif body == "WhitePVC":
            g.rgba[:3] = [0.95, 0.93, 0.88]
        elif body == "bulb":
            g.rgba[:3] = [0.83, 0.52, 0.18]
        elif body == "socket":
            g.rgba[:3] = [0.82, 0.80, 0.74]
        elif body.startswith("fr3_"):
            g.rgba[:3] = [0.81, 0.82, 0.80]
        elif body in ("Reader", "ReadHead"):
            g.group[0] = 0
            g.rgba[:3] = [0.13, 0.27, 0.37]

    rgb, z, poses = [], [], []
    fov = [FOV, WRIST_FOV]
    with mj.Renderer(m, height=224, width=224, max_geom=3000) as renderer:
        for i, row in enumerate(states):
            if i % 300 == 0:
                print(code, i, flush=True)
            d.qpos[:] = row
            mj.mj_forward(m, d)
            p, A = d.xpos[hand], d.xmat[hand].reshape(3, 3)
            flange.append(np.c_[A, p])
            wrist = wrist_pose(p, A)
            cameras = [lab_pose(), wrist]
            pairs = [render(renderer, m, d, t, a) for t, a in zip(cameras, fov)]
            rgb.append(np.stack([x[0] for x in pairs]))
            z.append(np.stack([x[1] for x in pairs]))
            poses.append(cameras)
    with dest.open("xb") as out:
        np.savez_compressed(
            out,
            rgb=rgb,
            flange=flange,
            depth_mm=z,
            T=poses,
            fov=fov,
            contacts=contacts,
            max_q_error=0.0,
            index=np.arange(n),
            robot=states[:, :15],
            controls=cmd,
        )


if __name__ == "__main__":
    capture(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
