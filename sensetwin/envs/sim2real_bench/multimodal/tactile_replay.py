"""Re-integrate the current PiPER decision stream. Verify every 720 Hz physical state."""

from __future__ import annotations

from itertools import islice
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import mujoco as mj

from aligned import LabView, lab_from_native
from piper import observe, pad_geoms
from rose import prepare_lab, render
from rig import FOV, WRIST_FOV, lab_pose, look_at


def wrist(d, link):
    # PiPER camera mount from the current D07/D08 trajectory exporter (metres).
    rot = d.xmat[link].reshape(3, 3)
    pos = d.xpos[link]
    return look_at(pos + rot @ [0.049, 0, 0.059], pos + rot @ [0.153, 0, 0], rot[:, 2])


def integrate(code, case, data):
    import policy

    sub = policy.SUB
    if sub != 24 or policy.HZ != 720:
        raise ValueError("Unexpected controller rate")
    q0 = data["q0" if code == "T06" else "initial"]
    ref = data["state"][:, : len(q0)]
    actions = data["commands" if code == "T06" else "action"]
    loads = data["forces"][:, :, 0] if code == "T06" else data["state"][:, 30:46:4]
    if len(ref) != len(actions) * sub:
        raise ValueError("Truncated state trace")
    contacts, models = [], []
    tick = 0
    max_err = 0.0
    advance = mj.mj_step

    def step(m, d):
        nonlocal tick, max_err
        if not models:
            models.append((m, pad_geoms(m, ("L/", "R/"))))
        advance(m, d)
        err = float(np.max(abs(d.qpos - ref[tick])))
        if not np.isfinite(err) or err > 1.0e-7:
            raise ValueError(f"Re-integration drift at tick {tick}: {err}")
        max_err = max(max_err, err)
        tick += 1
        if tick % sub == 0 and tick < len(ref):
            measured = list(observe(m, d, models[0][1], tick // sub))
            actual = np.zeros(4)
            for _, j, _, _, normal in measured:
                actual[j] += normal
            if not np.allclose(actual, loads[tick - 1], rtol=1.0e-6, atol=1.0e-7):
                raise ValueError(f"Pad loads disagree at tick {tick}")
            contacts.extend(measured)

    with patch.object(mj, "mj_step", step):
        if code == "T06":
            policy.run(next(islice(policy.configs(), case, None)), commands=actions)
        elif code == "T07":
            import batch

            policy.run(next(islice(batch.designs(), case, None)), replay=actions)
        else:
            raise ValueError(code)
    if tick != len(ref) or not contacts:
        raise ValueError("Incomplete control replay or absent pad forces")
    print(code, tick, len(contacts), max_err, flush=True)
    return models[0][0], np.vstack([q0, ref[sub - 1 : -1 : sub]]), contacts, max_err


def integrate_bottle(case, path):
    """Replay the original thread/contact solver including its nonstandard Jacobian."""
    import json
    import tempfile
    import loaded

    design = json.loads(Path(loaded.__file__).with_name("design.json").read_text())
    item = next(islice((it for it in design if it["split"] == "train"), case, None))
    if path.stem != item["case"] or loaded.HZ != 1200:
        raise ValueError("Unexpected T08 source case")
    q = np.load(path, allow_pickle=False)
    n = len(q) // 40
    contacts = []
    models = []
    tick = 0
    advance = mj.mj_step2

    def step(m, d):
        nonlocal tick
        if not models:
            models.append((m, pad_geoms(m, ("L/", "R/")), d.qpos.copy()))
        advance(m, d)
        if not np.array_equal(d.qpos, q[tick, 1:31]):
            raise ValueError(f"T08 qpos mismatch at {tick}")
        tick += 1
        if tick % 40 == 0 and tick < 40 * n:
            observed = list(observe(m, d, models[0][1], tick // 40))
            forces = np.zeros(4)
            for _, j, _, _, normal in observed:
                forces[j] += normal
            if not np.allclose(forces, q[tick - 1, 31:35], atol=1e-7, rtol=1e-6):
                raise ValueError(f"T08 contact mismatch at {tick}")
            contacts.extend(observed)

    with tempfile.TemporaryDirectory() as tmp, patch.object(mj, "mj_step2", step):
        loaded.run(item["case"], Path(tmp), **item["options"])
        for suffix in ("", "_grip", "_drive"):
            name = path.stem + suffix + ".npy"
            if not np.array_equal(np.load(path.with_name(name)), np.load(Path(tmp) / name)):
                raise ValueError(f"T08 replay mismatch in {name}")
    m, _, q0 = models[0]
    if tick != len(q) or not contacts:
        raise ValueError("Incomplete T08 or empty contacts")
    print("T08", tick, len(contacts), flush=True)
    return m, np.vstack([q0, q[39 : n * 40 - 1 : 40, 1:31]]), contacts, 0.0


def capture(code, case, path, dest):
    if code == "T08":
        m, states, contacts, err = integrate_bottle(case, path)
    else:
        with np.load(path, allow_pickle=False) as data:
            m, states, contacts, err = integrate(code, case, data)
    # These tasks distribute only group-3 geometry for the manipuland and table.
    # After dynamics verification expose just these objects, never the arm colliders.
    for i in range(m.ngeom):
        geom = m.geom(i)
        if geom.name == "table" or geom.name.startswith(
            ("tray_", "bag_", "lid_", "slider_", "ring_", "cap_", "bottle_")
        ):
            geom.group[0] = 0
            if geom.name.startswith("bottle_"):
                geom.rgba[:3] = [0.17, 0.40, 0.46]
            if geom.name.startswith("cap_"):
                geom.rgba[:3] = [0.76, 0.69, 0.46]
    prepare_lab(m, code)
    d = mj.MjData(m)
    links = [m.body(arm + "/aloha_gripper_link").id for arm in "LR"]
    fov = [FOV, WRIST_FOV, WRIST_FOV]
    rgb, z, poses = [], [], []
    with mj.Renderer(m, height=224, width=224, max_geom=3000) as renderer:
        transform = lab_from_native(code)
        if code == "T08":
            transform[0, 3] = 0.4
        view = LabView(renderer, transform)
        for i, q in enumerate(states):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            cameras = [lab_pose(), *(transform @ wrist(d, k) for k in links)]
            pairs = [render(view, m, d, t, a) for t, a in zip(cameras, fov)]
            rgb.append(np.stack([x[0] for x in pairs]))
            z.append(np.stack([x[1] for x in pairs]))
            poses.append(cameras)
            if i % 120 == 0:
                print(code, i, flush=True)
    with dest.open("xb") as out:
        np.savez_compressed(
            out,
            rgb=rgb,
            depth_mm=z,
            T=poses,
            fov=fov,
            contacts=contacts,
            lab_from_native=transform,
            max_q_error=err,
            index=np.arange(len(states)),
            robot=states[:, :16],
        )


if __name__ == "__main__":
    capture(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
