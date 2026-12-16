"""Replay the current PiPER experts, recording all four pads from solved MuJoCo contacts."""

import json
from aligned import LabView, lab_from_native
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from rose import render, look_at, lab_pose, FOV, WRIST_FOV, prepare_lab


def observe(model, d, pad_ids, step):
    w = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        for geom in c.geom:
            if geom not in pad_ids:
                continue
            mj.mj_contactForce(model, d, i, w)
            if w[0] <= 0:
                continue
            body = model.geom_bodyid[geom]
            p = d.xmat[body].reshape(3, 3).T @ (c.pos - d.xpos[body])
            j = pad_ids[geom]
            yield [step, j, 1000 * p[0], 1000 * p[2] * (-1 if j % 2 else 1), w[0]]


def frames07(kit, data):
    sys.path.insert(0, str(kit / "tasks/D07/temple-v3"))
    import run

    run.reset(int(data["seed"]))
    m, d = run.M, run.D
    for k, command in enumerate(data["action"]):
        yield m, d, data["x"][k], None
        prior = d.ctrl.copy()
        if not data["ramp"][k]:
            d.ctrl[:] = command
        for j in range(32):
            if data["ramp"][k]:
                d.ctrl[:] = prior + (command - prior) * ((j + 1) / 32.0)
            mj.mj_step(m, d)
        mj.mj_forward(m, d)


def frames08(kit, data, q):
    sys.path.insert(0, str(kit / "review3d/D08"))
    import layouts

    m = layouts.scene(data["offset_mm"])
    d = mj.MjData(m)
    pads = pad_geoms(m, ("L/", "R/"))
    last = []
    ref = data["ref1200"]
    vel = np.gradient(ref, 1 / 1200, axis=0)
    for k in range(len(ref) - 1):
        d.qpos[:16], d.qvel[:16] = ref[k], vel[k]
        mj.mj_step1(m, d)
        d.qfrc_applied[:16] = d.qfrc_bias[:16]
        if k % 40 == 0:
            yield m, d, q[k // 40], last
        mj.mj_step2(m, d)
        # step1 refreshes constraint indices without solving them. Sample forces only
        # after step2, before the next position update replaces the contact manifold.
        if k % 40 == 39:
            last = list(observe(m, d, pads, (k + 1) // 40))


def pad_geoms(model, arms):
    return {
        model.geom(a + "aloha_" + p + "_finger_grip_pad_col").id: j * 2 + k
        for j, a in enumerate(arms)
        for k, p in enumerate(("left", "right"))
    }


def capture(kit, code, path, dest):
    if mj.__version__ != "3.3.7" or code not in ("D07", "D08"):
        raise ValueError("Expected D07/D08 with MuJoCo 3.3.7")
    with np.load(path, allow_pickle=False) as src:
        data = {k: src[k] for k in src.files}
    wrists = np.asarray(json.loads(path.with_suffix(".json").read_text())["wrists"])
    if code == "D07":
        frames = frames07(kit, data)
        fixed = lab_pose()
        fov = [FOV, WRIST_FOV, WRIST_FOV]
        arms = ("left_", "right_")
    else:
        with np.load(path.with_name(path.stem + "-contacts.npz")) as aux:
            frames = frames08(kit, data, aux["q"])
        fixed = lab_pose()
        fov = [FOV, WRIST_FOV, WRIST_FOV]
        arms = ("L/", "R/")
    images, depths, poses, contacts = [], [], [], []
    transform = lab_from_native(code)
    max_err = 0.0
    renderer = None
    try:
        for i, (model, d, reference, last) in enumerate(frames):
            if renderer is None:
                pad_ids = pad_geoms(model, arms)
                if len(pad_ids) != 4:
                    raise ValueError("Missing PiPER contact pad")
                prepare_lab(model, code)
                renderer = mj.Renderer(model, height=224, width=224, max_geom=3000)
                view = LabView(renderer, transform) if code == "D08" else renderer
            err = np.max(np.abs(d.qpos[: len(reference)] - reference))
            if not np.isfinite(err) or err > 1e-7:
                raise ValueError(f"{code} replay drift at {i}: {err}")
            max_err = max(max_err, float(err))
            if i:
                contacts.extend(observe(model, d, pad_ids, i) if last is None else last)
            cameras = [fixed] + [
                transform @ look_at(eye / 1000, target / 1000, up) for eye, target, up in wrists[:, i]
            ]
            pair = [render(view, model, d, cam, angle) for cam, angle in zip(cameras, fov)]
            images.append(np.stack([x[0] for x in pair]))
            depths.append(np.stack([x[1] for x in pair]))
            poses.append(cameras)
            if i % 200 == 0:
                print(code, i, err, len(contacts), flush=True)
    finally:
        if renderer is not None:
            renderer.close()
    if not contacts:
        raise ValueError("No measured contact")
    with dest.open("xb") as f:
        np.savez_compressed(
            f,
            rgb=images,
            depth_mm=depths,
            T=poses,
            fov=fov,
            contacts=contacts,
            lab_from_native=transform,
            max_q_error=max_err,
            index=np.arange(len(images)),
        )


if __name__ == "__main__":
    capture(
        Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve(), Path(sys.argv[4]).resolve()
    )
