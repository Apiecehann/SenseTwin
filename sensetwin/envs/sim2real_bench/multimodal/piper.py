"""Replay the current PiPER experts, with RGB-D cameras. Pad helpers are for the tactile track."""

import json
from aligned import lab_from_native
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from rig import look_at, lab_pose, FOV, WRIST_FOV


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
        yield m, d, data["x"][k]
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
    ref = data["ref1200"]
    vel = np.gradient(ref, 1 / 1200, axis=0)
    for k in range(len(ref) - 1):
        d.qpos[:16], d.qvel[:16] = ref[k], vel[k]
        mj.mj_step1(m, d)
        d.qfrc_applied[:16] = d.qfrc_bias[:16]
        if k % 40 == 0:
            yield m, d, q[k // 40]
        mj.mj_step2(m, d)


def pad_geoms(model, arms):
    return {
        model.geom(a + "aloha_" + p + "_finger_grip_pad_col").id: j * 2 + k
        for j, a in enumerate(arms)
        for k, p in enumerate(("left", "right"))
    }


def capture(kit, code, asset, path, dest):
    from contextlib import ExitStack
    from subjects import render_subjects

    if mj.__version__ != "3.3.7" or code not in ("D07", "D08"):
        raise ValueError("Expected D07/D08 with MuJoCo 3.3.7")
    with np.load(path, allow_pickle=False) as src:
        data = {k: src[k] for k in src.files}
    track = json.loads(path.with_suffix(".json").read_text())
    wrists = np.asarray(track["wrists"])
    if code == "D07":
        frames = frames07(kit, data)
    else:
        with np.load(path.with_name(path.stem + "-contacts.npz")) as aux:
            frames = frames08(kit, data, aux["q"])
    fixed = lab_pose()
    fov = [FOV, WRIST_FOV, WRIST_FOV]
    images, depths, poses = [], [], []
    transform = lab_from_native(code)
    max_err = 0.0
    renderer = None
    with ExitStack() as stack:
        for i, (model, d, reference) in enumerate(frames):
            if renderer is None:
                renderer = stack.enter_context(render_subjects(asset, code, model, track, transform))
            err = np.max(np.abs(d.qpos[: len(reference)] - reference))
            if not np.isfinite(err) or err > 1e-7:
                raise ValueError(f"{code} replay drift at {i}: {err}")
            max_err = max(max_err, float(err))
            cameras = [fixed] + [
                transform @ look_at(eye / 1000, target / 1000, up) for eye, target, up in wrists[:, i]
            ]
            pair = renderer.capture(i, d, cameras, fov)
            images.append(np.stack([x[0] for x in pair]))
            depths.append(np.stack([x[1] for x in pair]))
            poses.append(cameras)
            if i % 200 == 0:
                print(code, i, err, flush=True)
    if renderer is None or len(images) != len(data["x"]):
        raise ValueError("Incomplete visual replay")
    with dest.open("xb") as f:
        np.savez_compressed(
            f,
            visual=json.dumps(renderer.info),
            rgb=images,
            depth_mm=depths,
            T=poses,
            fov=fov,
            lab_from_native=transform,
            max_q_error=max_err,
            index=np.arange(len(images)),
        )


if __name__ == "__main__":
    capture(
        Path(sys.argv[1]).resolve(), sys.argv[2], *[Path(arg).resolve() for arg in sys.argv[3:]]
    )
