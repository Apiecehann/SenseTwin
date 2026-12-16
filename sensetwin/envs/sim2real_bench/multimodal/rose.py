"""D05 sensor replay with the pinned 1200 Hz inverse-dynamics trajectory and MuJoCo 3.4."""

from __future__ import annotations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import CubicSpline
import mujoco as mj


from rig import FOV, WRIST_FOV, lab_pose, look_at
from lab import lab_visuals, prepare_lab
from studio import compose


def render(renderer, model, state, camera, fov):
    renderer.update_scene(state)
    lab_visuals(renderer.scene)
    near = model.stat.extent * model.vis.map.znear
    for eye in renderer.scene.camera:
        eye.pos[:] = camera[:3, 3]
        eye.forward[:] = -camera[:3, 2]
        eye.up[:] = camera[:3, 1]
        eye.frustum_center = 0
        eye.frustum_width = 0
        eye.frustum_top = near * np.tan(np.deg2rad(fov / 2))
        eye.frustum_bottom = -eye.frustum_top
    renderer.disable_depth_rendering()
    image = renderer.render().copy()
    renderer.enable_depth_rendering()
    z = compose(image, renderer.render(), camera, fov, near, model.stat.extent * model.vis.map.zfar)
    valid = np.isfinite(z) & (z > near) & (z < min(model.stat.extent * model.vis.map.zfar * 0.999, 65.0))
    return image, np.rint(np.where(valid, z, 0) * 1000).astype("u2")


def palette(name):
    if name == "table":
        return [0.38, 0.39, 0.40]
    if name.startswith("Vase"):
        return [0.78, 0.75, 0.69]
    if name.startswith("Rose"):
        return [0.98, 0.97, 0.91] if "Bloom" in name else [0.20, 0.37, 0.09]
    if name.startswith("panda") and name[-1] not in "067":
        return [0.85, 0.85, 0.84]
    return [0.12, 0.14, 0.15]


def observe_contacts(model, d, step):
    out = []
    force = np.zeros(6)
    for i in range(d.ncon):
        contact = d.contact[i]
        for side, label in enumerate(("left_pad", "right_pad")):
            pad = model.geom(label).id
            if pad not in contact.geom:
                continue
            mj.mj_contactForce(model, d, i, force)
            if force[0] <= 0:
                continue
            local = d.geom(pad).xmat.reshape(3, 3).T @ (contact.pos - d.geom(pad).xpos)
            out.append([step, side, local[0] * 1000, local[2] * 1000, force[0]])
    return out


def capture(xml: Path, source: Path, dest: Path):
    if mj.__version__ != "3.4.0":
        raise ValueError("D05 requires MuJoCo 3.4.0")
    with np.load(source, allow_pickle=False) as src:
        qref, initial, vase = src["qref"], src["rose"][0], src["vase"]
        actual, rose = src["x"], src["rose"][:-1]
    model = mj.MjModel.from_xml_path(str(xml))
    model.body("Vase").pos[:] = vase
    for i in range(model.ngeom):
        model.geom(i).rgba[:3] = palette(model.geom(i).name)
    prepare_lab(model, "D05")
    d = mj.MjData(model)
    d.qpos[:13] = qref[0]
    d.qpos[13:] = initial.ravel()
    mj.mj_forward(model, d)
    n = len(actual)
    if len(qref) != n + 1 or abs(model.opt.timestep - 1 / 1200) > 1e-10:
        raise ValueError("Unexpected D05 control or simulation rate")
    # Reproduce the controller in the team's fullarm/dynamics.py, with a separate
    # state for rendering so that mj_forward never disturbs solver warm-starts.
    spline = CubicSpline(np.arange(n + 1) / 30, qref, bc_type="clamped")
    q, v, acc = [spline(np.arange(n * 40 + 1) / 1200, i) for i in range(3)]
    rate = np.r_[[185.0] * 7, [250.0] * 6]
    bias = np.zeros(model.nv)
    torque = np.zeros_like(bias)
    observer = mj.MjData(model)
    wrist = np.asarray(json.loads(source.with_suffix(".json").read_text())["wrist"])
    fixed = lab_pose()
    fov = [FOV, WRIST_FOV]
    extrinsics = []
    images, depths, contacts = [], [], []
    max_err = 0.0
    with mj.Renderer(model, height=224, width=224, max_geom=2000) as renderer:
        for k in range(n * 40):
            if k % 40 == 0:
                i = k // 40
                err = np.max(abs(d.qpos - np.r_[actual[i], rose[i].ravel()]))
                if not np.isfinite(err) or err > 1e-7:
                    raise ValueError(f"D05 diverged at {i}: {err}")
                max_err = max(max_err, float(err))
                if i:
                    contacts.extend(observe_contacts(model, d, i))
                observer.qpos[:] = d.qpos
                mj.mj_forward(model, observer)
                cameras = [fixed, look_at(*wrist[i])]
                pair = [render(renderer, model, observer, pose, angle) for pose, angle in zip(cameras, fov)]
                images.append(np.stack([x[0] for x in pair]))
                depths.append(np.stack([x[1] for x in pair]))
                extrinsics.append(cameras)
                if i % 100 == 0:
                    print("D05", i, round(err, 10), len(contacts), flush=True)
            bias[:13] = acc[k] + rate**2 * (q[k] - d.qpos[:13]) + 2 * rate * (v[k] - d.qvel[:13])
            mj.mj_mulM(model, d, torque, bias)
            d.ctrl[:] = d.qfrc_bias[:13] + torque[:13]
            mj.mj_step(model, d)
    if not contacts:
        raise ValueError("No observed D05 pad forces")
    with dest.open("xb") as f:
        np.savez_compressed(
            f,
            rgb=images,
            depth_mm=depths,
            T=extrinsics,
            fov=fov,
            contacts=contacts,
            max_q_error=max_err,
            index=np.arange(n),
        )


if __name__ == "__main__":
    capture(*map(Path, sys.argv[1:]))
