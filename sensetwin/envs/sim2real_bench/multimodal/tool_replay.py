"""O01 local tool. Replay the original controller and reuse its triangle soup in metric lab coordinates."""

from pathlib import Path
import sys
import json
import xml.etree.ElementTree as ET

import numpy as np
import mujoco as mj

from rose import prepare_lab, render, FOV, WRIST_FOV, look_at, lab_pose
import collect as task
import sensors

sensors.ROOT = task.V1


def verify(case, source):
    with np.load(source, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if (
            (task.task.HZ, task.task.BLOCK) != (2000, 20)
            or meta["version"] != task.signature()
            or meta["i"] != case
        ):
            raise ValueError("Unexpected O01 version or clock")
        e, controller = task.demo(case, record=True)
        n = e.j
        if (
            e.evaluate() != {k: meta[k] for k in e.evaluate()}
            or controller.reason != meta["stop"]
            or not meta["passed"]
            or n != len(z["controls"])
            or not np.array_equal(z["trace"], e.trace[:n, -1].astype("f"))
            or not np.array_equal(z["controls"], e.controls[:n])
            or not np.array_equal(z["pcm"], np.concatenate(e.sounds))
        ):
            raise ValueError("O01 solver replay or outcome mismatch")
    with np.load(source.parents[1] / "inputs" / source.name, allow_pickle=False) as z:
        for key, result in [
            ("state", e.history[:n, :2]),
            ("mel", e.history[:n, 3:]),
            ("force", e.history[:n, 2:3]),
            ("images", e.frames[: (n + 4) // 5]),
        ]:
            if not np.array_equal(result, z[key]):
                raise ValueError("O01 original observation mismatch: " + key)
        if not np.array_equal(e.controls[1:n, :2], z["actions"][:-1]):
            raise ValueError("O01 original actions are misaligned")
    return e.trace[:n].reshape(-1, 11), e.controls[:n], np.array(meta["work"])


def fmt(a):
    return " ".join(map(str, np.asarray(a).ravel().tolist()))


def model_from(tri):
    xml = ET.Element("mujoco")
    assets = ET.SubElement(xml, "asset")
    world = ET.SubElement(xml, "worldbody")
    # The four groups and colors are exactly the arrays consumed by the native crop renderer.
    if set(tri[:, 0]) != {0, 1, 2, 3} or tri.shape[1] != 13:
        raise ValueError("Invalid O01 triangle data")
    for group in range(4):
        node = ET.SubElement(world, "body", name=f"part{group}", mocap="true")
        rows = tri[tri[:, 0] == group]
        colors, index = np.unique(rows[:, 1:4], axis=0, return_inverse=True)
        for j, rgb in enumerate(colors):
            points = rows[index == j, 4:].reshape(-1, 3)
            verts, faces = np.unique(points, axis=0, return_inverse=True)
            name = f"mesh{group}_{j}"
            ET.SubElement(
                assets, "mesh", name=name, inertia="shell", vertex=fmt(verts * 0.001), face=fmt(faces)
            )
            ET.SubElement(
                node, "geom", mesh=name, type="mesh", rgba=fmt([*rgb, 1.0]), contype="0", conaffinity="0"
            )
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    prepare_lab(model, "O01")
    return model


def camera(state, work, trace, xy):
    # Same XYZ and two independent phase angles as fm/sensors.py and approach-v2/episode.py.
    state.mocap_pos[:] = work * 0.001
    state.mocap_pos[1:3, 2] += max(0, trace[2]) * 0.001
    tip = 0.001 * np.r_[work[:2] + xy, task.START_Z - trace[0] + trace[3]]
    state.mocap_pos[3] = tip
    half = np.pi * np.array([0.0, -trace[1], -trace[1], trace[8]])
    state.mocap_quat[:] = np.c_[np.cos(half), np.zeros((4, 2)), np.sin(half)]
    # Translation-only inspection mount. The source has no articulated wrist camera.
    return [lab_pose(), look_at(tip + [0.050, -0.021, 0.037], tip - [0, 0, 0.006], [0, 0, 1])]


def capture(case, source, dest):
    full, control, work = verify(case, source)
    model = model_from(np.load(task.V1 / "fixture.npz", allow_pickle=False)["tri"])
    state = mj.MjData(model)
    images, depth, poses = [], [], []
    fov = [FOV, WRIST_FOV]
    ticks = np.arange(1, len(control) * 30 // 100) * 2000 // 30
    with mj.Renderer(model, height=224, width=224, max_geom=2000) as renderer:
        for tick in ticks:
            cameras = camera(state, work, full[tick - 1], control[(tick - 1) // 20, 3:])
            mj.mj_forward(model, state)
            views = [render(renderer, model, state, p, f) for p, f in zip(cameras, fov)]
            images.append([x[0] for x in views])
            depth.append([x[1] for x in views])
            poses.append(cameras)
    np.savez(dest, rgb=images, depth_mm=depth, T=poses, fov=fov, ticks=ticks, solver=full, work=work)


if __name__ == "__main__":
    capture(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
