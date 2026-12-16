"""Observe the current A02 dispenser. Rigid grasp has no solved gripper forces."""

import json
from pathlib import Path
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.io import wavfile

from rose import FOV, WRIST_FOV, lab_pose, look_at, palette, prepare_lab, render
import pour
import robot

ph = pour.ph


def solve(source):
    pour.locked()
    if ph.mj is not mj or mj.__version__ != "3.12.0" or ph.HZ != 2000 or ph.RAD != 0.008:
        raise ValueError("Unexpected A02 build")
    row = json.loads(source.with_suffix(".json").read_text())
    before = mj.mj_step
    series, loads = [], []

    def observe(model, d):
        # Incoming controller target, bead centres and prescribed drive velocity.
        series.append(np.r_[d.qpos[:3], d.qpos[3:].reshape(6, 7)[:, :3].ravel(), d.qvel[:3]])
        before(model, d)
        f = np.zeros(2)
        for j, c in enumerate(d.contact):
            a, b = sorted(model.geom_bodyid[c.geom])
            if a not in (1, 2) or b < 3:
                continue
            w = np.empty(6)
            mj.mj_contactForce(model, d, j, w)
            f[a - 1] += w[0]
        loads.append(f)

    with patch.object(mj, "mj_step", observe):
        f, x, r = pour.episode(row["report"]["seed"], row["report"]["target"], False)
    score = pour.verify(f, x, r, "rebound")
    if not score["passed"] or json.loads(json.dumps(dict(score=score, report=r))) != row:
        raise ValueError("A02 decision or task score mismatch")
    hz, wave = wavfile.read(source.with_name("mic.wav"))
    with np.load(source, allow_pickle=False) as z:
        if (
            hz != 48000
            or not np.array_equal(wave, x)
            or not np.array_equal(z["pcm"], x)
            or not np.array_equal(z["frames"], f)
            or json.loads(str(z["report"])) != row["report"]
        ):
            raise ValueError("A02 audio or motion changed")
    series = np.asarray(series)
    if not np.array_equal(series[np.rint(np.arange(len(f)) * 2000 / 60).astype(int), :21], f):
        raise ValueError("Unverified A02 solver observations")
    # The native 60 Hz preview uses nearest-step samples. Causal exposure uses floor instead.
    ticks = np.arange(len(f) // 2) * 2000 // 30
    # Offline poses only. No claim of arm clearance from display meshes.
    poses = robot.solve(series[ticks, :21], fps=30, check=False)
    if poses["audit"]["residual_max"] >= 1e-5 or poses["audit"]["joint_margin_deg"] <= 0:
        raise ValueError("Invalid A02 offline arm pose")
    return dict(
        series=series, forces=np.asarray(loads), ticks=ticks, joints=poses["angles"], gap=poses["widths"]
    )


def make_model(xml):
    # Reuse only the Panda and 2F85 meshes. All task geometry comes from the current A02 solver.
    tree = ET.parse(xml).getroot()
    world = tree.find("worldbody")
    for node in list(world):
        if node.get("name") != "base":
            world.remove(node)
    for tag in ("actuator", "equality", "contact"):
        tree.remove(tree.find(tag))
    assets = tree.find("asset")
    used = {g.get("mesh") for g in world.iter("geom")}
    for mesh in list(assets):
        if mesh.get("name") not in used:
            assets.remove(mesh)
    origin = f"{ph.WORLD_X} {ph.WORLD_Y} 0"
    mount = ET.SubElement(world, "body", name="fixture", pos=origin, euler=f"0 0 {np.pi/2}")
    system = ET.fromstring(ph.build(ball_mass=pour.fixed.MASS))
    assets.extend(system.find("asset"))
    for node in system.findall("worldbody/body"):
        name = node.get("name")
        if name.startswith("bead"):
            node.remove(node.find("freejoint"))
            node.set("mocap", "true")
            world.append(node)
        else:
            mount.append(node)
    model = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    for j in range(model.ngeom):
        g = model.geom(j)
        name = model.body(g.bodyid[0]).name
        if name.startswith("bead"):
            g.rgba[:3] = [0.49, 0.54, 0.58]
        elif name == "steel":
            g.rgba[:3] = [0.71, 0.74, 0.77]
        elif name == "pour":
            g.rgba[:3] = [0.56, 0.72, 0.78]
        else:
            g.rgba[:3] = palette(g.name)
    prepare_lab(model, "A02")
    return model


def wrist(p, R):
    # The hand approaches from the side. Flange +X points down in the
    # upright grasp and would put the optical centre through the table.
    camera = look_at(p + R @ [-0.09, 0, 0.06], p + R @ [0, 0, 0.215], -R[:, 0])
    if camera[2, 3] <= 0:
        raise ValueError("A02 wrist below the workbench")
    return camera


def position(model, d, data, i):
    tick = data["ticks"][i]
    frame = data["series"][tick]
    d.qpos[:7] = data["joints"][i]
    d.qpos[7:13] = robot.arm.aperture(data["gap"][i])
    d.qpos[13:] = frame[:3]
    x, y, z = frame[3:21].reshape(-1, 3).T
    d.mocap_pos[:] = np.c_[ph.WORLD_X - y, ph.WORLD_Y + x, z]
    mj.mj_forward(model, d)
    target, bottle, gap = robot.targets(frame, i / 30, len(data["joints"]) / 30)
    hand = d.body("hand")
    pos, R = hand.xpos, hand.xmat.reshape(3, 3)
    if (
        np.linalg.norm(pos - target[:3, 3]) > 1e-5
        or np.linalg.norm(d.body("pour").xpos - bottle[:3, 3]) > 1e-7
        or abs(data["gap"][i] - gap) > 1e-8
    ):
        raise ValueError("A02 tool alignment mismatch")
    return [lab_pose(), wrist(pos, R)]


def capture(xml, source, dest):
    data = solve(source)
    model = make_model(xml)
    d = mj.MjData(model)
    fov = [FOV, WRIST_FOV]
    rgb, depth, poses = [], [], []
    with mj.Renderer(model, height=224, width=224, max_geom=2500) as renderer:
        for i in range(1, len(data["ticks"])):
            cameras = position(model, d, data, i)
            views = [render(renderer, model, d, p, f) for p, f in zip(cameras, fov)]
            rgb.append([v[0] for v in views])
            depth.append([v[1] for v in views])
            poses.append(cameras)
    np.savez(dest, **data, rgb=rgb, depth_mm=depth, T=poses, fov=fov)


if __name__ == "__main__":
    capture(*map(Path, sys.argv[1:]))
