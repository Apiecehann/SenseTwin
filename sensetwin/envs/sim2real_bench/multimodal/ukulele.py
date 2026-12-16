"""Reproduce A05's recorded servo, contact and acoustic decisions in the pinned task environment."""

import base64
from copy import deepcopy
import json
from pathlib import Path
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

from rose import FOV, WRIST_FOV, lab_pose, render, prepare_lab

# The isolated task has its own rig.py, compiler and pinned engine wheel.
sys.path.remove(str(Path(__file__).resolve().parent))
del sys.modules["rig"]
import tune

tune.setup()
import rig as h
import tuning
import plectrum

d = h.d
mj = d.mj


def solve(source):
    """Record each force where the native Gear solver reads it, before the next step."""
    h.locked()
    if mj.__version__ != "3.12.0" or d.SUB != 24 or d.FPS != 30 or h.N != 1600:
        raise ValueError("Unexpected A05 environment")
    row = json.loads(source.with_suffix(".json").read_text())
    original = mj.mj_step
    samples = []
    tick = 0
    # Invert dynamics.hulls and the extra rotation in rig.gear about the TCP.
    orient = d.tuner(0, h.CANT)
    shift = np.array([0.006, 0, 0])

    def observe(model, state):
        nonlocal tick
        original(model, state)
        for k, c in enumerate(state.contact):
            side = int(max(c.geom))
            if min(c.geom) != 0 or side not in (1, 2):
                raise ValueError("Unexpected non-peg contact")
            w = np.empty(6)
            mj.mj_contactForce(model, state, k, w)
            if w[0] <= 0:
                continue
            b = state.body("ab"[side - 1])
            xyz = orient.T @ (b.xmat.reshape(3, 3).T @ (c.pos - b.xpos) + shift)
            samples.append([tick, side + 1, 1000 * xyz[0], (1 if side == 1 else -1) * 1000 * xyz[2], w[0]])
        tick += 1

    with patch.object(mj, "mj_step", observe):
        meta, trace = tuning.trial(row["seed"], row["offset"], row["mode"])
    if tick != d.SUB * d.END or json.loads(json.dumps(meta)) != row:
        raise ValueError("A05 decision, solver or score mismatch")
    with np.load(source, allow_pickle=False) as z:
        if z.files != list(trace) or not all(np.array_equal(z[k], v) for k, v in trace.items()):
            raise ValueError("A05 source replay mismatch")
    # Compare actual colliders with the original arm hull vertices.
    model = h.gear(row["config"]["friction"])
    state = mj.MjData(model)
    mj.mj_forward(model, state)
    for name, base in zip("ab", d.hulls(), strict=True):
        g = model.geom(name)
        mesh = g.dataid[0]
        i = model.mesh_vertadr[mesh]
        actual = (
            model.mesh_vert[i : i + model.mesh_vertnum[mesh]] @ state.geom_xmat[g.id].reshape(3, 3).T
            + state.geom_xpos[g.id]
        )
        check = (base + shift) @ d.rot("y", 0.62 - h.CANT).T - shift
        if len(check) != len(actual) or cKDTree(actual).query(check)[0].max() > 1e-7:
            raise ValueError("A05 contact hull transform mismatch")
    return trace, np.asarray(samples)


def fmt(values):
    return " ".join(map(str, np.asarray(values).ravel().tolist()))


def make_model():
    folder = d.PIP / "model"
    xml = ET.parse(folder / "piper_neote.xml").getroot()
    xml.find("compiler").set("meshdir", str(folder / "meshes"))
    world = xml.find("worldbody")
    (base,) = world
    world.remove(base)
    for prefix, pos in zip(("L/", "R/"), h.BASES[::-1]):
        arm = deepcopy(base)
        arm.set("pos", fmt(pos))
        for child in arm.iter():
            if "name" in child.attrib:
                child.set("name", prefix + child.get("name"))
        world.append(arm)

    parts = json.loads((h.BASE / "pieces.json").read_bytes())
    for label in ("body", "rest", "rotor", "pick"):
        mount = ET.SubElement(world, "body", name=label, mocap="true")
        # The corrected plectrum is a single tapered solid, expressed at its tip.
        if label == "pick":
            meshes = [(*plectrum.geometry(), [0.92, 0.86, 0.70])]
        else:
            meshes = [
                (
                    np.frombuffer(base64.b64decode(x["p"]), "<f4").reshape(-1, 3),
                    np.frombuffer(base64.b64decode(x["i"]), "<u4").reshape(-1, 3),
                    np.power(x["color"], 0.45),
                )
                for x in parts[label]
            ]
        for j, (xyz, tri, rgb) in enumerate(meshes):
            name = f"{label}-{j}"
            ET.SubElement(
                xml.find("asset"), "mesh", name=name, inertia="shell", vertex=fmt(xyz * 0.001), face=fmt(tri)
            )
            ET.SubElement(
                mount, "geom", type="mesh", mesh=name, rgba=fmt([*rgb, 1]), contype="0", conaffinity="0"
            )
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    prepare_lab(model, "A05")
    return model


def place(state, model, name, pos, rot):
    j = model.body(name).mocapid[0]
    state.mocap_pos[j] = pos
    state.mocap_quat[j] = Rotation.from_matrix(rot).as_quat()[[3, 0, 1, 2]]


def views(model, state, trace, i):
    track = trace["track"][i]
    pick = trace["pick"][i]
    state.qpos[:] = trace["q"][i]
    place(state, model, "body", h.place(d.ORIGIN), h.ROT @ d.AX)
    place(state, model, "rest", h.place(d.REST), h.ROT)
    place(state, model, "rotor", h.place(d.PEG), h.ROT @ d.AX @ d.rot("x", h.PHASE + track[0]))
    place(state, model, "pick", pick[:3, 3], pick[:3, :3])
    mj.mj_forward(model, state)
    poses = [lab_pose()]
    targets = (pick[:3, 3] + h.PICK_ROT @ h.PICK_TCP, h.place(h.CONTACT + track[3:6]))
    for prefix, tcp in zip(("L/", "R/"), targets):
        wrist = state.body(prefix + "aloha_gripper_link")
        solved = wrist.xpos + d.tcp * wrist.xmat.reshape(3, 3)[:, 0]
        if np.linalg.norm(solved - tcp) > 1e-7:
            raise ValueError(f"A05 tool position mismatch at {i}")
        sensor = state.camera(prefix + "wrist")
        pose = np.eye(4)
        pose[:3, 3] = sensor.xpos
        pose[:3, :3] = sensor.xmat.reshape(3, 3)
        poses.append(pose)
    return poses


def capture(source, dest):
    trace, samples = solve(source)
    model = make_model()
    state = mj.MjData(model)
    fov = [FOV, WRIST_FOV, WRIST_FOV]
    extrinsics, images, depths = [], [], []
    # State i is available to the next command, after the solver completed interval i.
    with mj.Renderer(model, height=224, width=224, max_geom=3000) as renderer:
        for i in range(1, d.END - 1):
            poses = views(model, state, trace, i)
            views_rgbd = [render(renderer, model, state, p, f) for p, f in zip(poses, fov)]
            images.append([v[0] for v in views_rgbd])
            depths.append([v[1] for v in views_rgbd])
            extrinsics.append(poses)
    np.savez(dest, rgb=images, depth=depths, pose=extrinsics, fov=fov, substeps=samples)


if __name__ == "__main__":
    capture(Path(sys.argv[1]), Path(sys.argv[2]))
