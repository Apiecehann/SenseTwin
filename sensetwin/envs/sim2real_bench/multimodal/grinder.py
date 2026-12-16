"""A04 mill-v2 visualization and IK driven by the locked current recording."""

import json
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import trimesh

from rose import FOV, WRIST_FOV, lab_pose, look_at, palette, prepare_lab, render

import run_mill as w
import arm


def reproduce(source, work):
    """Recompute both listener histories and their original score, without starting another case."""
    w.locked()
    row = json.loads(source.with_name("episode.json").read_text())
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        target = Path(tmp)
        w.build(row["seed"], row["drift"], target)
        if row != json.loads((target / "episode.json").read_text()):
            raise ValueError("A04 verdict mismatch")
        for name in ("previous.npz", "current.npz"):
            with (
                np.load(source.with_name(name), allow_pickle=False) as original,
                np.load(target / name, allow_pickle=False) as replay,
            ):
                if set(original.files) != set(replay.files) or any(
                    not np.array_equal(replay[k], original[k]) for k in original.files
                ):
                    raise ValueError(f"A04 replay differs from {name}")
    with np.load(source, allow_pickle=False) as data:
        button = data["button"]
    cmd = row["current"]["command"]
    if cmd is None or not np.array_equal(button, [w.m.press(i, cmd) for i in range(len(button))]):
        raise ValueError("A04 button command mismatch")
    return cmd, button


def kinematics(button, cmd):
    """Use the exact mill-v2 episodes.pose approach, withdrawal and fixed 17 mm gap."""
    q = arm.rests.copy()
    joints = []
    for i, (s, z, force, active) in enumerate(button):

        def u(l, r):
            return float(w.m.ease((i - l) / (r - l)))

        end = cmd + w.m.LATENCY
        away = 1 - u(9, 58) + u(end + 17, end + 73)
        raised = u(9, 38) - u(39, 62) + u(end + 12, end + 36) - u(end + 35, end + 73)
        center = (
            np.array([436.0, 0.0, 174.721 - s])
            + np.array([-98.0, -102.0, 111.0]) * away
            + [0, 0, 29 * raised]
        )
        target = arm.hand(center * 0.001, arm.rx(np.pi), 0.017)
        q, _ = arm.ik(target, q)
        if np.linalg.norm(arm.delta(arm.fk(q)[-1], target)[:3]) >= 1e-5:
            raise ValueError(f"A04 IK mismatch at frame {i}")
        joints.append(q)
    if np.max(np.abs(np.diff(joints, axis=0))) * 30 >= 1:
        raise ValueError("A04 IK speed exceeds mill-v2 check")
    return np.asarray(joints)


def numbers(x):
    return " ".join(map(str, np.asarray(x).ravel().tolist()))


def model_from(robot, glb):
    # Same Panda, 2F85 and Xense geometry as the arm module. Only keep the robot.
    xml = ET.parse(robot).getroot()
    world = xml.find("worldbody")
    for n in list(world):
        if n.get("name") != "base":
            world.remove(n)
    for tag in ("actuator", "equality", "contact"):
        xml.remove(xml.find(tag))
    assets = xml.find("asset")
    used = {g.get("mesh") for g in world.iter("geom")}
    for mesh in list(assets):
        if mesh.get("name") not in used:
            assets.remove(mesh)
    # mill-v2 empty.glb contains the exact housing and button, without the display-only beans.
    # Mesh coordinates are local Y-up metres. The task defines group origins in world coordinates.
    mill = trimesh.load_scene(glb, process=False, merge_primitives=False)
    for label in ("base", "lid", "bowl", "button"):
        group = ET.SubElement(world, "body", name="mill_" + label, pos=".436 0 0")
        if label == "button":
            group.set("mocap", "true")
        parts = [(k, v) for k, v in mill.geometry.items() if k.split("_")[0] == label]
        if not parts:
            raise ValueError(f"Missing mill part {label}")
        for key, piece in parts:
            vertices = piece.vertices[:, [0, 2, 1]] * [1, -1, 1]
            key = "mill_" + key
            rgb = np.power(piece.visual.material.baseColorFactor[:3].astype(float) / 255, 0.45)
            ET.SubElement(
                assets, "mesh", name=key, vertex=numbers(vertices), face=numbers(piece.faces), inertia="shell"
            )
            ET.SubElement(
                group,
                "geom",
                type="mesh",
                mesh=key,
                name=key,
                rgba=numbers([*rgb, 1.0]),
                contype="0",
                conaffinity="0",
            )
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    for j in range(model.ngeom):
        g = model.geom(j)
        if not g.name.startswith("mill_"):
            g.rgba[:3] = palette(g.name)
    prepare_lab(model, "A04")
    return model


def position(model, state, q, travel):
    state.qpos[:7] = q
    state.qpos[7:] = arm.aperture(0.017)
    state.mocap_pos[0] = [0.436, 0, -0.001 * travel]
    mj.mj_forward(model, state)
    hand = state.body("hand")
    pos, R = hand.xpos, hand.xmat.reshape(3, 3)
    if not np.allclose(arm.fk(q)[-1], arm.pose(pos, R), atol=1e-7, rtol=0):
        raise ValueError("Panda and Xense model mismatch")
    # Rigid camera transform inferred from the D05 flange and verified on its 555 frames.
    wrist = look_at(pos + R @ [0.09, 0, 0.06], pos + R @ [0, 0, 0.215], R[:, 0])
    return [lab_pose(), wrist]


def pad_clearance_mm(model, state):
    """Minimum pad-box height above the highest button vertex, irrespective of lateral overlap."""

    def bottom(name):
        g = state.geom(name)
        return g.xpos[2] - abs(g.xmat.reshape(3, 3)[2]) @ model.geom(name).size

    top = -np.inf
    for j in range(model.ngeom):
        g = model.geom(j)
        if g.name.startswith("mill_button"):
            k = g.dataid[0]
            start = model.mesh_vertadr[k]
            vertices = model.mesh_vert[start : start + model.mesh_vertnum[k]]
            top = max(
                top, float((vertices @ state.geom_xmat[j].reshape(3, 3)[2]).max() + state.geom_xpos[j, 2])
            )
    return 1000 * (min(bottom("left_pad"), bottom("right_pad")) - top)


def capture(robot, glb, source, dest):
    cmd, button = reproduce(source, dest.parent)
    joints = kinematics(button, cmd)
    model = model_from(robot, glb)
    state = mj.MjData(model)
    images, depths, poses, clearance = [], [], [], []
    fov = [FOV, WRIST_FOV]
    with mj.Renderer(model, height=224, width=224, max_geom=2000) as renderer:
        for i in range(1, len(button) - 1):
            pair = position(model, state, joints[i], button[i, 1])
            clearance.append(pad_clearance_mm(model, state))
            views = [render(renderer, model, state, p, f) for p, f in zip(pair, fov)]
            images.append([x[0] for x in views])
            depths.append([x[1] for x in views])
            poses.append(pair)
    if not np.isfinite(clearance).all() or min(clearance) <= 0:
        raise ValueError("Unexpected pad overlap")
    np.savez(dest, rgb=images, depth=depths, pose=poses, fov=fov, joints=joints, clearance_mm=clearance)


if __name__ == "__main__":
    capture(*map(Path, sys.argv[1:]))
