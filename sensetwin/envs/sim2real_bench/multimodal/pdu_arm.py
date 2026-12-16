"""Driven FR3 PDU insertion using contact-v14's closed-loop policy and independent score."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import batch14 as b
import fixture
from fixture import SUB
from scipy.spatial.transform import Rotation
import mujoco as mj

ARM = b.HERE.parents[1] / "arm-t01-t05/fr3.xml"
HZ = 2000
Q = np.r_[7:15, 17]
V = Q - 1
FLANGE = 0.148
DOWN = np.diag([1.0, -1.0, -1.0])
CAP = np.array([87.0] * 4 + [12.0] * 3 + [40.0] * 2)


def fmt(a):
    return " ".join("%.16g" % x for x in a)


def lab_transform(s):
    fixed = np.eye(4)
    fixed[:3, :3] = G = b.wrist(s)
    fixed[:3, 3] = 0.001 * (b.O - G @ b.O) + [0.4, 0, 0]
    return fixed


def native_xml():
    # Capture the actual MJCF string emitted by the locked V14 dependency, before
    # parsing. Serialising an already compiled model would round mesh vertices.
    xml = []

    def capture(body):
        xml.append(body)
        return mj.MjModel.from_xml_string(body)

    with patch.object(fixture, "mj", SimpleNamespace(MjModel=SimpleNamespace(from_xml_string=capture))):
        fixture.model.__wrapped__()
    return ET.fromstring(xml[0])


def assemble(t):
    root = native_xml()
    source = ET.parse(ARM).getroot()
    w = root.find("worldbody")
    arm = source.find(".//body[@name='fr3_link0']")
    fixed = lab_transform(t.s)
    G = fixed[:3, :3]
    arm.set("pos", fmt(G.T @ ([0, 0, 0.004] - fixed[:3, 3])))
    arm.set("quat", fmt(np.roll(Rotation.from_matrix(G.T).as_quat(), 1)))
    mount = arm.find(".//body[@name='base']")
    for body in mount.findall("body"):
        mount.remove(body)
    for body in arm.iter("body"):
        body.set("gravcomp", "0")
    meshes = set()
    for g in arm.iter("geom"):
        g.attrib.update(contype="8", conaffinity="3")
        if g.get("mesh"):
            meshes.add(g.get("mesh"))
    for mesh in source.find("asset"):
        if mesh.get("name") in meshes:
            root.find("asset").append(mesh)
    for side, sign in [("left", 1), ("right", -1)]:
        jaw = w.find(f"body[@name='{side}']")
        w.remove(jaw)
        for j in jaw.findall("joint"):
            jaw.remove(j)
        jaw.attrib.update(pos=fmt([0, 0, FLANGE]), quat="0 1 0 0", gravcomp="0")
        ET.SubElement(jaw, "joint", name=side, type="slide", axis=fmt([0, sign, 0]), range=".004 .0435")
        ET.SubElement(
            jaw,
            "geom",
            name=side + "_stem",
            type="box",
            size=".008 .002 .026",
            mass="0",
            pos="0 0 .04475",
            contype="8",
            conaffinity="3",
        )
        # Preserve the native lateral and axial compliance in the pad mount.
        for label, axis, k, v in (("x", "1 0 0", 6500, 38), ("z", "0 0 1", 5500, 35)):
            ET.SubElement(
                jaw,
                "joint",
                name=side + "_" + label,
                type="slide",
                axis=axis,
                range="-.003 .003",
                stiffness=str(k),
                damping=str(v),
            )
        mount.append(jaw)
    w.append(arm)
    motor = root.find("actuator")
    motor.clear()
    for name, cap in zip([f"J{k+1}" for k in range(7)] + ["left", "right"], CAP):
        ET.SubElement(motor, "motor", joint=name, ctrllimited="true", ctrlrange=fmt([-cap, cap]))
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if (
        (m.nq, m.nv, m.nu) != (20, 19, 9)
        or m.joint("J1").qposadr[0] != 7
        or m.joint("left").qposadr[0] != 14
        or m.opt.timestep != 1 / HZ
    ):
        raise ValueError("Unexpected PDU kinematics or solver clock")
    ids = [m.geom(k + "pad").id for k in ("left", "right")]
    native = [*range(t.pad), *ids]
    if [m.geom(i).name for i in native] != [t.m.geom(i).name for i in range(t.m.ngeom)]:
        raise ValueError("PDU contact shapes changed")
    for key in (
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_solref",
        "geom_solimp",
        "geom_contype",
        "geom_conaffinity",
    ):
        np.testing.assert_array_equal(getattr(m, key)[native], getattr(t.m, key))
    m.geom_friction[native] = t.m.geom_friction
    m.opt.gravity[:] = t.m.opt.gravity
    for name in ("plug", "left", "right"):
        np.testing.assert_array_equal(m.body(name).mass, t.m.body(name).mass)
        np.testing.assert_array_equal(m.body(name).inertia, t.m.body(name).inertia)
    return m, ids


class Coupled(b.Trial):
    def __init__(self, s):
        super().__init__(s)
        old = self.d
        self.m, self.ids = assemble(self)
        m = self.m
        self.d = d = mj.MjData(m)
        d.mocap_pos[:] = old.mocap_pos
        d.mocap_quat[:] = old.mocap_quat
        d.qpos[:7] = old.qpos[:7]
        self.plan = mj.MjData(m)
        self.plan.qpos[7:14] = [0, -0.38, 0, -2.25, 0, 1.9, -0.77]
        self.ref = self.solve(self.command, self.half)
        d.qpos[Q] = self.ref
        mj.mj_forward(m, d)
        np.testing.assert_allclose(d.geom_xpos[self.ids], old.qpos[7:].reshape(2, 3), rtol=0, atol=1e-10)
        self.history = []
        self.contacts = []
        self.extra = {}
        self.index = {g: h for h, g in enumerate(self.ids)}
        self.rates = np.array([380.0] * 7 + [np.sqrt(15000 / 0.062)] * 2)
        self.damping = np.array([760.0] * 7 + [52 / 0.062] * 2)
        self.acc = np.zeros(m.nv)
        self.eff = np.empty(m.nv)
        self.hands = m.body("base").id

    def solve(self, cmd, half):
        d = self.plan
        m = self.m
        base = m.body("base").id
        J = np.zeros((6, m.nv))
        q = d.qpos[7:14]
        target = self.motors(cmd, half).reshape(2, 6)
        goal = target[:, :3].mean(0) + self.basis[:, 2] * FLANGE
        R = self.basis @ DOWN
        for _ in range(100):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            delta = Rotation.from_matrix(R @ d.xmat[base].reshape(3, 3).T).as_rotvec()
            error = np.r_[goal - d.xpos[base], delta]
            if abs(error).max() < 1e-11:
                break
            mj.mj_jacBody(m, d, J[:3], J[3:], base)
            A = J[:, 6:13]
            u = A.T @ np.linalg.solve(A @ A.T + np.eye(6) * 1e-6, error)
            q[:] += u / max(1.0, abs(u).max() / 0.1)
        else:
            raise ValueError("PDU IK failed")
        ref = np.r_[q, half * 0.001, half * 0.001]
        if np.any((ref < m.jnt_range[V - 5, 0]) | (ref > m.jnt_range[V - 5, 1])):
            raise ValueError(f"Joint limits {ref}")
        return ref

    def engage(self):
        self.engaged = True

    def tick(self, cmd, half, stage):
        m, d = self.m, self.d
        goal = self.solve(cmd, half)
        step = (goal - self.ref) / SUB
        peak = np.zeros(3)
        edge = np.zeros(4)
        sensor = np.zeros((2, 6))
        vel = step * HZ
        vel[7:] = 0.0
        effort = 0.0
        for j in range(SUB):
            ref = self.ref + (j + 1) * step
            k = len(self.history)
            mj.mj_step1(m, d)
            self.acc[V] = self.rates**2 * (ref - d.qpos[Q]) + self.damping * (vel - d.qvel[V])
            mj.mj_mulM(m, d, self.eff, self.acc)
            d.ctrl[:] = np.clip((self.eff + d.qfrc_bias - d.qfrc_passive)[V], -CAP, CAP)
            effort = max(effort, np.abs(d.ctrl[:7]).max())
            force = np.zeros(6)
            self.history.append((d.qpos.copy(), d.qvel.copy(), ref, d.ctrl.copy(), force))
            mj.mj_step2(m, d)
            for i, c in enumerate(d.contact):
                a, bid = int(c.geom1), int(c.geom2)
                first, last = sorted([a, bid])
                mj.mj_contactForce(m, d, i, self.wrench)
                load = self.wrench[0]
                if last in self.index and self.plug <= first < self.pad:
                    h = self.index[last]
                    w = self.wrench[:3] @ c.frame.reshape(3, 3) * (1 if bid == last else -1)
                    sensor[h, :3] += w
                    x, y, z = c.pos - d.geom_xpos[last]
                    sensor[h, 3:] += (
                        np.array([y * w[2] - z * w[1], z * w[0] - x * w[2], x * w[1] - y * w[0]]) * 1000
                    )
                    force[h] += load
                    if load > 0:
                        local = d.geom_xmat[last].reshape(3, 3).T @ [x, y, z]
                        self.contacts.append([k, h, local[0] * 1000, local[2] * 1000, load])
                elif first < self.plug <= last < self.pad:
                    force[2 + (last - (self.pad - 3) if last >= self.pad - 3 else 3)] += load
                    zone = self.zones[first]
                    if abs(c.friction[0] - self.s[zone]) > 1e-7:
                        raise ValueError("PDU friction changed")
                    self.hit_zones.add(zone)
                else:
                    key = m.geom(first).name + "/" + m.geom(last).name
                    self.extra[key] = self.extra.get(key, 0) + 1
            if self.clear and any(force[:2]):
                raise ValueError("Unexpected contact after withdrawal")
            edge += force[2:]
            peak = np.maximum(peak, [force[0], force[1], force[2:].sum()])
        self.ref = goal
        # Preserve v14's observation convention including its seeded noise and delayed wrench.
        sensor = (sensor.reshape(4, 3) @ self.basis).reshape(2, 6) / SUB
        self.command = cmd.copy()
        self.half = half
        mj.mj_kinematics(m, d)
        ids = [m.body(name).id for name in ("left", "right")]
        q = np.r_[d.qpos[:7], d.xpos[ids].ravel()]
        self.frames.append((stage, q, cmd.copy(), half, peak, edge / SUB, sensor))
        self.targets.append(self.angles.copy())
        self.joints.append(Rotation.from_matrix(d.xmat[ids].reshape(2, 3, 3)).as_euler("xyz", degrees=True))
        self.effort.append(effort)
        self.obs.append(sensor + self.rng.normal(0, [0.012, 0.012, 0.012, 0.12, 0.12, 0.12], (2, 6)))
        j = max(0, len(self.obs) - 1 - self.delay)
        reading = self.obs[j].copy()
        reading[:, 2] += self.drift * j / b.HZ
        self.read_index.append(j)
        self.trace.append(reading)
        return reading


def scene(case):
    if case != 0 or mj.__version__ != "3.12.0":
        raise ValueError("T02 FR3 requires MuJoCo 3.12.0 and the audited development case 0")
    s = next(b.scenes())
    if s["split"] != "development" or s["key"] != "easy-s1207-p1-00":
        raise ValueError("T02 development case changed")
    return s


def audit(t, data):
    # Replay using the reset and actual motor forces. No IK, teacher, or state injection.
    m = t.m
    d = mj.MjData(m)
    d.mocap_pos[:] = t.d.mocap_pos
    d.mocap_quat[:] = t.d.mocap_quat
    d.qpos[:] = data["state"][0]
    error = np.zeros(3)
    for k, torque in enumerate(data["actuation"]):
        error[:2] = np.maximum(
            error[:2], [abs(d.qpos - data["state"][k]).max(), abs(d.qvel - data["velocity"][k]).max()]
        )
        d.ctrl[:] = torque
        mj.mj_step(m, d)
        if (k + 1) % SUB == 0:
            mj.mj_kinematics(m, d)
            q = np.r_[d.qpos[:7], d.xpos[[m.body(x).id for x in ("left", "right")]].ravel()]
            world = b.in_world(q[None], t.s)[0]
            error[2] = max(error[2], abs(world - data["q"][k // SUB]).max())
    if (
        d.warning.number.any()
        or not np.isfinite(error).all()
        or max(error) > 1e-10
        or abs(d.time - len(data["state"]) / HZ) > 1e-8
    ):
        raise ValueError(f"PDU torque replay diverged {error}")
    return error.tolist()


def produce(case, folder):
    t = Coupled(scene(case)).execute14("normal")
    score, data = b.record(t)
    data["phase"] = data["phase"].astype("S")
    for key, rows in zip(("state", "velocity", "reference", "actuation", "loads"), zip(*t.history)):
        data[key] = np.asarray(rows)
    data["contacts"] = np.asarray(t.contacts).reshape(-1, 5)
    data["ticks"] = np.arange(len(t.history) * 30 // HZ + 1) * HZ // 30
    proof = audit(t, data)
    with (folder / "arm.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    meta = dict(
        passed=bool(score["row"]["passed"] and not t.extra),
        arm_pilot="fr3-pdu",
        case=case,
        version="contact-v14",
        physics=b.physics(),
        native_score=score["row"],
        events=score["events"],
        profile=score["fit"],
        unintended_contacts=t.extra,
        replay_max_error=proof,
        hz=HZ,
        ticks=len(t.history),
        controller=dict(
            arm_rate=380.0,
            effort_limits=CAP.tolist(),
            pad_stiffness_N_m=[6500, 15000, 5500],
            pad_damping_N_s_m=[38, 52, 35],
        ),
        arm_model_sha256=hashlib.sha256(ARM.read_bytes()).hexdigest(),
        worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        peak_effort=abs(data["actuation"]).max(0).tolist(),
    )
    with (folder / "metrics.json").open("x", encoding="utf8") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
    print("FR3 PDU", case, meta["passed"], len(t.history), proof, flush=True)


def visualize(case, source, dest):
    from aligned import LabView
    from rose import prepare_lab, render
    from rig import FOV, WRIST_FOV, lab_pose
    from fr3_camera import verify_housing, wrist as wrist_pose

    t = Coupled(scene(case))
    m, d = t.m, t.d
    fixed = lab_transform(t.s)
    with np.load(source, allow_pickle=False) as z:
        states = z["state"]
        ticks = z["ticks"][:-1]
    prepare_lab(m, "T02")
    for i in range(m.ngeom):
        g = m.geom(i)
        body = m.body(g.bodyid[0]).name
        if body == "plug":
            g.rgba[:3] = [0.84, 0.83, 0.77] if i < t.pad - 3 else [0.68, 0.44, 0.19]
        elif body.startswith("fr3_link"):
            g.rgba[:3] = [0.81, 0.82, 0.8]
        elif body == "socket":
            g.rgba[:3] = [0.27, 0.34, 0.4]
        else:
            g.rgba[:3] = [0.12, 0.14, 0.17]
    verify_housing(m, mj)
    fov = [FOV, WRIST_FOV]
    images, depths, poses, hand = [], [], [], []
    with mj.Renderer(m, height=224, width=224, max_geom=3000) as renderer:
        view = LabView(renderer, fixed)
        for tick in ticks:
            d.qpos[:] = states[tick]
            mj.mj_forward(m, d)
            if not np.array_equal(d.xpos[m.body("plug").id], states[tick, :3]):
                raise ValueError("PDU rendered plug detached from scored trajectory")
            p, A = d.xpos[t.hands], d.xmat[t.hands].reshape(3, 3)
            wrist = wrist_pose(p, A)
            cameras = [lab_pose(), fixed @ wrist]
            pairs = [render(view, m, d, c, f) for c, f in zip(cameras, fov)]
            images.append(np.stack([v[0] for v in pairs]))
            depths.append(np.stack([v[1] for v in pairs]))
            poses.append(cameras)
            hand.append(np.c_[A, p])
    with dest.open("xb") as h:
        np.savez_compressed(
            h, rgb=images, depth_mm=depths, T=poses, hand=hand, fov=fov, ticks=ticks, lab_from_native=fixed
        )


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "simulate":
        produce(int(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "render":
        visualize(int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        raise ValueError("Unknown PDU operation")
