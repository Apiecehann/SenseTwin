"""T03 V6, plane case 0. FR3 effort control with the native two-probe feedback loop."""

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import batch6 as b
import bench5
import mujoco as mj
from scipy.spatial.transform import Rotation

ARM = b.HOME6.parents[1] / "arm-t01-t05/fr3.xml"
HZ = 1200
CAP = np.array([87.0] * 4 + [12.0] * 3 + [40.0] * 2)
SPAN = 0.148
SQUEEZE = 0.00032


def fmt(x):
    return " ".join("%.16g" % i for i in x)


def assemble(xml, height):
    if height:
        raise ValueError("Wipe pilot only supports the plane")
    root = ET.fromstring(xml)
    root.find("compiler").set("angle", "radian")
    w = root.find("worldbody")
    source = ET.parse(ARM).getroot()
    arm = source.find(".//body[@name='fr3_link0']")
    mount = arm.find(".//body[@name='base']")
    moving = {}
    for label, prefix in [("L", "left_"), ("R", "right_")]:
        bodies = [body for body in mount.iter("body") if body.get("name").startswith(prefix)]
        moving[label] = sum(
            float(body.find("inertial").get("mass")) for body in bodies if body.find("inertial") is not None
        )
        if not 0.05 < moving[label] < 0.08:
            raise ValueError("Unexpected FR3 finger mass")
    for body in mount.findall("body"):
        mount.remove(body)
    for body in arm.iter("body"):
        body.set("gravcomp", "0")
    meshes = set()
    for g in arm.iter("geom"):
        g.attrib.update(contype="2", conaffinity="1")
        if g.get("mesh"):
            meshes.add(g.get("mesh"))
    asset = ET.SubElement(root, "asset")
    for mesh in source.find("asset"):
        if mesh.get("name") in meshes:
            asset.append(mesh)
    for label, side in [("L", -1), ("R", 1)]:
        jaw = w.find(f"body[@name='{label}']")
        w.remove(jaw)
        jaw.remove(jaw.find("freejoint"))
        jaw.attrib.update(gravcomp="0", pos=fmt([0, 0, SPAN]))
        mass = moving[label]
        edges = np.array([0.027, 0.020, 0.0528])
        inertia = mass * (edges @ edges - edges**2) / 12
        jaw.find("inertial").attrib.update(
            mass=str(mass), pos=fmt([0, side * 0.01216, -0.01603]), diaginertia=fmt(inertia)
        )
        ET.SubElement(
            jaw, "joint", name=label, type="slide", axis=fmt([0, side, 0]), range=".002 .0435", damping="1"
        )
        ET.SubElement(
            jaw,
            "geom",
            name=label + "_stem",
            type="box",
            size=".008 .002 .020",
            pos=fmt([0, side * 0.009, -0.062]),
            contype="2",
            conaffinity="1",
        )
        mount.append(jaw)
    w.append(arm)
    # Native score3 line extents. Only the first *completed* qualifying hit clears a line.
    board = w.find("body[@name='board']")
    for i, x in enumerate(b.INK):
        ET.SubElement(
            board,
            "geom",
            name=f"ink{i}",
            type="box",
            size=".0015 .031 .000025",
            pos=fmt([x, 0, 0.000025]),
            contype="0",
            conaffinity="0",
            rgba=".09 .15 .31 1",
        )
    actuators = ET.SubElement(root, "actuator")
    for name, cap in zip([f"J{i}" for i in range(1, 8)] + ["L", "R"], CAP):
        ET.SubElement(actuators, "motor", joint=name, ctrllimited="true", ctrlrange=fmt([-cap, cap]))
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if (
        (m.nq, m.nv, m.nu) != (16, 15, 9)
        or m.joint("J1").qposadr[0] != 7
        or m.joint("L").qposadr[0] != 14
        or m.opt.timestep != 1 / HZ
    ):
        raise ValueError("Unexpected wipe model layout")
    return m


class Coupled(b.FastRig):
    def __init__(self, s, surface):
        with patch.object(b.v3, "configure", assemble):
            super().__init__(s, surface)
        m = self.m
        self.plan = mj.MjData(m)
        self.plan.qpos[7:14] = [0, -0.38, 0, -2.25, 0, 1.9, -0.77]
        self.base = m.body("base").id
        self.sides = [m.body(key).id for key in ("L", "R")]
        self.pads = [self.ids[key + "_pad"] for key in ("L", "R")]
        self.rate = np.array([320.0] * 7 + [600.0] * 2)
        self.acc = np.zeros(m.nv)
        self.eff = np.empty(m.nv)
        self.history = []
        self.contacts = []
        self.normal = np.zeros((len(self.raw), 7))

    def solve(self, p, R, width):
        m, d = self.m, self.plan
        q = d.qpos[7:14]
        goal = p - R[:, 2] * SPAN
        J = np.zeros((6, m.nv))
        for _ in range(100):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            delta = Rotation.from_matrix(R @ d.xmat[self.base].reshape(3, 3).T).as_rotvec()
            error = np.r_[goal - d.xpos[self.base], delta]
            if abs(error).max() < 1e-10:
                break
            mj.mj_jacBody(m, d, J[:3], J[3:], self.base)
            A = J[:, 6:13]
            u = A.T @ np.linalg.solve(A @ A.T + np.eye(6) * 1e-6, error)
            q[:] += u / max(1.0, abs(u).max() / 0.1)
        else:
            raise ValueError(f"IK failed {self.k} {q} {error}")
        half = 0.5 * width - SQUEEZE * np.clip((0.059 - width) / 0.003, 0.0, 1.0)
        ref = np.r_[q, half, half]
        if np.any((ref < m.jnt_range[1:, 0]) | (ref > m.jnt_range[1:, 1])):
            raise ValueError(f"Joint limits at {self.k} {ref}")
        return ref

    def tick(self, jaw, velocity, p, mat, width, bias):
        m, d, k = self.m, self.d, self.k
        raw = self.raw[k]
        self.tool[k] = d.qpos[:7]
        self.p[k] = p
        self.M[k] = mat
        self.width[k] = width
        ref = self.solve(p, mat, width)
        if k == 0:
            d.qpos[7:] = self.prev = ref
        vel = (ref - self.prev) * HZ
        self.prev = ref
        mj.mj_step1(m, d)
        self.acc[6:] = self.rate**2 * (ref - d.qpos[7:]) + 2 * self.rate * (vel - d.qvel[6:])
        mj.mj_mulM(m, d, self.eff, self.acc)
        d.ctrl[:] = np.clip((self.eff + d.qfrc_bias - d.qfrc_passive)[6:], -CAP, CAP)
        self.history.append(
            (
                d.qpos.copy(),
                d.qvel.copy(),
                ref,
                d.ctrl.copy(),
                d.xpos[self.sides].mean(0),
                d.xmat[self.base].reshape(3, 3) @ b.HOME.T,
            )
        )
        mj.mj_step2(m, d)
        for j in range(d.ncon):
            c = d.contact[j]
            u, w = c.geom
            if m.geom_bodyid[w] == self.er:
                other, sgn = u, 1
            elif m.geom_bodyid[u] == self.er:
                other, sgn = w, -1
            else:
                self.bad.add((self.names[u], self.names[w]))
                continue
            mj.mj_contactForce(m, d, j, self.wrench)
            if other == self.ids["table"]:
                raw[10] += self.wrench[0]
                self.normal[k, 6] += self.wrench[0]
            elif m.geom_bodyid[other] == self.board:
                value = sgn * (self.wrench[:3] @ (c.frame.reshape(3, 3) @ self.n))
                raw[0] += value
                if self.names[other].startswith("zone"):
                    ix = 2 + other - self.ids["zone0"]
                    raw[ix] += value
                    self.normal[k, ix] += self.wrench[0]
                else:
                    self.bad.add((self.names[u], self.names[w]))
            elif other in self.pads:
                ix = self.pads.index(other)
                raw[6 + ix] += self.wrench[0]
                self.pad[k, ix] += sgn * (self.wrench[:3] @ c.frame.reshape(3, 3))
                self.normal[k, ix] += self.wrench[0]
                if self.wrench[0] > 0:
                    local = d.geom_xmat[other].reshape(3, 3).T @ (c.pos - d.geom_xpos[other])
                    self.contacts.append((k, ix, 1000 * local[0], 1000 * local[2], self.wrench[0]))
            else:
                self.bad.add((self.names[u], self.names[w]))
        raw[1] = self.est
        raw[9] = k * b.DT
        raw[11] = bias
        raw[12] = d.xpos[self.board, 2]
        self.k += 1


def scene(case):
    if case != 0 or mj.__version__ != "3.4.0" or np.__version__ != "1.26.4":
        raise ValueError("T03 FR3 requires MuJoCo 3.4.0, NumPy 1.26.4 and case 0")
    s, sf, level, _ = b.jobs6(None)[case]
    if (s["key"], s["split"], sf, level, b.HZ, b.BLOCK) != ("s1619-up-01", "rapid", "plane", "coarse", HZ, 6):
        raise ValueError("Unexpected T03 case")
    return s, sf, level


def audit(sim, data):
    m = sim.m
    d = mj.MjData(m)
    d.qpos[:] = data["state"][0]
    error = np.zeros(3)
    for k, eff in enumerate(data["actuation"]):
        error[:2] = np.maximum(
            error[:2], [abs(d.qpos - data["state"][k]).max(), abs(d.qvel - data["velocity"][k]).max()]
        )
        d.ctrl[:] = eff
        mj.mj_step(m, d)
        loads = np.zeros(7)
        for j in range(d.ncon):
            c = d.contact[j]
            u, v = c.geom
            other = u if m.geom_bodyid[v] == sim.er else v
            if other in sim.pads:
                idx = sim.pads.index(other)
            elif other == sim.ids["table"]:
                idx = 6
            elif sim.names[other].startswith("zone"):
                idx = 2 + other - sim.ids["zone0"]
            else:
                continue
            mj.mj_contactForce(m, d, j, sim.wrench)
            loads[idx] += sim.wrench[0]
        error[2] = np.maximum(error[2], abs(loads - data["loads"][k]).max())
    if (
        d.warning.number.any()
        or not np.isfinite(error).all()
        or max(error) > 1e-10
        or abs(d.time - len(data["state"]) / HZ) > 1e-8
    ):
        raise ValueError(f"T03 torque replay diverged {error}")
    return error.tolist()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def produce(case, folder):
    s, sf, level = scene(case)
    with patch.object(bench5, "FastRig", Coupled):
        probe = b.prepare(s, sf, level, "one")
        choice = b.decision(b.cue(s, level), probe.events[0])[0]
        if b.path_id("full", choice) != "angled":
            raise ValueError("T03 V6 full controller branch changed")
        sim = b.tilted(s, sf, level)
    if probe.events[0] != sim.events[0]:
        raise ValueError("Inconsistent first T03 probe")
    data, velocity = b.regulated(sim, "event")
    for key, rows in zip(
        ("state", "velocity", "reference", "actuation", "grip", "orientation"), zip(*sim.history)
    ):
        data[key] = np.asarray(rows)
    data.update(
        loads=sim.normal[: sim.k],
        contacts=np.asarray(sim.contacts).reshape(-1, 5),
        correction=np.asarray(velocity),
        ticks=np.arange(sim.k // 40 + 1) * 40,
        bounds=np.asarray(b.bounds3(sim.begin)),
    )

    def score(a):
        return b.score6(s, sf, level, "event", "full", sim.begin, sim.events, a, sorted(sim.bad))

    result = score(data)
    measured = score(dict(data, p=data["grip"], A=data["orientation"]))
    data["hits"] = np.asarray(result["hits"])
    replay = audit(sim, data)
    paths = {
        Path(mod.__file__).resolve() for mod in list(sys.modules.values()) if getattr(mod, "__file__", None)
    }
    root = b.HOME6.parents[1]
    deps = {
        p.relative_to(root).as_posix(): sha(p)
        for p in sorted(paths)
        if p.is_relative_to(root) and p.suffix == ".py"
    }
    meta = dict(
        passed=bool(result["row"]["passed"] and measured["row"]["passed"]),
        arm_pilot="fr3-wipe",
        case=case,
        version="wipe-v6",
        physics=dict(mujoco=mj.__version__, numpy=np.__version__, sha256=deps),
        native_score=result["row"],
        measured_score=measured["row"],
        events=sim.events,
        hits=result["hits"],
        marks=result["marks"],
        unintended_contacts=result["bad"],
        replay_max_error=replay,
        hz=HZ,
        ticks=sim.k,
        phases=sim.phases,
        controller=dict(
            arm_rate=sim.rate[0], slide_rate=sim.rate[-1], preload_m=SQUEEZE, effort_limits=CAP.tolist()
        ),
        arm_model_sha256=sha(ARM),
        worker_sha256=sha(Path(__file__)),
        peak_effort=abs(data["actuation"]).max(0).tolist(),
        saturated_ticks=(abs(data["actuation"]) == CAP).sum(0).tolist(),
    )
    with (folder / "arm.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    with (folder / "metrics.json").open("x", encoding="utf8") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
    print("FR3 wipe", case, meta["passed"], sim.k, replay, flush=True)


def visualize(case, source, dest):
    from rose import prepare_lab, render
    from rig import FOV, WRIST_FOV, lab_pose
    from fr3_camera import verify_housing, wrist as wrist_pose

    s, sf, _ = scene(case)
    sim = Coupled(s, sf)
    m, d = sim.m, sim.d
    with np.load(source, allow_pickle=False) as z:
        states = z["state"]
        ticks = z["ticks"][:-1]
        first = z["hits"].min(0)
        grips = z["grip"]
    prepare_lab(m, "T03")
    for i in range(m.ngeom):
        g = m.geom(i)
        body = m.body(g.bodyid[0]).name
        if g.name.startswith("ink"):
            continue
        if g.name.startswith("zone"):
            g.rgba[:3] = [0.84, 0.83, 0.77]
        elif body.startswith("fr3_link"):
            g.rgba[:3] = [0.81, 0.82, 0.80]
        elif g.name.startswith("felt") or body == "board":
            g.rgba[:3] = [0.27, 0.34, 0.40]
        elif body == "eraser":
            g.rgba[:3] = [0.68, 0.44, 0.19]
        else:
            g.rgba[:3] = [0.12, 0.14, 0.17]
    verify_housing(m, mj)
    fov = [FOV, WRIST_FOV]
    images, depths, poses, hand = [], [], [], []
    with mj.Renderer(m, height=224, width=224, max_geom=3000) as renderer:
        for tick in ticks:
            d.qpos[:] = states[tick]
            mj.mj_forward(m, d)
            if not np.array_equal(d.xpos[sim.er], states[tick, :3]) or not np.array_equal(
                d.xpos[sim.sides].mean(0), grips[tick]
            ):
                raise ValueError("T03 renderer detached from scored grasp")
            for i, h in enumerate(first):
                m.geom(f"ink{i}").rgba[3] = float(h < 0 or tick <= h)
            p, A = d.xpos[sim.base], d.xmat[sim.base].reshape(3, 3)
            wrist = wrist_pose(p, A)
            cameras = [lab_pose(), wrist]
            pairs = [render(renderer, m, d, c, f) for c, f in zip(cameras, fov)]
            images.append(np.stack([v[0] for v in pairs]))
            depths.append(np.stack([v[1] for v in pairs]))
            poses.append(cameras)
            hand.append(np.c_[A, p])
    with dest.open("xb") as h:
        np.savez_compressed(
            h,
            rgb=images,
            depth_mm=depths,
            T=poses,
            hand=hand,
            fov=fov,
            ticks=ticks,
            lab_from_native=np.eye(4),
        )


if __name__ == "__main__":
    if sys.argv[1] == "simulate":
        produce(int(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "render":
        visualize(int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        raise ValueError("Unknown wipe operation")
