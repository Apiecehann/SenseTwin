"""A03-Iteration-2 Panda arm pilot. The locked sorter receives only the acoustic observation."""

import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET

import sort

sort.setup()
import cans
import closed
import motion
import arm
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.io import wavfile

mj = cans.mj
ROOT = Path(os.environ["SENSETWIN_TASK_ROOT"])
PANDA = ROOT / "geometry/kit/review3d/D05/rose355/fullarm/A.xml"
HZ = 1200
SUB = 40
SPAN = 0.173
DOWN = np.diag([1.0, -1.0, -1.0])
CAP = np.array([87.0] * 4 + [12.0] * 3 + [40.0] * 2)
SQUEEZE = 0.00065


def fmt(x):
    return " ".join("%.16g" % v for v in x)


def assemble(sources, loads, friction):
    factory = SimpleNamespace(from_xml_string=ET.fromstring)
    with patch.object(cans, "mj", SimpleNamespace(MjModel=factory)):
        root = cans.scene(sources, loads, friction)
    source = ET.parse(PANDA).getroot()
    root.insert(0, source.find("compiler"))
    world = root.find("worldbody")
    robot = source.find(".//body[@name='base']")
    hand = robot.find(".//body[@name='hand']")
    for node in hand.findall("body"):
        hand.remove(node)
    meshes = set()
    for geom in robot.iter("geom"):
        meshes.add(geom.get("mesh"))
    for mesh in source.find("asset"):
        if mesh.get("name") in meshes:
            root.find("asset").append(mesh)
    for side, sign in enumerate((-1, 1)):
        jaw = world.find(f"body[@name='jaw{1-side}']")
        world.remove(jaw)
        for joint in jaw.findall("joint"):
            jaw.remove(joint)
        jaw.set("pos", fmt([0, 0, SPAN]))
        jaw.find("geom").attrib.update(name=f"pad{side}", pos=fmt([0, sign * 0.005, 0]))
        ET.SubElement(
            jaw,
            "joint",
            name=f"slide{side}",
            type="slide",
            axis=fmt([0, sign, 0]),
            range=".002 .04364",
            damping="1",
        )
        ET.SubElement(
            jaw,
            "geom",
            name=f"stem{side}",
            type="box",
            size=".008 .0025 .039",
            pos=fmt([0, sign * 0.006, -0.053]),
            mass="0",
        )
        hand.append(jaw)
    world.insert(1, robot)
    exclusions = ET.SubElement(root, "contact")
    names = {b.get("name") for b in robot.iter("body")}
    for ex in source.find("contact"):
        if ex.get("body1") in names and ex.get("body2") in names:
            exclusions.append(ex)
    motors = ET.SubElement(root, "actuator")
    for m in list(source.find("actuator"))[:7]:
        motors.append(m)
    for side in range(2):
        ET.SubElement(motors, "motor", joint=f"slide{side}", ctrllimited="true", ctrlrange="-40 40")
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if (
        (m.nq, m.nv, m.nu) != (30, 27, 9)
        or m.opt.timestep != 1 / HZ
        or m.joint("J1").qposadr[0] != 0
        or m.joint("slide0").qposadr[0] != 7
        or not np.array_equal(m.actuator_ctrlrange, np.c_[-CAP, CAP])
        or not np.array_equal(m.jnt_range[:7], arm.limits)
    ):
        raise ValueError("Unexpected Panda model layout")
    return m


class Coupled(cans.Trial):
    def __init__(self, seed, order):
        super().__init__(seed, order)
        self.m = m = assemble(self.sources, self.loads, self.cfg["friction"])
        self.d = d = mj.MjData(m)
        self.plan = mj.MjData(m)
        self.plan.qpos[:7] = arm.rests
        self.hand = m.body("hand").id
        self.tins = {m.body(f"tin{i}").id: i for i in range(3)}
        self.pads = {m.geom(f"pad{i}").id: i for i in range(2)}
        self.table = m.geom("desk").id
        self.rate = np.array([310.0] * 7 + [580.0] * 2)
        self.acc = np.zeros(m.nv)
        self.eff = np.empty(m.nv)
        self.force = np.empty(6)
        self.rows = []
        self.surfaces = []
        self.history = []
        self.bad = set()
        self.frame_q = []
        self.targets = []
        self.prev = self.solve(self.pose)
        d.qpos[:9] = self.prev
        mj.mj_kinematics(m, d)
        np.testing.assert_allclose(d.xpos[self.hand], arm.fk(self.prev[:7])[-1, :3, 3], rtol=0, atol=1e-9)

    def solve(self, pose):
        m, d = self.m, self.plan
        q = d.qpos[:7]
        goal = pose[:3] + [0, 0, SPAN]
        J = np.zeros((6, m.nv))
        for _ in range(100):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            delta = Rotation.from_matrix(DOWN @ d.xmat[self.hand].reshape(3, 3).T).as_rotvec()
            error = np.r_[goal - d.xpos[self.hand], delta]
            if abs(error).max() < 1e-10:
                break
            mj.mj_jacBody(m, d, J[:3], J[3:], self.hand)
            A = J[:, :7]
            u = A.T @ np.linalg.solve(A @ A.T + np.eye(6) * 1e-6, error)
            q[:] += u / max(1.0, abs(u).max() / 0.1)
        else:
            raise ValueError(f"IK failed {self.k} {q} {error}")
        half = 0.5 * pose[3] - SQUEEZE * np.clip((0.059 - pose[3]) / 0.004, 0.0, 1.0)
        ref = np.r_[q, half, half]
        if np.any((ref < m.jnt_range[:9, 0]) | (ref > m.jnt_range[:9, 1])):
            raise ValueError(f"Joint limits {self.k} {ref}")
        return ref

    def record(self, d):
        flags = np.zeros((3, 3), bool)
        normal = np.zeros((3, 3))
        surfaces = {}
        for j, c in enumerate(d.contact):
            g, h = c.geom
            u, v = self.m.geom_bodyid[[g, h]]
            if u in self.tins and v in self.tins:
                raise RuntimeError("Two cans collided")
            if u in self.tins:
                i, other = self.tins[u], h
            elif v in self.tins:
                i, other = self.tins[v], g
            else:
                self.bad.add((int(g), int(h)))
                continue
            if other != self.table and other not in self.pads:
                self.bad.add((int(g), int(h)))
                continue
            column = 0 if other == self.table else 2 - self.pads[other]
            flags[i, column] = True
            mj.mj_contactForce(self.m, d, j, self.force)
            normal[i, column] += self.force[0]
            if (self.k + 1) % SUB or column == 0 or self.force[0] <= 0:
                continue
            side = self.pads[other]
            frame = self.k // SUB
            # Express the solved contact in each physical finger's tangent frame.
            pad = d.geom(other)
            R = pad.xmat.reshape(3, 3) @ DOWN
            point = R.T @ (c.pos - pad.xpos) * 1000
            self.rows.append([frame, side, point[0], -point[2], self.force[0]])
            body = d.body(f"tin{i}")
            center = R.T @ (body.xpos - pad.xpos) * 1000
            surfaces[side, i] = [frame, side, i, *center, *(R.T @ body.xmat.reshape(3, 3)).ravel()]
        self.surfaces.extend(surfaces.values())
        return flags, normal

    def run(self, x, tag):
        m, d = self.m, self.d
        if len(x) % SUB:
            raise ValueError("Incomplete A03 control window")
        self.phases.extend([f"tin_{self.slot}_" + tag] * (len(x) // SUB))
        for pose in x:
            cmd = self.solve(pose)
            speed = (cmd - self.prev) * HZ
            self.prev = cmd
            mj.mj_step1(m, d)
            self.acc[:9] = self.rate**2 * (cmd - d.qpos[:9]) + 2 * self.rate * (speed - d.qvel[:9])
            mj.mj_mulM(m, d, self.eff, self.acc)
            d.ctrl[:] = np.clip((self.eff + d.qfrc_bias - d.qfrc_passive)[:9], -CAP, CAP)
            state = d.qpos.copy()
            vel = d.qvel.copy()
            mj.mj_step2(m, d)
            if d.ncon:
                self.worst = max(self.worst, -d.contact.dist.min())
            flags, normal = self.record(d)
            self.history.append((state, vel, cmd, d.ctrl.copy(), pose.copy(), normal))
            self.k += 1
            if self.k % SUB == 0:
                mj.mj_kinematics(m, d)
                A = d.xmat[self.hand].reshape(3, 3)
                p = d.xpos[self.hand] + A @ [0, (d.qpos[8] - d.qpos[7]) * 0.5, SPAN]
                self.path.append(np.r_[p, d.qpos[7] + d.qpos[8]])
                self.targets.append(pose.copy())
                self.frames.append(d.qpos[9:].reshape(3, 7).copy())
                self.frame_q.append(d.qpos.copy())
                self.contacts.append(flags)
        if d.warning.number.any():
            raise ValueError("Unexpected solver warning")
        self.pose = x[-1].copy()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def spec(case):
    import sensetwin

    if case not in (0, 1) or mj.__version__ != "3.12.0" or np.__version__ != "1.26.4":
        raise ValueError("Expected pinned A03 Panda case 0 or 1")
    cans.locked()
    (wheel,) = (cans.HERE / "dist").glob("sensetwin-*.whl")
    driver = ROOT / "audio/Twin26-Team-20261213/audio-collection-1216"
    manifest = driver / "sources.json"
    source = json.loads(manifest.read_bytes())["A03"]
    if (
        str(wheel) not in str(sensetwin.__file__)
        or sha(wheel) != source["wheel"]
        or cans.HERE.name != source["dir"]
        or cans.HZ != HZ
        or cans.FPS != 30
        or cans.R != 0.0275
        or cans.H != 0.046
    ):
        raise ValueError("Unexpected A03 solver, build, scene or clock")
    paths = [
        PANDA,
        Path(arm.__file__),
        wheel,
        manifest,
        driver / "simulate.py",
        *(Path(m.__file__) for m in (sort, cans, closed, motion)),
    ]
    deps = {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}
    return 7190000 + case, cans.ORDERS[(0, 5)[case]], deps


def replay(t, a):
    m = t.m
    d = mj.MjData(m)
    d.qpos[:] = a["state"][0]
    err = np.zeros(4)
    for j, eff in enumerate(a["actuation"]):
        err[:2] = np.maximum(
            err[:2], [np.max(abs(d.qpos - a["state"][j])), np.max(abs(d.qvel - a["velocity"][j]))]
        )
        d.ctrl[:] = eff
        mj.mj_step(m, d)
        loads = np.zeros((3, 3))
        for k, c in enumerate(d.contact):
            u, v = c.geom
            first, second = m.geom_bodyid[[u, v]]
            if second in t.tins:
                can, other = t.tins[second], u
            elif first in t.tins:
                can, other = t.tins[first], v
            else:
                continue
            if other != t.table and other not in t.pads:
                continue
            col = 0 if other == t.table else 2 - t.pads[other]
            mj.mj_contactForce(m, d, k, t.force)
            loads[can, col] += t.force[0]
        err[2] = np.maximum(err[2], np.max(abs(loads - a["loads"][j])))
        if (j + 1) % SUB == 0:
            err[3] = np.maximum(err[3], np.max(abs(d.qpos - a["frame_q"][j // SUB])))
    if (
        not np.isfinite(err).all()
        or max(err) > 1e-10
        or d.warning.number.any()
        or abs(d.time - len(a["actuation"]) / HZ) > 1e-8
    ):
        raise ValueError(f"A03 effort replay diverged {err}")
    return err.tolist()


def auditory_audit(a, r):
    # Reclassify recorded PCM independently. The nominal-path ablation is
    # diagnostic only and is never passed back into the trial or its audio.
    sorter = closed.CanSorter(np.asarray(r["registered"]))
    tests = []
    start = 0
    for i, c in enumerate(r["clips"]):
        left, stop = c["shake"], c["stop"]
        x = a["fed"][i]
        choice, _ = sorter.decide(x.copy(), valid=True)
        if choice.dock != c["pred"] or choice.reason != c["reason"]:
            raise ValueError("A03 decision changed on recorded PCM")

        def render(p, f):
            wave, _ = cans.render_block(
                p, f, c, r["seed"], r["truth"][i], r["loads"][i], r["config"], start, stop
            )
            return wave[(left - start) * 1600 :]

        p = a["path"]
        f = a["tins"]
        command = a["commanded_path"]
        nominal = render(command, f)
        same_xyz = render(np.c_[p[:, :3], command[:, 3]], f)
        same_gap = render(np.c_[command[:, :3], p[:, 3]], f)
        # Suppress motion after a mid-shake decision boundary in private copies.
        cut = left + 22
        altered = p.copy()
        altered[cut:stop] = p[cut - 1]
        other = f.copy()
        other[cut:stop] = f[cut - 1]
        y = render(altered, other)
        changes = np.flatnonzero(x != y)
        if not len(changes) or changes[0] < (cut - left) * 1600:
            raise ValueError("A03 future motion affected past audio, or source silent")

        def classify(w):
            result = closed.identify_can(w, valid=True)
            return dict(
                dock=result.dock,
                reason=result.reason,
                sha256=hashlib.sha256(w.tobytes()).hexdigest(),
                max_pcm16_delta=int(abs(w.astype(int) - x).max()),
            )

        tests.append(
            dict(
                stop=stop,
                decision=c["decision"],
                motion_cut=cut,
                first_pcm_change=int(changes[0] + left * 1600),
                measured=classify(x),
                nominal=classify(nominal),
                measured_xyz=classify(same_xyz),
                measured_gap=classify(same_gap),
            )
        )
        start = c["depart"] + 29
    return tests


def produce(case, folder):
    seed, order, deps = spec(case)
    t = Coupled(seed, order)

    def trial(s, o):
        if s != seed or tuple(o) != tuple(order) or t.k:
            raise ValueError("Unexpected A03 scene")
        return t

    with patch.object(closed, "Trial", trial):
        a = closed.episode(seed, order, "normal")
    r = json.loads(a.pop("report"))
    a["flags"] = a.pop("contacts")
    a["contacts"] = np.asarray(t.rows).reshape(-1, 5)
    a["surfaces"] = np.asarray(t.surfaces).reshape(-1, 15)
    a["frame_q"] = np.asarray(t.frame_q)
    a["commanded_path"] = np.asarray(t.targets)
    a["phase"] = np.asarray(t.phases, dtype="S")
    a["ticks"] = np.arange(1, len(t.frames) + 1) * SUB
    for key, rows in zip(("state", "velocity", "reference", "actuation", "plan", "loads"), zip(*t.history)):
        a[key] = np.asarray(rows)
    nominal = closed.score(a["tins"], a["flags"], a["commanded_path"], r["clips"], order, t.docks)
    pcm = motion.mic(dict(a, contacts=a["flags"]), r)
    proof = replay(t, a)
    with (folder / "arm.npz").open("xb") as out:
        np.savez_compressed(out, **a)
    wavfile.write(folder / "mic.wav", 48000, pcm)
    accepted = bool(r["passed"] and nominal["passed"] and not t.bad)
    metrics = dict(
        case=case,
        arm_pilot="panda-can",
        version="A03-Iteration-2",
        passed=accepted,
        worker_sha256=sha(Path(__file__)),
        physics=dict(mujoco=mj.__version__, numpy=np.__version__, sha256=deps),
        native_score=r,
        command_score=nominal,
        hz=HZ,
        ticks=t.k,
        unintended_contacts=sorted(t.bad),
        replay_max_error=proof,
        mic_sha256=sha(folder / "mic.wav"),
        controller=dict(
            arm_rate=t.rate[0], slide_rate=t.rate[-1], preload_m=SQUEEZE, effort_limits=CAP.tolist()
        ),
        peak_effort=abs(a["actuation"]).max(0).tolist(),
        peak_velocity=abs(a["velocity"][:, :7]).max(0).tolist(),
        joint_margin_deg=float(
            np.rad2deg(
                np.minimum(a["state"][:, :7] - arm.limits[:, 0], arm.limits[:, 1] - a["state"][:, :7]).min()
            )
        ),
        audio_audit=auditory_audit(a, r) if accepted else [],
    )
    with (folder / "metrics.json").open("x", encoding="utf8") as f:
        json.dump(metrics, f, allow_nan=False, indent=2)
    print("Panda cans", case, accepted, t.k, proof, flush=True)


def visualize(case, source, dest):
    from rose import prepare_lab, render
    from rig import FOV, WRIST_FOV, lab_pose, look_at

    seed, order, _ = spec(case)
    t = Coupled(seed, order)
    m, d = t.m, t.d
    with np.load(source, allow_pickle=False) as a:
        states = a["frame_q"][:-1]
        ticks = a["ticks"][:-1]
        path = a["path"][:-1]
    prepare_lab(m, "A03")
    for i in range(m.ngeom):
        g = m.geom(i)
        if m.geom_bodyid[i] in t.tins:
            g.rgba[:3] = [0.65, 0.69, 0.72]
        elif g.name.startswith("panda_link"):
            g.rgba[:3] = [0.82, 0.83, 0.81]
        else:
            g.rgba[:3] = [0.16, 0.17, 0.19]
    fov = [FOV, WRIST_FOV]
    rgb, depths, poses, flange = [], [], [], []
    with mj.Renderer(m, height=224, width=224, max_geom=3000) as renderer:
        for state, x in zip(states, path):
            d.qpos[:] = state
            mj.mj_forward(m, d)
            p, R = d.xpos[t.hand], d.xmat[t.hand].reshape(3, 3)
            if not np.allclose(
                p + R @ [0, (state[8] - state[7]) * 0.5, SPAN], x[:3], atol=1e-10, rtol=0
            ) or not np.allclose(np.c_[R, p], arm.fk(state[:7])[-1, :3], atol=1e-9, rtol=0):
                raise ValueError("Camera disagrees with A03 hand or original Panda FK")
            wrist = look_at(p + R @ [0.09, 0, 0.06], p + R @ [0, 0, 0.215], R[:, 0])
            T = [lab_pose(), wrist]
            pairs = [render(renderer, m, d, c, f) for c, f in zip(T, fov)]
            rgb.append(np.stack([v[0] for v in pairs]))
            depths.append(np.stack([v[1] for v in pairs]))
            poses.append(T)
            flange.append(np.c_[R, p])
    with dest.open("xb") as f:
        np.savez_compressed(f, rgb=rgb, depth_mm=depths, T=poses, hand=flange, fov=fov, ticks=ticks)


if __name__ == "__main__":
    if sys.argv[1] == "simulate":
        produce(int(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "render":
        visualize(int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        raise ValueError("Unexpected A03 command")
