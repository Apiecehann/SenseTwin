"""A04 mill-v2. Torque-driven Panda and independent downward-facing Xense assemblies."""

import hashlib
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.io import wavfile
import run_mill as w
import arm
from scipy.spatial import ConvexHull


def numbers(x):
    return " ".join(map(str, np.asarray(x).ravel()))


def clearance(m, d, pads, hull, z):
    R = d.geom_xmat.reshape(-1, 3, 3)
    centers = (R @ m.geom_aabb[:, :3, None])[:, :, 0] + d.geom_xpos
    extent = (abs(R) @ m.geom_aabb[:, 3:, None])[:, :, 0]
    bottom = centers[:, 2] - extent[:, 2]
    near = (abs(centers[:, 0] - 0.436) - extent[:, 0] < 0.051) & (abs(centers[:, 1]) - extent[:, 1] < 0.051)
    for g, v in hull.items():
        bottom[g] = d.geom_xpos[g, 2] + (v @ R[g, 2]).min()
    near[pads] = False
    return np.array(
        [1000 * np.min(bottom[near], initial=1.0) - (165.05 - z), 1000 * np.min(bottom[pads]) - 158.45]
    )


ROOT = Path(os.environ["SENSETWIN_TASK_ROOT"])
PANDA = ROOT / "geometry/kit/review3d/D05/rose355/fullarm/A.xml"
GLB = ROOT / "audio/Twin26-Team-20261213/tasks/A04/mill-v2/models/empty.glb"
HZ = 1200
SUB = 40
SEED = 7200000
CAP = np.array([87.0] * 4 + [12.0] * 3 + [2.0] * 6)
GAP = 0.017
SIDE = 0.01674
TOP = 0.16435
CENTER = np.array([0.436, 0, 0.174721])
DOWN = arm.rx(np.pi)
ANGLE = arm.aperture(GAP)
TCP = arm.tcp(ANGLE)
MOTOR_RATE = np.array([310.0] * 7 + [180.0] * 6)


def body_xml(visual):
    xml = ET.parse(PANDA).getroot()
    world = xml.find("worldbody")
    for node in list(world):
        if node.get("name") != "base":
            world.remove(node)
    assets = xml.find("asset")
    used = {g.get("mesh") for g in world.iter("geom")}
    for mesh in list(assets):
        if mesh.get("name") not in used:
            assets.remove(mesh)
    for label, sign in (("left", -1), ("right", 1)):
        body = world.find(f".//body[@name='{label}Finger']")
        pad = body.find(f"geom[@name='{label}_pad']")
        housing = body.find(f"geom[@name='XenseWS_{label}']")
        offset = arm.finger(ANGLE)[label + "_inner_finger"][:3, 3]
        old = np.fromstring(pad.get("pos"), sep=" ")
        R = np.array([[0, 0, -sign], [1, 0, 0], [0, -sign, 0]])
        quat = numbers(Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]])
        center = np.array([0, sign * SIDE, CENTER[2] + TCP - TOP - 0.001041]) - offset
        housing.attrib.update(pos=numbers(center - R @ old), quat=quat)
        pad.attrib.update(pos=numbers(center), quat=quat)
        # End plates carry the factory sensor on the distal side of each finger.
        bridge = np.array([0, sign * 0.0197, 0.155]) - offset
        ET.SubElement(
            body,
            "geom",
            type="box",
            name="mount_" + label,
            size=".009 .006 .012",
            pos=numbers(bridge),
            mass=".021",
            rgba=".21 .23 .24 1",
        )
    if visual:
        import trimesh

        scene = trimesh.load_scene(GLB, process=False, merge_primitives=False)
        for label in ("base", "lid", "bowl", "button"):
            group = ET.SubElement(world, "body", name="mill_" + label, pos=".436 0 0")
            if label == "button":
                group.set("mocap", "true")
            for key, piece in scene.geometry.items():
                if key.split("_")[0] != label:
                    continue
                v = piece.vertices[:, [0, 2, 1]] * [1, -1, 1]
                name = "mill_" + key
                rgb = np.power(piece.visual.material.baseColorFactor[:3].astype(float) / 255, 0.45)
                ET.SubElement(
                    assets, "mesh", name=name, vertex=numbers(v), face=numbers(piece.faces), inertia="shell"
                )
                ET.SubElement(
                    group,
                    "geom",
                    type="mesh",
                    name=name,
                    mesh=name,
                    rgba=numbers([*rgb, 1]),
                    contype="0",
                    conaffinity="0",
                )
    return xml


def assemble(visual=False):
    m = mj.MjModel.from_xml_string(ET.tostring(body_xml(visual), encoding="unicode"))
    if (
        (m.nq, m.nv, m.nu) != (13, 13, 13)
        or m.opt.timestep != 1 / HZ
        or not np.array_equal(m.actuator_ctrlrange, np.c_[-CAP, CAP])
    ):
        raise ValueError("Unexpected mill actuator layout")
    return m


def trajectory(t, command):
    end = (command if command is not None else w.ON + w.LIMIT + 1) + w.m.LATENCY

    def u(l, r):
        return float(w.m.ease((t - l) / (r - l)))

    away = 1 - u(9, 58) + u(end + 17, end + 73)
    rise = u(9, 38) - u(39, 62) + u(end + 12, end + 36) - u(end + 35, end + 73)
    s = 0.00386 * (u(62, 77) - u(end, end + 12))
    return CENTER + np.array([-0.098, -0.102, 0.111]) * away + [0, 0, 0.029 * rise - s]


class Trial:
    def __init__(self):
        self.m = m = assemble()
        self.d = d = mj.MjData(m)
        self.plan = mj.MjData(m)
        self.hand = m.body("hand").id
        self.pads = [m.geom(label + "_pad").id for label in ("left", "right")]
        self.plan.qpos[:7] = arm.rests
        self.prev = self.solve(trajectory(0, None))
        d.qpos[:] = self.prev
        self.old = None
        self.z = self.v = 0.0
        self.active = False
        self.eff = np.empty(m.nv)
        self.jac = np.zeros((6, m.nv))
        self.bad = {}
        self.rows = []
        self.hist = []
        self.hull = {}
        for label in ("left", "right"):
            g = m.geom("XenseWS_" + label).id
            k = m.geom_dataid[g]
            start = m.mesh_vertadr[k]
            v = m.mesh_vert[start : start + m.mesh_vertnum[k]]
            self.hull[g] = v[ConvexHull(v).vertices].astype(float)
        self.q0 = d.qpos.copy()
        mj.mj_forward(m, d)

    def solve(self, center):
        m, d = self.m, self.plan
        p = center + [0, 0, TCP]
        q = d.qpos[:7]
        J = np.zeros((6, m.nv))
        for _ in range(80):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            e = np.r_[
                p - d.xpos[self.hand],
                Rotation.from_matrix(DOWN @ d.xmat[self.hand].reshape(3, 3).T).as_rotvec(),
            ]
            if abs(e).max() < 1e-10:
                break
            mj.mj_jacBody(m, d, J[:3], J[3:], self.hand)
            A = J[:, :7]
            delta = A.T @ np.linalg.solve(A @ A.T + np.eye(6) * 1e-6, e)
            q[:] += delta / max(1.0, abs(delta).max() / 0.1)
        else:
            raise ValueError("A04 IK failed")
        if np.any((q < arm.limits[:, 0]) | (q > arm.limits[:, 1])):
            raise ValueError("A04 arm limit")
        return np.r_[q, np.full(6, ANGLE)]

    def contact(self, k):
        m, d = self.m, self.d
        xyz = d.geom_xpos[self.pads].copy()
        R = d.geom_xmat[self.pads].reshape(2, 3, 3)
        xyz += R[:, :, 1] * np.array([1.0, -1.0])[:, None] * m.geom_size[self.pads, 1:2]
        s = (TOP - xyz[:, 2]) * 1000
        velocity = (s - (s if self.old is None else self.old)) * HZ
        self.old = s
        delta = s - self.z
        # The native pair has stiffness 9 N/mm and damping 0.011 N s/mm.
        loads = np.where(delta > 0, np.maximum(0.0, 4.5 * delta + 0.0055 * (velocity - self.v)), 0.0)
        d.qfrc_applied[:] = 0
        for j, g in enumerate(self.pads):
            if loads[j] <= 0:
                continue
            point = xyz[j].copy()
            point[2] = TOP - self.z / 1000
            mj.mj_applyFT(
                m, d, np.array([0.0, 0.0, loads[j]]), np.zeros(3), point, m.geom_bodyid[g], d.qfrc_applied
            )
            local = R[j].T @ (point - d.geom_xpos[g]) * 1000
            self.rows.append([k, j, local[0], local[2], loads[j]])
        force = loads.sum() - 0.72 * self.z - 0.007 * self.v
        self.v += force * 1000 / 0.041 / HZ
        self.z += self.v / HZ
        if self.z <= 0:
            self.z = self.v = 0.0
        if self.z >= 3.6:
            self.z, self.v = 3.6, min(self.v, 0.0)
        if self.z >= 2.6:
            self.active = True
        if self.z <= 1.8:
            self.active = False
        return s, loads, xyz, R.copy()

    def step(self, k, command, actuation=None):
        m, d = self.m, self.d
        mj.mj_step1(m, d)
        q, v = d.qpos.copy(), d.qvel.copy()
        pre = np.array([self.z, self.v, self.active])
        s, loads, xyz, R = self.contact(k)
        if actuation is None:
            center = trajectory((k + 1) / SUB, command)
            target = self.solve(center)
            rate = (target - self.prev) * HZ
            self.prev = target
            acc = MOTOR_RATE**2 * (target - q) + 2 * MOTOR_RATE * (rate - v)
            mj.mj_mulM(m, d, self.eff, acc)
            d.ctrl[:] = np.clip(self.eff + d.qfrc_bias - d.qfrc_passive, -CAP, CAP)
            self.hist.append(
                (
                    q,
                    v,
                    target,
                    d.ctrl.copy(),
                    pre,
                    s,
                    loads,
                    xyz,
                    R,
                    center,
                    clearance(m, d, self.pads, self.hull, pre[0]),
                )
            )
        else:
            d.ctrl[:] = actuation
        mj.mj_step2(m, d)
        for c in d.contact:
            pair = tuple(m.geom(g).name for g in c.geom)
            if pair not in self.bad:
                self.bad[pair] = k
        return q, v, pre, s, loads


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(case):
    import sensetwin

    if (
        case != 0
        or mj.__version__ != "3.12.0"
        or np.__version__ != "1.26.4"
        or (w.SR, w.N, w.ON, w.m.LAG) != (48000, 1600, 72, 8)
    ):
        raise ValueError("Unexpected A04 case or runtime")
    w.locked()
    (wheel,) = (w.ROOT / "dist").glob("sensetwin-*.whl")
    team = ROOT / "audio/Twin26-Team-20261213/audio-collection-1216"
    source = json.loads((team / "sources.json").read_bytes())["A04"]
    if (
        sha(wheel) != source["wheel"]
        or str(wheel) not in str(sensetwin.__file__)
        or w.ROOT.name != source["dir"]
    ):
        raise ValueError("Unknown A04 acoustic build")
    modules = "progress grind scenes control run_mill arm mill verify_audio"
    paths = [
        PANDA,
        GLB,
        wheel,
        team / "sources.json",
        team / "simulate.py",
        *(Path(sys.modules[n].__file__) for n in modules.split()),
    ]
    return {
        **{str(f.relative_to(ROOT)): sha(f) for f in paths},
        "twin26_audio/grains.py": sha(Path(sys.modules["twin26_audio.grains"].__file__)),
    }


def run():
    p, cfg = w.setup(SEED)
    sustained = w.m.run_drive(p, w.LIMIT + w.m.LAG)
    # The native sustained source is causal up to release. Only deliver completed
    # packets, then regenerate the entire recording from the measured switch edges.
    x = w.capture(cfg, SEED, w.source(p, sustained))
    ear = w.GainTrackedMillListener()
    s = Trial()
    cmd = on = off = None
    heard = []
    i = 0
    while cmd is None or i < cmd + 96:
        if s.active and on is None:
            on = i
        if not s.active and on is not None and off is None:
            off = i
        if cmd is None:
            if s.active != (i >= w.ON) or i > w.ON + w.LIMIT:
                raise ValueError("A04 switch outside the native sustained-source interval")
            if i:
                packet = x[(i - 1) * w.N : i * w.N].copy()
                heard.append(packet.copy())
                ear.push(packet, valid=True)
                if ear.reason or ear.command not in (None, i):
                    raise ValueError("A04 listener rejected the input or backdated release")
                cmd = ear.command
        for k in range(i * SUB, (i + 1) * SUB):
            s.step(k, cmd)
        i += 1
    end = i
    if on != w.ON or off != cmd + w.m.LAG:
        raise ValueError("A04 measured power edges changed")
    keys = "state velocity reference actuation plunger depression loads xyz axes center clearance".split()
    a = {name: np.asarray(values) for name, values in zip(keys, zip(*s.hist))}
    ticks = np.arange(end) * SUB
    force = np.r_[0.0, a["loads"][ticks[1:] - 1].sum(1)]
    button = np.c_[a["depression"][ticks].mean(1), a["plunger"][ticks, 0], force, a["plunger"][ticks, 2]]
    if (
        not np.array_equal(np.flatnonzero(button[:, 3]), np.arange(on, off))
        or button[-1, 1] >= 0.001
        or (force[on:off] <= 0).any()
    ):
        raise ValueError("A04 release failed")
    state = w.m.run_drive(p, off - on, end - off)
    real = w.capture(cfg, SEED, w.source(p, state))
    pcm = w.vary(real, 0)
    fed = np.asarray(heard)
    if (
        len(real) != end * w.N
        or not np.array_equal(x[: off * w.N], real[: off * w.N])
        or not np.array_equal(fed.ravel(), pcm[: cmd * w.N])
    ):
        raise ValueError("A04 listener input differs from the switched drive")

    def detect(y):
        return w.detect(y, w.GainTrackedMillListener).command

    altered = pcm.copy()
    altered[cmd * w.N :] = altered[cmd * w.N :][::-1]
    audit = dict(
        complete=detect(pcm),
        prior=detect(pcm[: (cmd - 1) * w.N]),
        changed_future=detect(altered),
        muted=detect(np.zeros_like(pcm)),
    )
    if list(audit.values()) != [cmd, None, cmd, None]:
        raise ValueError("A04 causal release check failed")
    curve = w.m.coast_curve(p, sustained)
    hits = np.flatnonzero(w.scores(curve))
    t = w.instant(cmd)
    output = state[4 * (off - on + 30)]
    np.testing.assert_allclose(output, curve[t], rtol=1e-10, atol=1e-12)
    if (
        output[4] >= 0.003
        or abs(output[:4].sum() - 1) >= 1e-10
        or state.min() < 0
        or w.evaluate(curve, t) != w.m.score(output)
    ):
        raise ValueError("A04 native coast or grade changed")
    score = dict(
        seed=SEED,
        grams=float(p["grams"]),
        speed=float(p["speed"]),
        drift=0,
        acceptable=[int(hits[0]), int(hits[-1])] if len(hits) else [],
        current=dict(
            command=cmd,
            tick=t,
            off=off,
            reason=ear.reason,
            result=w.evaluate(curve, t),
            grade=w.grade(output),
            gain=float(getattr(ear, "gain_change_db", 0)),
        ),
    )
    a.update(
        ticks=ticks,
        terminal=np.r_[s.d.qpos, s.d.qvel, s.z, s.v, s.active],
        contacts=np.asarray(s.rows).reshape(-1, 5),
        button=button,
        drive=state,
        fed=fed,
    )
    return a, pcm, s.bad, score, audit


def replay(a):
    s = Trial()
    errors = np.zeros(6)
    for k, ctrl in enumerate(a["actuation"]):
        result = s.step(k, None, ctrl)
        for j, key in enumerate(("state", "velocity", "plunger", "depression", "loads")):
            errors[j] = max(errors[j], abs(result[j] - a[key][k]).max())
    errors[-1] = abs(np.r_[s.d.qpos, s.d.qvel, s.z, s.v, s.active] - a["terminal"]).max()
    if errors.any() or not np.array_equal(s.rows, a["contacts"]):
        raise ValueError("A04 torque replay diverged")
    return errors.tolist()


def produce(case, out):
    deps = require(case)
    a, pcm, bad, score, audit = run()
    with (out / "arm.npz").open("xb") as fp:
        np.savez_compressed(fp, **a)
    wavfile.write(out / "mic.wav", 48000, pcm)
    proof = replay(a)
    q = a["state"][:, :7]
    margin = float(np.rad2deg(np.minimum(q - arm.limits[:, 0], arm.limits[:, 1] - q).min()))
    passed = bool(
        score["current"]["result"] == "ok"
        and margin > 0
        and not bad
        and a["clearance"].min() > 0
        and (np.abs(a["actuation"]) < CAP).all()
    )
    stats = dict(
        arm_pilot="panda-press",
        case=case,
        version="A04-Iteration-2",
        passed=passed,
        worker_sha256=sha(Path(__file__)),
        mic_sha256=sha(out / "mic.wav"),
        physics=dict(mujoco=mj.__version__, numpy=np.__version__, sha256=deps),
        native_score=score,
        audio_audit=audit,
        hz=HZ,
        ticks=len(q),
        unintended_contacts=[(list(k), v) for k, v in bad.items()],
        controller=dict(rate=MOTOR_RATE.tolist(), limits=CAP.tolist(), linkage_gap=GAP, pad_offset=SIDE),
        peak_effort=abs(a["actuation"]).max(0).tolist(),
        joint_margin_deg=margin,
        peak_velocity=abs(a["velocity"][:, :7]).max(0).tolist(),
        peak_force=a["loads"].max(0).tolist(),
        min_clearance_mm=a["clearance"].min(0).tolist(),
        replay_max_error=proof,
    )
    with (out / "metrics.json").open("x", encoding="utf8") as fp:
        json.dump(stats, fp, indent=2, allow_nan=False)
    print("A04", passed, score, audit, proof, flush=True)


def visualize(case, source, dest):
    require(case)
    from rose import FOV, WRIST_FOV, lab_pose, look_at, render, prepare_lab, palette

    m = assemble(True)
    for j in range(m.ngeom):
        g = m.geom(j)
        if not g.name.startswith(("mill_", "mount_")):
            g.rgba[:3] = palette(g.name)
    prepare_lab(m, "A04")
    d = mj.MjData(m)
    with np.load(source, allow_pickle=False) as a:
        ticks = a["ticks"][1:-1]
        states = a["state"][ticks]
        travel = a["plunger"][ticks, 0]
    fov = [FOV, WRIST_FOV]
    rgb, depths, poses, hands = [], [], [], []
    with mj.Renderer(m, height=224, width=224, max_geom=2500) as renderer:
        for q, z in zip(states, travel):
            d.qpos[:] = q
            d.mocap_pos[0] = [0.436, 0, -0.001 * z]
            mj.mj_forward(m, d)
            hand = d.body("hand")
            p, R = hand.xpos, hand.xmat.reshape(3, 3)
            if not np.allclose(arm.fk(q[:7])[-1], arm.pose(p, R), atol=1e-7, rtol=0):
                raise ValueError("A04 wrist mismatch")
            wrist = look_at(p + R @ [0.09, 0, 0.06], p + R @ [0, 0, 0.215], R[:, 0])
            T = [lab_pose(), wrist]
            views = [render(renderer, m, d, c, v) for c, v in zip(T, fov)]
            rgb.append([v[0] for v in views])
            depths.append([v[1] for v in views])
            poses.append(T)
            hands.append(np.c_[R, p])
    with dest.open("xb") as fp:
        np.savez_compressed(fp, rgb=rgb, depth_mm=depths, T=poses, hand=hands, fov=fov, ticks=ticks)


if __name__ == "__main__":
    if sys.argv[1] == "simulate":
        produce(int(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "render":
        visualize(int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        raise ValueError("Unknown A04 command")
