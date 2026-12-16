"""Coupled A02-Iteration-7 Panda trial. Only arm and closing motors are driven."""

from pathlib import Path
import os
import sys
import json
import hashlib
from unittest.mock import patch
import xml.etree.ElementTree as ET
import pour
import robot
import runner
import check
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.io import wavfile

ph = pour.ph
mj = ph.mj
arm = robot.arm
ROOT = Path(os.environ["SENSETWIN_TASK_ROOT"])
PANDA = ROOT / "geometry/kit/review3d/D05/rose355/fullarm/A.xml"
HZ = 2000
CAP = np.array([87.0] * 4 + [12.0] * 3 + [2.0] * 6)
SEED = 7180000
ROT = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
ORIGIN = np.array([ph.WORLD_X, ph.WORLD_Y, 0])
F0 = np.array([ph.START, 0.0, 0.0])
PRELOAD = 0.00115


def assemble():
    main = ET.fromstring(ph.build(ball_mass=pour.fixed.MASS))
    src = ET.parse(PANDA).getroot()
    main.find("compiler").attrib.update(src.find("compiler").attrib)
    world = main.find("worldbody")
    rig = src.find(".//body[@name='base']")
    rig.set("pos", ph.vec(-ROT.T @ ORIGIN))
    rig.set("euler", ph.vec([0, 0, -np.pi / 2]))
    used = {g.get("mesh") for g in rig.iter("geom")}
    for mesh in src.find("asset"):
        if mesh.get("name") in used:
            main.find("asset").append(mesh)
    # The native cup / bottle / beads keep indices 1, 2 and 3..8.
    # Keep the current bottle's transverse, vertical and tilt DOF, dropping
    # artificial high actuator inertia. The steel cup and ground are static.
    for j in world.findall("./body[@name='pour']/joint"):
        j.set("armature", "0")
    for g in world.findall("./body[@name='pour']/geom"):
        g.attrib.update(contype="8", conaffinity="7")
    for g in world.findall("./body[@name='steel']/geom"):
        g.set("conaffinity", "9")
    plane = world.find("geom")
    plane.attrib.update(name="desk", conaffinity="9")
    default = main.find("default/geom")
    for g in world.iter("geom"):
        for key, value in default.attrib.items():
            g.attrib.setdefault(key, value)
    main.remove(main.find("default"))
    for g in rig.iter("geom"):
        g.attrib.update(contype="4", conaffinity="15")
    rig.find("geom").attrib.update(contype="0", conaffinity="0")
    world.append(rig)
    for tag in ("actuator", "contact", "equality"):
        main.append(src.find(tag))
    m = mj.MjModel.from_xml_string(ET.tostring(main, encoding="unicode"))
    assert (m.nq, m.nv, m.nu) == (58, 52, 13) and m.joint("J1").qposadr[0] == 45
    return m


class Trial(ph.Physics):
    def __init__(self):
        super().__init__(SEED, ball_mass=pour.fixed.MASS, fps=60)
        state = self.d.qpos.copy()
        self.m = m = assemble()
        self.d = d = mj.MjData(m)
        self.plan = mj.MjData(m)
        self.hand = m.body("hand").id
        self.pads = {m.geom(label + "_pad").id: j for j, label in enumerate(("left", "right"))}
        self.end = np.inf
        self.history = []
        self.rows = []
        self.surfaces = []
        self.gaps = []
        self.ticks = set(np.arange(1, 4000) * HZ // 30)
        self.bad = {}
        self.maxp = 0.0
        self.v = np.zeros(m.nv)
        self.acc = np.zeros(m.nv)
        self.w = np.zeros(6)
        self.rate = np.array([310.0] * 7 + [165.0] * 6)
        h = robot.targets(F0, 0, self.end)[0]
        self.plan.qpos[45:52] = arm.ik(h, np.array([-0.05, 0.52, 0.54, -2.54, -2.62, 1.88, 0.5]))[0]
        self.prev = self.ref(F0, 0)
        d.qpos[:45] = state
        d.qpos[:3] = F0
        d.qpos[45:] = self.prev

        mj.mj_forward(m, d)

    def ref(self, pose, k):
        goal, b, gap = robot.targets(pose, k / HZ, self.end)
        T = ROT.T @ (goal[:3, 3] - ORIGIN)
        R = ROT.T @ goal[:3, :3]
        m, d = self.m, self.plan
        q = d.qpos[45:52]
        J = np.zeros((6, m.nv))
        for _ in range(40):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            e = np.r_[
                T - d.xpos[self.hand], Rotation.from_matrix(R @ d.xmat[self.hand].reshape(3, 3).T).as_rotvec()
            ]
            if abs(e).max() < 1e-10:
                break
            mj.mj_jacBody(m, d, J[:3], J[3:], self.hand)
            A = J[:, 39:46]
            q[:] += A.T @ np.linalg.solve(A @ A.T + np.eye(6) * 1e-6, e)
        else:
            raise ValueError(f"IK {k} {q} {e}")
        if (q < arm.limits[:, 0]).any() or (q > arm.limits[:, 1]).any():
            raise ValueError(f"range {k} {q}")
        a = arm.aperture(gap - PRELOAD * np.clip((0.076 - gap) / 0.0275, 0, 1))
        return np.r_[q, [a] * 6]

    def drive(self, duration, fn, label):
        n = round(duration * HZ)
        t = np.arange(n + 1) / HZ
        pose = fn(t)
        self.stages.append([self.k / HZ, label])
        advance(self, pose, None, 0, n, self.k)

    def finish(self):
        self.end = self.k / HZ + 4.85 + pour.SETTLE
        super().finish()

    def counts(self):
        b = self.d.xpos[3:9]
        return int(
            ((np.linalg.norm(b[:, :2] - [ph.X, 0], axis=1) < 0.036) & (b[:, 2] > 0) & (b[:, 2] < 0.116)).sum()
        )


def advance(s, pose, vel, lo, hi, k0):
    m, d = s.m, s.d
    for j in range(lo, hi):
        k = k0 + j
        cmd = s.ref(pose[j], k)
        rate = (cmd - s.prev) * HZ
        s.prev = cmd
        mj.mj_step1(m, d)
        s.acc[39:] = s.rate**2 * (cmd - d.qpos[45:]) + 2 * s.rate * (rate - d.qvel[39:])
        mj.mj_mulM(m, d, s.v, s.acc)
        d.ctrl[:] = np.clip((s.v + d.qfrc_bias - d.qfrc_passive)[39:], -CAP, CAP)
        q, v = d.qpos.copy(), d.qvel.copy()
        mj.mj_step2(m, d)
        if k % 4 == 0:
            axis = d.xmat[2, 2::3]
            height = (d.xpos[3:9] - d.xpos[2]) @ axis - ph.LIP
            s.exit[(height > ph.RAD) & np.isinf(s.exit) & (d.xpos[3:9, 2] > 0.12)] = k / HZ
        if k == round(len(s.frames) * HZ / s.fps):
            s.frames.append(np.r_[q[:3], d.xpos[3:9].ravel()])
        forces = np.zeros(5)
        pairs = m.geom_bodyid[d.contact.geom]
        arrivals = []
        for l, c in enumerate(d.contact):
            a, b = sorted(map(int, pairs[l]))
            mj.mj_contactForce(m, d, l, s.w)
            f = s.w[0]
            if a < 9 and 3 <= b <= 8:
                s.pen = max(s.pen, -c.dist)
                if a in (1, 2):
                    forces[a - 1] += f
                if k - s.previous[a, b] > 8:
                    arrivals.append((a, b, l))
                continue
            if a == 0 and b == 2:
                forces[4] += f
                continue
            pad = next((g for g in c.geom if g in s.pads), None)
            if a == 2 and pad is not None:
                s.maxp = max(s.maxp, -c.dist)
                side = s.pads[pad]
                forces[side + 2] += f
                g = d.geom(pad)
                if f > 0:
                    xyz = g.xmat.reshape(3, 3).T @ (c.pos - g.xpos) * 1000
                    s.rows.append([k, side, xyz[0], xyz[2], f])
            else:
                pair = tuple(m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in c.geom)
                if pair not in s.bad:
                    s.bad[pair] = [k, 0.0, 0]
                s.bad[pair][1] = max(f, s.bad[pair][1])
                s.bad[pair][2] += 1
        for a, b, l in arrivals:
            if a == 1:
                s.hits[b - 3] = min(s.hits[b - 3], k / HZ)
            c = d.contact[l]
            u = v[3:39].reshape(6, 6)[b - 3, :3].copy()
            if a >= 3:
                u -= v[3:39].reshape(6, 6)[a - 3, :3]
            if a == 2:
                dx, dy, dz = c.pos - [q[0], 0, q[1] + ph.LIP]
                vx, vz, w = v[:3]
                u -= [vx + w * dz, 0, vz - w * dx]
            speed = abs(float(u @ c.frame[:3]))
            if speed > 0.065 and k > 0.38 * HZ:
                s.strikes.append((k / HZ, min(a, 3), speed))
        valid = pairs[(pairs < 9).all(axis=1)]
        s.previous[valid[:, 0], valid[:, 1]] = s.previous[valid[:, 1], valid[:, 0]] = k
        s.history.append((q, v, cmd, d.ctrl.copy(), pose[j].copy(), forces))
        s.k = k + 1
        s.gaps.append(opening(s, d))
        if k + 1 in s.ticks:
            s.surfaces.extend(row for row in surfaces(m, d, s.pads, k) if forces[row[1] + 2] > 0)
    if d.warning.number.any():
        raise ValueError("MuJoCo warning")


def surfaces(m, d, pads, k):
    result = []
    body = d.body("pour")
    for pad, side in pads.items():
        g = d.geom(pad)
        A = g.xmat.reshape(3, 3).T
        result.append([k, side, *(A @ (body.xpos - g.xpos) * 1000), *(A @ body.xmat.reshape(3, 3)).ravel()])
    return result


def opening(s, d):
    inner = []
    for g, side in s.pads.items():
        pad = d.geom(g)
        inner.append(pad.xpos + pad.xmat.reshape(3, 3)[:, 1] * (1 - 2 * side) * s.m.geom_size[g, 1])
    return np.linalg.norm(inner[0] - inner[1])


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(case):
    import sensetwin

    if (
        case != 0
        or mj.__version__ != "3.12.0"
        or np.__version__ != "1.26.4"
        or ph.HZ != HZ
        or (ph.RAD, ph.LIP, ph.G, ph.BORE) != (0.008, 0.1195, 0.041, 19.0)
    ):
        raise ValueError("Unexpected A02 solver, case or bottle")
    pour.locked()
    (wheel,) = (pour.ROOT / "dist").glob("sensetwin-*.whl")
    team = ROOT / "audio/Twin26-Team-20261213/audio-collection-1216"
    source = json.loads((team / "sources.json").read_bytes())["A02"]
    if (
        sha(wheel) != source["wheel"]
        or str(wheel) not in str(sensetwin.__file__)
        or pour.ROOT.name != source["dir"]
    ):
        raise ValueError("Unknown A02 acoustic build")
    modules = "pour pace runner single trials live_task packet_physics third dose run check physics robot arm verify_audio prefix profile100"
    paths = [
        PANDA,
        wheel,
        ph.CUP,
        team / "sources.json",
        team / "simulate.py",
        *(Path(sys.modules[n].__file__) for n in modules.split()),
    ]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def replay(s, a):
    m = s.m
    d = mj.MjData(m)
    d.qpos[:] = a["state"][0]
    err = np.zeros(4)
    for k, ctrl in enumerate(a["actuation"]):
        err[0] = max(err[0], abs(d.qpos - a["state"][k]).max())
        err[1] = max(err[1], abs(d.qvel - a["velocity"][k]).max())
        d.ctrl[:] = ctrl
        mj.mj_step(m, d)
        loads = np.zeros(5)
        for l, c in enumerate(d.contact):
            u, v = sorted(m.geom_bodyid[c.geom])
            mj.mj_contactForce(m, d, l, s.w)
            if u in (1, 2) and 3 <= v <= 8:
                loads[u - 1] += s.w[0]
            if u == 0 and v == 2:
                loads[4] += s.w[0]
            for g in c.geom:
                if g in s.pads and u == 2:
                    loads[s.pads[g] + 2] += s.w[0]
        err[2] = max(err[2], abs(loads - a["loads"][k]).max())
        err[3] = max(err[3], abs(opening(s, d) - a["gap"][k]))
    if (
        d.warning.number.any()
        or not np.isfinite(err).all()
        or err.max() > 1e-10
        or not np.array_equal(d.qpos, a["terminal"])
    ):
        raise ValueError(f"Torque-only A02 replay diverged {err}")
    return err.tolist()


def check_audio(pcm, r, strikes):
    # Same segmentation as pour.episode including its additional 1.50 s settle.
    from types import SimpleNamespace

    def sound(t, end, stop):
        events = [e for e in strikes if e[0] < round(stop, 6)]
        return pour.sound(SimpleNamespace(strikes=events), t, end, SEED)

    chunks = [sound(0, 4.85, 4.85)]
    probes = []
    for p, d in zip(r["pulses"], r["decisions"], strict=True):
        t = p["start"]
        y = sound(t, t + 2.3, t + 2.3)
        n = round(d["trigger_s"] / 0.02) if d["trigger_s"] is not None else 88
        for j in range(40, n + 1):
            prefix = sound(t, t + 2.3, t + 0.02 * j)
            left = 0 if j == 40 else (j - 1) * 960
            y[left : j * 960] = prefix[left : j * 960]
        chunks.append(y)
        stop = round(t * 48000) + n * 960
        probes.append(
            dict(
                decision_sample=stop,
                packet_count=n,
                command_sample=None if d["command_s"] is None else round((t + d["command_s"]) * 48000),
                prefix_sha256=hashlib.sha256(y[: n * 960].tobytes()).hexdigest(),
            )
        )
    chunks.append(sound(round(r["seconds"] - 4.85 - pour.SETTLE, 6), r["seconds"], r["seconds"]))
    if not np.array_equal(np.concatenate(chunks), pcm):
        raise ValueError("A02 audio differs from causal impact history")
    return probes


def produce(case, out):
    deps = require(case)
    s = Trial()

    def trial(seed):
        if seed != SEED or s.k != 0:
            raise ValueError("Invalid A02 scene")
        return s

    with patch.object(pour, "model", trial), patch.object(runner, "advance", advance):
        f, wave, r = pour.episode(SEED, 1, False)
    a = {
        key: np.asarray(x)
        for key, x in zip(("state", "velocity", "reference", "actuation", "plan", "loads"), zip(*s.history))
    }
    a.update(
        gap=np.asarray(s.gaps),
        frames=f,
        terminal=s.d.qpos.copy(),
        contacts=np.asarray(s.rows).reshape(-1, 5),
        surfaces=np.asarray(s.surfaces).reshape(-1, 14),
        strikes=np.asarray(s.strikes).reshape(-1, 3),
        ticks=np.arange(1, len(f) // 2) * HZ // 30,
    )
    with (out / "arm.npz").open("xb") as fp:
        np.savez_compressed(fp, **a)
    wavfile.write(out / "mic.wav", 48000, wave)
    score = pour.verify(f, wave, r, "rebound")
    indices = np.rint(np.arange(0, len(f), 2) * HZ / 60).astype(int)
    measured = check.score(f[::2], a["gap"][indices], 1)
    proof = replay(s, a)
    audit = check_audio(wave, r, s.strikes)
    passed = bool(score["passed"] and measured["passed"] and not s.bad)
    stats = dict(
        arm_pilot="panda-bead",
        case=case,
        version="A02-Iteration-7",
        passed=passed,
        worker_sha256=sha(Path(__file__)),
        mic_sha256=sha(out / "mic.wav"),
        physics=dict(mujoco=mj.__version__, numpy=np.__version__, sha256=deps),
        score=score,
        measured_score=measured,
        report=r,
        stages=s.stages,
        hz=HZ,
        ticks=s.k,
        unintended_contacts=[(list(k), v) for k, v in s.bad.items()],
        controller=dict(arm_rate=s.rate[0], jaw_rate=s.rate[-1], preload_m=PRELOAD, limits=CAP.tolist()),
        peak_effort=abs(a["actuation"]).max(0).tolist(),
        saturated=(abs(a["actuation"]) >= CAP).sum(0).tolist(),
        joint_margin_deg=float(
            np.rad2deg(
                np.minimum(
                    a["state"][:, 45:52] - arm.limits[:, 0], arm.limits[:, 1] - a["state"][:, 45:52]
                ).min()
            )
        ),
        peak_velocity=abs(a["velocity"][:, 39:46]).max(0).tolist(),
        peak_force=a["loads"].max(0).tolist(),
        pad_depth_mm=float(s.maxp * 1000),
        replay_max_error=proof,
        audio_audit=audit,
    )
    with (out / "metrics.json").open("x", encoding="utf8") as fp:
        json.dump(stats, fp, ensure_ascii=False, indent=2, allow_nan=False)
    print("A02", passed, s.k, proof, score["cup"], flush=True)


def visualize(case, source, dest):
    require(case)
    import beads
    from rose import FOV, WRIST_FOV, lab_pose, render

    m = beads.make_model(PANDA)
    d = mj.MjData(m)
    with np.load(source, allow_pickle=False) as a:
        ticks = a["ticks"]
        states = a["state"][ticks]
    fov = [FOV, WRIST_FOV]
    rgb, depths, poses, hands = [], [], [], []
    with mj.Renderer(m, height=224, width=224, max_geom=2500) as renderer:
        for q in states:
            d.qpos[:13] = q[45:]
            d.qpos[13:] = q[:3]
            xyz = q[3:45].reshape(6, 7)[:, :3]
            d.mocap_pos[:] = xyz @ ROT.T + ORIGIN
            mj.mj_forward(m, d)
            hand = d.body("hand")
            p, R = hand.xpos, hand.xmat.reshape(3, 3)
            bottle = ORIGIN + ROT @ [q[0], 0, q[1] + ph.LIP] - arm.rx(-q[2]) @ [0, 0, ph.LIP]
            if not np.allclose(np.c_[R, p], arm.fk(q[45:52])[-1, :3], rtol=0, atol=1e-9) or not np.allclose(
                d.body("pour").xpos, bottle, rtol=0, atol=1e-9
            ):
                raise ValueError("Inconsistent wrist or bottle transform")
            camera = beads.wrist(p, R)
            T = [lab_pose(), camera]
            views = [render(renderer, m, d, c, v) for c, v in zip(T, fov)]
            rgb.append([v[0] for v in views])
            depths.append([v[1] for v in views])
            poses.append(T)
            hands.append(np.c_[R, p])
    with dest.open("xb") as f:
        np.savez_compressed(f, rgb=rgb, depth_mm=depths, T=poses, hand=hands, fov=fov, ticks=ticks)


if __name__ == "__main__":
    if sys.argv[1] == "simulate":
        produce(int(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "render":
        visualize(int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        raise ValueError("Unknown A02 command")
