"""O01 approach-v2. Coupled arm, go2 grip and native spindle physics."""

from pathlib import Path
import os, sys, hashlib, json
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import mujoco as mj
import collect as c
import sensors
import episode
from unittest.mock import patch
import trimesh

sensors.ROOT = c.V1
arm = c.P.arm
ROOT = Path(os.environ["SENSETWIN_TASK_ROOT"])
PANDA = ROOT / "geometry/kit/review3d/D05/rose355/fullarm/A.xml"
GLB = ROOT / "team/tasks/O01/driver-v1/GO2.glb"
HZ = 2000
CAP = np.array([87.0] * 4 + [12.0] * 3 + [2.0] * 6)
ANGLE = arm.aperture(c.P.DIAM / 1000)
GRIP = c.P.GRIP / 1000
TCP = arm.tcp(ANGLE)
RATE = np.array([310.0] * 7 + [165.0] * 6)
LOAD = 0.0008
FIXTURE = ROOT / "team/tasks/O01/fm/fixture.npz"
from scipy.io import wavfile


def clock(n):
    # A 10 ms driver block must be complete before a 30 Hz observation can
    # contain any of its samples. The maximum wait is 320 samples (1/150 s).
    frame = np.arange(1, n * 30 // 100, dtype=np.int64)
    return (5 * frame + 1) * HZ // 150


def contact_vertices(m, d, g):
    k = m.geom_dataid[g]
    start = m.mesh_graphadr[k]
    n, nf = m.mesh_graph[start : start + 2]
    ids = m.mesh_graph[start + n + 2 : start + 2 * n + 2]
    v = m.mesh_vert[m.mesh_vertadr[k] + ids].astype(float)
    if len(set(ids)) != 240 or nf != 476:
        raise ValueError("Unexpected O01 contact mesh")
    return (v @ d.geom_xmat[g].reshape(3, 3).T + m.geom_pos[g]) * 1000


def numbers(x):
    return " ".join(map(str, np.asarray(x).ravel()))


def build():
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
    xml.find("option").set("timestep", str(1 / HZ))
    tool = ET.SubElement(world, "body", name="driver")
    for i in range(3):
        ET.SubElement(tool, "joint", name="slide" + str(i), type="slide", axis=numbers(np.eye(3)[i]))
    ET.SubElement(tool, "inertial", mass=".28", pos="0 0 .12", diaginertia="0.00085 0.00085 0.000052")
    scene = trimesh.load_scene(GLB, process=False, merge_primitives=False)
    v = np.concatenate([g.vertices for key, g in scene.geometry.items() if key.split("_")[0] == "Housing"])
    p = v[(v[:, 2] > 0.143) & (v[:, 2] < 0.19) & (np.abs(v[:, 0]) < 0.013)]
    hull = ConvexHull(p)
    ET.SubElement(assets, "mesh", name="grip", vertex=numbers(p[hull.vertices]), maxhullvert="240")
    ET.SubElement(tool, "geom", type="mesh", name="grip", mesh="grip", contype="1", conaffinity="1", mass="0")
    return xml


class Holder:
    def __init__(self, p):
        self.m = m = mj.MjModel.from_xml_string(ET.tostring(build(), encoding="unicode"))
        self.d = d = mj.MjData(m)
        self.plan = mj.MjData(m)
        self.hand = m.body("hand").id
        self.pads = [m.geom(label + "_pad").id for label in ("left", "right")]
        self.grip = m.geom("grip").id
        self.work = np.array(p.work[:2])
        self.base = np.r_[self.work + p.aim_error, c.START_Z] / 1000
        self.xy = np.array(p.aim_error)
        self.speed = self.feed = 0.0
        self.force = 0.0
        self.plan.qpos[:7] = arm.ik(arm.hand(self.base + [0, 0, GRIP], c.P.DOWN, c.P.DIAM / 1000), arm.rests)[
            0
        ]
        self.bad = {}
        self.eff = np.zeros(m.nv)
        self.acc = np.zeros(m.nv)
        self.history = []
        self.obs = []
        self.exposures = set(clock(c.N) - 1)
        self.rows = []
        self.w = np.zeros(6)
        self.prev = self.solve(self.base)
        self.prev[7:] = ANGLE
        d.qpos[:13] = self.prev
        d.qpos[13:] = self.base
        mj.mj_forward(m, d)
        self.hull = contact_vertices(m, d, self.grip)

    def solve(self, goal):
        p = goal + [0, 0, GRIP + TCP]
        m, d = self.m, self.plan
        q = d.qpos[:7]
        J = np.zeros((6, m.nv))
        for _ in range(40):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            e = np.r_[
                p - d.xpos[self.hand],
                Rotation.from_matrix(c.P.DOWN @ d.xmat[self.hand].reshape(3, 3).T).as_rotvec(),
            ]
            if abs(e).max() < 1e-10:
                break
            mj.mj_jacBody(m, d, J[:3], J[3:], self.hand)
            A = J[:, :7]
            q[:] += A.T @ np.linalg.solve(A @ A.T + np.eye(6) * 1e-6, e)
        else:
            raise ValueError("O01 IK failed")
        if np.any((q < arm.limits[:, 0]) | (q > arm.limits[:, 1])):
            raise ValueError("O01 arm limit")
        return np.r_[q, np.full(6, arm.aperture(0.0382 - LOAD))]

    def advance(self, cmd, xy, ctrl=None):
        k = len(self.history)
        m, d = self.m, self.d
        self.speed += (cmd - self.speed) / (HZ * 0.017)
        self.feed += self.speed / HZ
        if k % 20 == 0:
            self.start = self.xy
            self.xy = xy.copy()
        dest = self.start + (self.xy - self.start) * ((k % 20 + 1) / 20)
        target = np.r_[self.work + dest, c.START_Z - self.feed] / 1000
        mj.mj_step1(m, d)
        q, v = d.qpos.copy(), d.qvel.copy()
        ref = self.solve(target) if ctrl is None else self.prev
        rate = (ref - self.prev) * HZ
        if k == 0:
            rate[7:] = 0.0
        self.prev = ref
        self.acc[:13] = RATE**2 * (ref - q[:13]) + 2 * RATE * (rate - v[:13])
        mj.mj_mulM(m, d, self.eff, self.acc)
        d.ctrl[:] = (
            np.clip((self.eff + d.qfrc_bias - d.qfrc_passive)[:13], -CAP, CAP) if ctrl is None else ctrl
        )
        d.qfrc_applied[15] = self.force
        mj.mj_step2(m, d)
        loads = np.zeros(2)
        for i, pair in enumerate(d.contact):
            ids = list(pair.geom)
            mj.mj_contactForce(m, d, i, self.w)
            if self.grip not in ids or not any(g in ids for g in self.pads):
                key = tuple(m.geom(g).name for g in ids)
                self.bad.setdefault(key, k)
                continue
            if self.w[0] <= 0:
                continue
            g = ids[1 - ids.index(self.grip)]
            j = self.pads.index(g)
            loads[j] += self.w[0]
            R = d.geom_xmat[g].reshape(3, 3)
            local = R.T @ (pair.pos - d.geom_xpos[g]) * 1000
            self.rows.append([k, j, local[0], local[2], self.w[0]])
        if k in self.exposures:
            self.obs.append(np.concatenate((d.geom_xpos[self.pads], d.geom_xmat[self.pads]), axis=1))
        self.history.append((q, v, ref, d.ctrl.copy(), target, loads, self.force))
        return (
            c.START_Z - d.qpos[-1] * 1000,
            -d.qvel[-1] * 1000,
            np.linalg.norm(d.qpos[13:15] * 1000 - self.work),
        )


class Coupled(c.Press):
    def __init__(self, p):
        super().__init__(p)
        self.h = Holder(p)

    def step(self, cmd):
        feed, v, self.offset = self.h.advance(cmd, self.owner.xy)
        # Keep the native spring, engagement and clutch. The 17 ms velocity filter now
        # drives the arm reference. Integrate the measured shell velocity exactly once.
        self.vel = v
        self.feed = self.shift + feed - v / HZ
        s = super().step(v)
        self.h.force = s[4]
        return s


class Trial(episode.Episode):
    def step(self, a):
        self.sim.owner = self
        return super().step(a)


def run():
    with patch.object(episode, "Press", Coupled):
        e = Trial(0, camera=False, record=True)
    ctrl = c.Teacher(e.p)
    heard = None
    while not e.done:
        action = ctrl.action(e)
        if ctrl.heard is not None and heard is None:
            heard = e.j
        e.step(action)
    return e, ctrl, heard


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(case):
    if (case, mj.__version__, np.__version__, c.START, c.task.HZ, c.task.BLOCK, c.P.GRIP, c.P.DIAM) != (
        0,
        "3.12.0",
        "1.26.4",
        412000,
        HZ,
        20,
        160.0,
        38.2,
    ):
        raise ValueError("O01 case, runtime or grip changed")
    names = (
        "collect task fasten drive arm experiment episode sensors fm.experiment contact_sound clutch_audio"
    )
    paths = [
        PANDA,
        GLB,
        FIXTURE,
        c.V1 / "camera.cpp",
        *(Path(sys.modules[n].__file__) for n in names.split()),
    ]
    return {
        **{str(p.relative_to(ROOT)): sha(p) for p in paths},
        "twin26_audio/tasks.py": sha(Path(sys.modules["twin26_audio.tasks"].__file__)),
    }


def replay(a, p):
    # Replay with only the saved actuator torques and the native spindle model.
    h = Holder(p)
    core = c.Press(p)
    errors = np.zeros(5)
    for k, u in enumerate(a["actuation"]):
        feed, v, core.offset = h.advance(0.0, np.array(p.aim_error), u)
        core.vel = v
        core.feed = core.shift + feed - v / HZ
        result = core.step(v)
        h.force = result[4]
        for j, key in enumerate(("state", "velocity", "loads")):
            errors[j] = max(errors[j], abs(h.history[k][(0, 1, 5)[j]] - a[key][k]).max())
        errors[3] = max(errors[3], abs(a["solver"][k] - result).max())
    errors[4] = abs(a["terminal"] - np.r_[h.d.qpos, h.d.qvel]).max()
    if errors.any() or not np.array_equal(h.rows, a["contacts"]) or h.bad:
        raise ValueError("O01 torque replay diverged")
    return errors.tolist()


def hear(p, a, pcm, heard):
    from types import SimpleNamespace

    def decision(mode):
        teacher = c.Teacher(p)
        first = None
        stream = SimpleNamespace(history=a["observed"])
        for j, block in enumerate(pcm.reshape(-1, 480)[:-1], 1):
            stream.j = j
            stream.pcm = block.copy()
            if mode == "mute" or mode == "future" and j > heard:
                stream.pcm.fill(0)
            cmd = teacher.action(stream)
            if mode == "replay" and not np.array_equal(np.asarray(cmd, "f"), a["controls"][j, :2]):
                raise ValueError("O01 controller replay diverged")
            if first is None and teacher.heard is not None:
                first = j
        return first

    same = decision("replay")
    after = decision("future")
    quiet = decision("mute")
    if not same == after == heard or quiet is not None:
        raise ValueError("O01 acoustic decision failed")
    # Independently reconstruct every block including the through-contact channel.
    tip = c.task.TipSound(HZ, p.noise_seed, c.P.DEPTH)
    t = c.task
    with t.ClutchAudio(
        HZ,
        p.noise_seed,
        profile="held",
        free_rpm=c.P.shared.FREE,
        release_n=t.HOLD,
        pitch=c.P.PITCH / 1000,
        limit=c.P.LIMIT,
    ) as audio:
        blocks = a["solver"].reshape(-1, 20, 11)
        for j, b in enumerate(blocks):
            y = tip.mix(audio.frame(b), b, a["offset"][20 * j + 19])
            if not np.array_equal(y, pcm[480 * j : 480 * (j + 1)]):
                raise ValueError("O01 audio reconstruction failed")
    return dict(
        heard_block=heard,
        matched_blocks=len(blocks),
        future=after,
        muted=quiet,
        heard_samples=heard * 480,
        pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),
    )


def produce(case, out):
    deps = require(case)
    e, ctrl, heard = run()
    p, h, n = e.p, e.sim.h, e.j
    score = dict(e.evaluate(), stop=ctrl.reason, version=c.signature())
    ticks = clock(n)
    pcm = np.concatenate(e.sounds)
    a = {
        k: np.asarray(x)
        for k, x in zip("state velocity reference actuation plan loads reaction".split(), zip(*h.history))
    }
    end = np.r_[h.d.qpos, h.d.qvel]
    xyz = np.vstack((a["state"][1:, 13:15], end[13:15]))
    offset = np.linalg.norm(xyz * 1000 - np.array(p.work[:2]), axis=1)
    a.update(
        offset=offset,
        solver=e.trace[:n].reshape(-1, 11),
        controls=e.controls[:n],
        observed=e.history[:n, :3],
        ticks=ticks,
        contacts=np.asarray(h.rows),
        surfaces=np.asarray(h.obs[: len(ticks)]),
        hull=h.hull,
        terminal=end,
    )
    with (out / "arm.npz").open("xb") as fp:
        np.savez_compressed(fp, **a)
    wavfile.write(out / "mic.wav", 48000, pcm)
    proof = replay(a, p)
    audit = hear(p, a, pcm, heard)
    q = a["state"][:, :7]
    margin = float(np.rad2deg(np.minimum(q - arm.limits[:, 0], arm.limits[:, 1] - q).min()))
    passed = bool(
        score["passed"]
        and ctrl.reason == "clutch_train"
        and score["corrected"]
        and margin > 0
        and not h.bad
        and (a["loads"] > 0).all()
        and (abs(a["actuation"]) < CAP).all()
    )
    info = dict(
        arm_pilot="panda-driver",
        case=case,
        version="approach-v2",
        passed=passed,
        worker_sha256=sha(Path(__file__)),
        mic_sha256=sha(out / "mic.wav"),
        physics=dict(mujoco=mj.__version__, numpy=np.__version__, sha256=deps),
        native_score=score,
        audio_audit=audit,
        hz=HZ,
        ticks=len(q),
        unintended_contacts=[(list(k), v) for k, v in h.bad.items()],
        controller=dict(rate=RATE.tolist(), limits=CAP.tolist(), preload_m=LOAD, body_kg=0.28),
        peak_effort=abs(a["actuation"]).max(0).tolist(),
        joint_margin_deg=margin,
        peak_velocity=abs(a["velocity"][:, :7]).max(0).tolist(),
        peak_force=a["loads"].max(0).tolist(),
        sampled_force_peak=a["loads"][ticks - 1].max(0).tolist(),
        replay_max_error=proof,
    )
    with (out / "metrics.json").open("x", encoding="utf8") as fp:
        json.dump(info, fp, indent=2, allow_nan=False)
    print("O01", passed, score, audit, proof, flush=True)


ROT = np.array([[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])


def visual_model():
    from rose import prepare_lab, palette

    xml = build()
    world = xml.find("worldbody")
    assets = xml.find("asset")
    rig = world.find("body[@name='base']")
    rig.set("quat", numbers(Rotation.from_matrix(ROT).as_quat()[[3, 0, 1, 2]]))
    world.remove(world.find("body[@name='driver']"))
    assets.remove(assets.find("mesh[@name='grip']"))
    binary = {}

    def mesh(node, name, v, faces, rgb):
        file = name + ".msh"
        binary[file] = b"".join(
            (
                np.asarray([len(v), 0, 0, len(faces)], "<i4").tobytes(),
                v.astype("<f4").tobytes(),
                faces.astype("<i4").tobytes(),
            )
        )
        ET.SubElement(assets, "mesh", name=name, file=file, inertia="shell", maxhullvert="64")
        ET.SubElement(
            node,
            "geom",
            name=name,
            type="mesh",
            mesh=name,
            rgba=numbers([*rgb, 1.0]),
            contype="0",
            conaffinity="0",
        )

    # Use the native table, screw and shank. Replace the cropped spindle only
    # with its full GO2 source, in the same tip frame as the contact solver.
    with np.load(FIXTURE, allow_pickle=False) as z:
        tri = z["tri"]
    for j in range(3):
        node = ET.SubElement(world, "body", name="part" + str(j), mocap="true")
        a = tri[tri[:, 0] == j]
        colors, inv = np.unique(a[:, 1:4], axis=0, return_inverse=True)
        for i, rgb in enumerate(colors):
            v, faces = np.unique(a[inv == i, 4:].reshape(-1, 3), axis=0, return_inverse=True)
            mesh(node, f"vis_part{j}_{i}", v * 0.001, faces.reshape(-1, 3), rgb)
    scene = trimesh.load_scene(GLB, process=False, merge_primitives=False)
    for group in ("Housing", "shaft"):
        node = ET.SubElement(world, "body", name=group, mocap="true")
        parts = {}
        for key, g in scene.geometry.items():
            if (group == "Housing") != key.startswith("Housing"):
                continue
            rgb = tuple(g.visual.material.baseColorFactor[:3].tolist())
            # Merge a planar highlight into a metal group without dropping its faces.
            if group == "shaft" and rgb == (255, 255, 255):
                rgb = (47, 49, 55)
            parts.setdefault(rgb, []).append(g)
        for i, (rgb, meshes) in enumerate(parts.items()):
            v, faces = [], []
            start = 0
            for piece in meshes:
                v.append(piece.vertices)
                faces.append(piece.faces + start)
                start += len(piece.vertices)
            mesh(
                node,
                f"vis_{group}_{i}",
                np.concatenate(v),
                np.concatenate(faces),
                (np.asarray(rgb) / 255.0) ** 0.45,
            )
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"), assets=binary)
    for i in range(m.ngeom):
        g = m.geom(i)
        if not g.name.startswith("vis_"):
            g.rgba[:3] = palette(g.name)
    prepare_lab(m, "O01")
    return m


def place(m, d, q, s):
    from rose import look_at, lab_pose

    work = np.array(c.scene(0).work) * 0.001
    d.qpos[:] = q[:13]
    centers = np.stack([work, work, work, q[13:], q[13:]])
    centers[1:3, 2] += max(0, s[2]) * 0.001
    centers[4, 2] += s[3] * 0.001
    d.mocap_pos[:] = centers @ ROT.T
    half = np.arctan2(ROT[1, 0], ROT[0, 0]) / 2 + np.pi * np.array([0.0, -s[1], -s[1], 0.0, s[8]])
    d.mocap_quat[:] = np.c_[np.cos(half), np.zeros((5, 2)), np.sin(half)]
    mj.mj_forward(m, d)
    hand = d.body("hand")
    p, R = hand.xpos, hand.xmat.reshape(3, 3)
    if not np.allclose(ROT @ arm.fk(q[:7])[-1, :3], np.c_[R, p], atol=1e-8, rtol=0):
        raise ValueError("O01 wrist mismatch")
    wrist = look_at(p + R @ [0.145, 0, 0.13], p + R @ [0, 0, 0.30], R[:, 0])
    return [lab_pose(), wrist], np.c_[R, p]


def visualize(case, source, dest):
    require(case)
    from rose import FOV, WRIST_FOV, render

    m = visual_model()
    d = mj.MjData(m)
    with np.load(source, allow_pickle=False) as a:
        ticks = a["ticks"]
        states = a["state"][ticks]
        shaft = a["solver"][ticks - 1]
    fov = [FOV, WRIST_FOV]
    rgb, depths, poses, hands = [], [], [], []
    with mj.Renderer(m, height=224, width=224, max_geom=2500) as renderer:
        for q, s in zip(states, shaft):
            T, h = place(m, d, q, s)
            views = [render(renderer, m, d, c, v) for c, v in zip(T, fov)]
            rgb.append([v[0] for v in views])
            depths.append([v[1] for v in views])
            poses.append(T)
            hands.append(h)
    with dest.open("xb") as fp:
        np.savez_compressed(fp, rgb=rgb, depth_mm=depths, T=poses, hand=hands, fov=fov, ticks=ticks)


if __name__ == "__main__":
    if sys.argv[1] == "simulate":
        produce(int(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "render":
        visualize(int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        raise ValueError("Unknown O01 command")
