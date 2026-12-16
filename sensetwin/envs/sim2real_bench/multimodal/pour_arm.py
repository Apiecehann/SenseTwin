"""Single A01-Continuous pilot. The free pitcher drives the original listener via Jet."""

import hashlib
import json
from unittest.mock import patch
from scipy.io import wavfile
from sensetwin.sensors.audio.v2.continuous import ContinuousWaterMeter
import os, sys
import numpy as np
from pathlib import Path
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as R
import arm
import mujoco as mj
from pxr import Usd, UsdGeom
from scripts import audio_v2_continuous as task

ROOT = Path(os.environ["SENSETWIN_TASK_ROOT"])
PANDA = ROOT / "geometry/kit/review3d/D05/rose355/fullarm/A.xml"
PITCHER = ROOT / "native/d02_review/pitcher/d02_mug.usdc"
BASE = np.array([0.48, 0.09, 0])
LIP = np.array([0.0, 0.042353, 0.088856])
GRIP = np.array([0.0, -0.063122, 0.050])
INIT = arm.rz(np.pi / 2) @ arm.rx(np.pi)
BAND = arm.rz(-np.pi / 2)
HZ = 2400
GAP = 0.012
CAP = np.array([87.0] * 4 + [12.0] * 3 + [2.0] * 6)


def fmt(a):
    return " ".join(map(str, np.array(a).ravel()))


def quat(rot):
    return R.from_matrix(rot).as_quat()[[3, 0, 1, 2]]


def goal(angle):
    r = arm.rx(-np.deg2rad(angle))
    p = BASE + [0.0, -0.002, 0.166] - r @ LIP
    return p, r, arm.hand(p + r @ GRIP, r @ INIT, GAP)


def build(visual=False):
    root = ET.parse(PANDA).getroot()
    w = root.find("worldbody")
    for item in list(w):
        if item.get("name") != "base":
            w.remove(item)
    assets = root.find("asset")
    used = {g.get("mesh") for g in w.iter("geom")}
    for mesh in list(assets):
        if mesh.get("name") not in used:
            assets.remove(mesh)
    root.find("option").set("timestep", str(1 / HZ))
    p, r, _ = goal(83.2)
    pitcher = ET.SubElement(w, "body", name="pitcher", pos=fmt(p), quat=fmt(quat(r @ BAND)))
    ET.SubElement(pitcher, "freejoint")
    stage = Usd.Stage.Open(str(PITCHER))
    mug = stage.GetPrimAtPath("/CeramicMug")

    def prop(k):
        return mug.GetAttribute("physics:" + k).Get()

    q = prop("principalAxes")
    ET.SubElement(
        pitcher,
        "inertial",
        mass=str(prop("mass")),
        pos=fmt(prop("centerOfMass")),
        diaginertia=fmt(prop("diagonalInertia")),
        quat=fmt([q.GetReal(), *q.GetImaginary()]),
    )
    for prim in stage.Traverse():
        label = prim.GetName()
        if prim.GetTypeName() == "Cylinder":
            z = prim.GetAttribute("height").Get() / 2
            rad = prim.GetAttribute("radius").Get()
            ET.SubElement(
                pitcher,
                "geom",
                name=label,
                type="cylinder",
                pos=fmt(prim.GetAttribute("xformOp:translate").Get()),
                size=fmt([rad, z]),
                mass="0",
                rgba="0 0 0 0",
            )
        if prim.GetTypeName() != "Mesh":
            continue
        show = label in ("ear", "hollow_body")
        if show and not visual:
            continue
        g = UsdGeom.Mesh(prim)
        a = np.array(g.GetPointsAttr().Get(), float)
        x = np.array(g.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        pts = a @ x[:3, :3] + x[3, :3]
        attrib = dict(name=label, vertex=fmt(pts))
        if show:
            attrib.update(face=fmt(g.GetFaceVertexIndicesAttr().Get()), inertia="shell")
        ET.SubElement(assets, "mesh", **attrib)
        ET.SubElement(
            pitcher,
            "geom",
            name=label,
            mesh=label,
            type="mesh",
            mass="0",
            group="2" if show else "3",
            contype="0" if show else "1",
            conaffinity="0" if show else "1",
            rgba=".69 .72 .76 1" if show else "0 0 0 0",
        )
    # Include exactly the tapered receiver used by the A01 audio source.
    vessel = ET.SubElement(w, "body", name="receiver", pos=fmt(BASE))
    ET.SubElement(vessel, "geom", type="cylinder", size=".0455 .0025", pos="0 0 .0025", rgba=".94 .93 .90 1")
    n = 96
    wall = [
        [r * np.cos(a), r * np.sin(a), z]
        for a in (0, 2 * np.pi / n)
        for z, r0 in ((0.005, 0.0413), (0.096, 0.0388))
        for r in (r0, r0 + 0.0042)
    ]
    ET.SubElement(assets, "mesh", name="taper", vertex=fmt(wall))
    for i in range(n):
        half = np.pi * i / n
        ET.SubElement(
            vessel,
            "geom",
            type="mesh",
            mesh="taper",
            rgba=".94 .93 .90 1",
            quat=fmt([np.cos(half), 0, 0, np.sin(half)]),
        )
    return root


def make():
    m = mj.MjModel.from_xml_string(ET.tostring(build(), encoding="unicode"))
    a = mj.MjData(m)
    return m, a


def start():
    q = arm.rests
    for angle in np.linspace(0, 83.2, 17):
        _, _, target = goal(angle)
        q, e = arm.ik(target, q)
    return q, e


from scipy.interpolate import CubicSpline


def plan():
    angles = np.linspace(82.2, 86.0, 39)
    values = []
    q, e = start()
    for theta in angles:
        t = goal(theta)[2]
        for _ in range(3):
            q, e = arm.ik(t, q)
        if e >= 1e-8:
            raise ValueError("A01 unreachable pouring pose")
        values.append(q)
    return CubicSpline(angles, values, axis=0)


def solve_angle(a):
    r = R.from_quat(a.qpos[[17, 18, 19, 16]]).as_matrix() @ BAND.T
    return np.rad2deg(np.arctan2(r[1, 2], r[2, 2])), a.qpos[13:16] + r @ LIP - BASE - [0.0, -0.002, 0.166]


WARM = 320
SUB = 80
FREQ = np.array([390.0] * 7 + [290.0] * 6)
NOMINAL = task.opening
SEED = 7170000


class Rig:
    def __init__(self, model, spline):
        self.m = m = model
        self.q = spline
        self.a = a = mj.MjData(m)
        a.qpos[:7] = spline(83.2)
        a.qpos[7:13] = arm.aperture(GAP)
        self.prev = np.r_[a.qpos[:7], np.full(6, arm.aperture(GAP - 0.00025))]
        self.pad = [m.geom(s + "_pad").id for s in ("left", "right")]
        self.body = m.body("pitcher").id
        self.ears = [m.geom("ear_" + str(i)).id for i in (9, 10)]
        self.buf = dict(
            state=[],
            velocity=[],
            reference=[],
            actuation=[],
            pitch=[],
            offset=[],
            loads=[],
            weight=[],
            contacts=[],
            axes=[],
            xyz=[],
            piece=[],
        )
        self.i = 0

    def tick(self, slow, cut, weight, effort=None):
        m, a, b, i = self.m, self.a, self.buf, self.i
        frame = max(0, i + 1 - WARM) / SUB
        ref = np.r_[self.q(83.2 + 2.25 * NOMINAL(frame, slow, cut)), self.prev[7:]]
        b["reference"].append(ref)
        b["state"].append(a.qpos.copy())
        b["velocity"].append(a.qvel.copy())
        b["weight"].append(weight)
        a.xfrc_applied[self.body, 2] = -weight
        mj.mj_step1(m, a)
        if effort is None:
            acc = np.zeros(19)
            acc[:13] = FREQ**2 * (ref - a.qpos[:13]) + 2 * FREQ * ((ref - self.prev) * HZ - a.qvel[:13])
            force = np.zeros(19)
            mj.mj_mulM(m, a, force, acc)
            effort = (force + a.qfrc_bias - a.qfrc_passive)[:13]
            if np.any(abs(effort) >= CAP):
                raise ValueError(f"Torque limit at {i} {effort}")
        a.ctrl[:] = effort
        b["actuation"].append(a.ctrl.copy())
        mj.mj_step2(m, a)
        self.prev = ref
        loads = np.zeros(2)
        xyz = a.geom_xpos[self.pad]
        axes = a.geom_xmat[self.pad].reshape(2, 3, 3)
        b["xyz"].append(xyz)
        b["axes"].append(axes)
        for j, c in enumerate(a.contact):
            g, h = c.geom
            if g not in self.pad or h not in self.ears:
                raise ValueError(f"Unintended A01 contact {m.geom(g).name} {m.geom(h).name}")
            w = np.empty(6)
            mj.mj_contactForce(m, a, j, w)
            if w[0] <= 0:
                continue
            side = self.pad.index(g)
            local = axes[side].T @ (c.pos - xyz[side]) * 1000
            loads[side] += w[0]
            b["contacts"].append([i, side, local[0], local[2], w[0]])
            b["piece"].append(self.ears.index(h))
        angle, err = solve_angle(a)
        b["pitch"].append(angle)
        b["offset"].append(err)
        b["loads"].append(loads)
        if np.linalg.norm(err) > 0.0001 or a.warning.number.any():
            raise ValueError("Pitcher left calibrated outlet or solver warning")
        self.i += 1
        return angle


def coupling(rig, replay=None):
    for _ in range(WARM):
        rig.tick(None, None, task.RESERVOIR * 0.00981, None if replay is None else replay[rig.i])
    advance = task.Jet.step

    def step(jet, k, slow, cut):
        def measured(frame, slow, cut):
            if abs((rig.i - WARM + 5) / SUB - frame) > 1e-10:
                raise ValueError("Lost jet clock")
            weight = (task.RESERVOIR - jet.sent) * 0.00981
            for j in range(10):
                angle = rig.tick(slow, cut, weight, None if replay is None else replay[rig.i])
                if j == 4:
                    opening = float(np.clip((angle - 83.2) / 2.25, 0.0, 1.0))
            return opening

        with patch.object(task, "opening", measured):
            return advance(jet, k, slow, cut)

    return patch.object(task.Jet, "step", step)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def physics():
    audio = ROOT / "audio/temp/a500-a01"
    paths = [
        PANDA,
        PITCHER,
        Path(arm.__file__),
        Path(task.__file__),
        audio / "sensetwin/sensors/audio/v2/continuous.py",
        audio / "sensetwin/sensors/audio/v2/shallow.py",
    ]
    return dict(
        mujoco=mj.__version__, numpy=np.__version__, sha256={str(p.relative_to(ROOT)): sha(p) for p in paths}
    )


def listen(target, pcm):
    meter = ContinuousWaterMeter(target, gain_db=0.0)
    slow = None
    for i, packet in enumerate(pcm.reshape(-1, 1600), 1):
        meter.push(packet)
        if meter.slow and slow is None:
            slow = i
        if meter.cut:
            return [slow, i]
    return [slow, None]


def produce(case, out):
    import jet

    m, _ = make()
    spline = plan()
    live = Rig(m, spline)
    with coupling(live):
        info = task.record_case(task.sample(SEED), out / "live", calibrated=True)
    for name in ("mic.wav", "trial.json", "trace.npz"):
        (out / "live" / name).rename(out / name)
    (out / "live").rmdir()
    if not info["passed"]:
        raise ValueError("A01 original score failed. Saved native trial")
    # Reintegrate from reset and recorded torques. Recreate the water load,
    # Jet, voice and listener from scratch. jet.observe compares the full WAV.
    again = Rig(m, spline)
    with coupling(again, live.buf["actuation"]):
        process = jet.observe(out / "trace.npz", out)
    a = {k: np.array(v) for k, v in live.buf.items()}
    for k in a:
        if not np.array_equal(a[k], again.buf[k]):
            raise ValueError(f"Torque replay drift in {k}")
    if not np.array_equal(live.a.qpos, again.a.qpos) or not np.array_equal(live.a.qvel, again.a.qvel):
        raise ValueError("A01 terminal drift")
    a["terminal"] = np.r_[live.a.qpos, live.a.qvel]
    a["ticks"] = WARM + np.arange(1, info["cut_frame"] + 1) * SUB
    # Recover the collision hulls in the pitcher's local USD frame.
    for j, g in enumerate(live.ears):
        mesh = m.mesh(m.geom_dataid[g])
        start = int(mesh.vertadr[0])
        pts = m.mesh_vert[start : start + int(mesh.vertnum[0])]
        a["ear" + str(j)] = (
            pts @ R.from_quat(m.geom_quat[g, [1, 2, 3, 0]]).as_matrix().T + m.geom_pos[g]
        ) * 1000
    with np.load(out / "trace.npz", allow_pickle=False) as z:
        process.update(dict(z))
    with (out / "arm.npz").open("xb") as f:
        np.savez_compressed(f, **a, **process)
    pcm = wavfile.read(out / "mic.wav")[1]
    k = info["cut_frame"] * 1600
    audio_audit = {
        key: listen(info["target_ml"], wave)
        for key, wave in dict(
            complete=pcm,
            prior=pcm[: k - 1600],
            muted=np.zeros_like(pcm),
            changed_future=np.r_[pcm[:k], ~pcm[k:]],
        ).items()
    }
    q = a["state"][:, :7]
    margin = np.minimum(q - m.jnt_range[:7, 0], m.jnt_range[:7, 1] - q).min()
    meta = dict(
        version="A01-Continuous",
        case=case,
        arm_pilot="panda-pour",
        passed=info["passed"],
        hz=HZ,
        ticks=live.i,
        worker_sha256=sha(__file__),
        mic_sha256=sha(out / "mic.wav"),
        physics=physics(),
        jet_sha256=sha(jet.__file__),
        trial_sha256=sha(out / "trial.json"),
        trace_sha256=sha(out / "trace.npz"),
        native_score=info,
        audio_audit=audio_audit,
        replay_exact=True,
        peak_effort=abs(a["actuation"]).max(0).tolist(),
        peak_force=a["loads"].max(0).tolist(),
        max_lip_error_mm=1000 * np.linalg.norm(a["offset"], axis=1).max(),
        joint_margin_deg=np.rad2deg(margin),
    )
    (out / "metrics.json").write_text(json.dumps(meta, indent=2))


def visualize(source, dest):
    import jet
    from rose import prepare_lab, palette, render, lab_pose, look_at, FOV, WRIST_FOV

    m = mj.MjModel.from_xml_string(ET.tostring(build(True), encoding="unicode"))
    for i in range(m.ngeom):
        g = m.geom(i)
        if m.body(m.geom_bodyid[i]).name not in ("pitcher", "receiver"):
            g.rgba[:3] = palette(g.name)
    prepare_lab(m, "A01")
    d = mj.MjData(m)
    with np.load(source, allow_pickle=False) as z:
        ticks = z["ticks"]
        states = z["state"][ticks]
        levels, parcels = z["levels"], z["parcels"]
    fov = [FOV, WRIST_FOV]
    rgb, depth, poses, hands = [], [], [], []
    with mj.Renderer(m, height=224, width=224, max_geom=2500) as renderer, patch.object(jet, "ORIGIN", BASE):
        water = jet.LiquidRenderer(renderer, levels, parcels)
        for i, q in enumerate(states):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            hand = d.body("hand")
            p, rot = hand.xpos, hand.xmat.reshape(3, 3)
            if not np.allclose(arm.fk(q[:7])[-1, :3], np.c_[rot, p], atol=1e-8, rtol=0):
                raise ValueError("A01 wrist mismatch")
            wrist = look_at(p + rot @ [0.035, 0.16, 0.075], p + rot @ [0.115, 0, 0.15], -rot[:, 0])
            pair = [lab_pose(), wrist]
            water.index = i
            views = [render(water, m, d, c, f) for c, f in zip(pair, fov)]
            rgb.append([v[0] for v in views])
            depth.append([v[1] for v in views])
            poses.append(pair)
            hands.append(np.c_[rot, p])
    with dest.open("xb") as fp:
        np.savez_compressed(fp, rgb=rgb, depth_mm=depth, T=poses, hand=hands, fov=fov, ticks=ticks)


if __name__ == "__main__":
    if int(sys.argv[2]) != 0:
        raise ValueError("Only A01 case 0 is wired")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if sys.argv[1] == "simulate":
        produce(0, Path(sys.argv[3]))
    elif sys.argv[1] == "render":
        visualize(Path(sys.argv[3]), Path(sys.argv[4]))
