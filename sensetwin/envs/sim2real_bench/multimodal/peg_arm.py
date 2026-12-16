"""A05-Iteration-1 with contact-driven pick, tuning shaft and two driven arms."""

import sys, os, json, hashlib
from unittest.mock import patch
from scipy.io import wavfile


def render_arm(source, dest):
    # Import the same laboratory view and current instrument geometry as the fixture.
    import ukulele as u
    from rig import ROT
    import numpy as np
    from scipy.spatial.transform import Rotation

    with np.load(source, allow_pickle=False) as z:
        q = z["post"]
        np.testing.assert_array_equal(q[:, 16], z["track"][:, 0])
    model = u.make_model()
    a = u.mj.MjData(model)
    fov = [u.FOV, u.WRIST_FOV, u.WRIST_FOV]
    images = []
    depths = []
    poses = []
    hands = []
    with u.mj.Renderer(model, height=224, width=224, max_geom=3000) as renderer:
        for row in q[1:-1]:
            a.qpos[:] = row[:16]
            u.place(a, model, "body", u.h.place(u.d.ORIGIN), ROT @ u.d.AX)
            u.place(a, model, "rest", u.h.place(u.d.REST), ROT)
            u.place(a, model, "rotor", u.h.place(u.d.PEG), ROT @ u.d.AX @ u.d.rot("x", u.h.PHASE + row[16]))
            u.place(a, model, "pick", row[17:20], Rotation.from_quat(row[[21, 22, 23, 20]]).as_matrix())
            u.mj.mj_forward(model, a)
            cams = [u.lab_pose()]
            hand = []
            for arm in "LR":
                g = a.body(arm + "/aloha_gripper_link")
                hand.append(np.c_[g.xmat.reshape(3, 3), g.xpos])
                sensor = a.camera(arm + "/wrist")
                T = np.eye(4)
                T[:3, :3] = sensor.xmat.reshape(3, 3)
                T[:3, 3] = sensor.xpos
                cams.append(T)
            views = [u.render(renderer, model, a, cam, theta) for cam, theta in zip(cams, fov)]
            poses.append(cams)
            hands.append(hand)
            images.append([v[0] for v in views])
            depths.append([v[1] for v in views])
    with dest.open("xb") as out:
        np.savez_compressed(
            out, rgb=images, depth_mm=depths, T=poses, hand=hands, fov=fov, indices=np.arange(1, 659)
        )


if __name__ == "__main__":
    if sys.argv[2] != "0":
        raise ValueError("A05 pilot supports case 0 only")
    if sys.argv[1] == "render":
        from pathlib import Path

        render_arm(Path(sys.argv[3]), Path(sys.argv[4]))
        sys.exit(0)
    if sys.argv[1] != "simulate":
        raise ValueError("Unknown A05 command")

import tune

tune.setup()
import rig as h, tuning, plectrum
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as R

d = h.d
mj = d.mj
cfg = tuning.conditions(7210000)


def fmt(value):
    return " ".join("%.15g" % x for x in np.ravel(value))


def quat(A):
    return fmt(R.from_matrix(A).as_quat()[[3, 0, 1, 2]])


ROOT = Path(os.environ["SENSETWIN_TASK_ROOT"])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dependencies():
    files = [h.HERE / name for name in ("tune.py", "tuning.py", "rig.py", "plectrum.py")]
    files += list((h.HERE / "dist").glob("sensetwin-*.whl"))
    files += [h.HERE.parent / "R1-Audio-Check" / name for name in ("scan.py", "verify_audio.py")]
    files += [h.BASE / name for name in ("bearing.xml", "pieces.json", "dynamics.py", "ear.py")]
    files += [h.BASE.parent / name for name in ("arms.py", "inverse.py")]
    files += [
        d.PIP / name for name in ("kin.py", "dimensions.json", "source/piper.urdf", "model/piper_neote.xml")
    ]
    files += list((d.PIP / "model/meshes").glob("*.stl"))
    deps = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
    for name in ["twin26_audio", "twin26_audio.string"]:
        path = Path(sys.modules[name].__file__)
        deps["twin26_audio/" + path.name] = digest(path)
    return deps


def build():
    root = ET.parse(d.PIP / "model/piper_neote.xml").getroot()
    root.find("compiler").set("meshdir", str(d.PIP / "model/meshes"))
    w = root.find("worldbody")
    assets = root.find("asset")
    base = w.find("body")
    w.remove(base)
    gear = ET.parse(h.BASE / "bearing.xml")
    opt = gear.find("option")
    root.find("option").attrib.update(opt.attrib)
    root.find("option").set("gravity", "0 0 -9.81")
    # The native bearing is gravity neutral. Restore gravity on the arms and the free pick only.
    for tag, pos in zip("LR", h.BASES[::-1]):
        arm = deepcopy(base)
        arm.set("pos", fmt(pos))
        for node in arm.iter():
            if "name" in node.attrib:
                node.set("name", tag + "/" + node.get("name"))
            if node.tag == "geom" and node.get("name", "").endswith("finger_grip_pad_col"):
                if tag == "R":
                    node.attrib.update(gear.find("default/geom").attrib)
                    node.set("friction", f"{cfg['friction']} .001 .0002")
                    node.set("priority", "2")
                else:
                    node.attrib.update(
                        priority="2",
                        condim="6",
                        friction="1.25 .002 .0002",
                        solref=".004 1",
                        solimp=".90 .98 .00010",
                    )
        w.append(arm)
    assets.append(gear.find(".//mesh[@name='button']"))
    shaft = gear.find("worldbody/body")
    shaft.attrib.update(pos=fmt(h.place(d.PEG)), quat=quat(h.ROT @ d.AX @ d.rot("x", h.PHASE)), gravcomp="1")
    shaft.find("geom").attrib.update(
        gear.find("default/geom").attrib,
        contype="1",
        conaffinity="1",
        friction=f"{cfg['friction']} .001 .0002",
    )
    w.append(shaft)
    v, t = plectrum.geometry()
    ET.SubElement(assets, "mesh", name="pick", vertex=fmt(v * 0.001), face=fmt(t))
    p = ET.SubElement(w, "body", name="pick", pos=fmt(h.place(d.tool(0)[3])), quat=quat(h.PICK_ROT))
    ET.SubElement(p, "freejoint")
    # Independent pilot estimates for an uncalibrated 1.4 mm polymer pick.
    ET.SubElement(p, "inertial", mass=".00085", pos="0 .019 0", diaginertia="5.5e-8 3.6e-8 9e-8")
    ET.SubElement(p, "geom", name="pick", type="mesh", mesh="pick", rgba=".92 .86 .70 1")
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return m, mj.MjData(m)


class Live:
    def __init__(self, replay=None):
        m, a = build()
        self.m = m
        self.d = a
        self.M = np.empty((m.nv, m.nv))
        self.padids = {
            m.geom(s + "/aloha_" + finger + "_finger_grip_pad_col").id: 2 * i + j
            for i, s in enumerate("LR")
            for j, finger in enumerate(("left", "right"))
        }
        self.ff = np.full(16, 245.0)
        self.ff[[6, 7, 14, 15]] = np.sqrt(12000.0 / 0.067)
        self.preload = np.zeros(16)
        self.preload[6:8] = -1.0
        self.limit = np.tile([30.0, 30.0, 22.0, 8.0, 8.0, 8.0, 10.0, 10.0], 2)
        self.loads = []
        self.positions = []
        self.left = h.picker()[0]
        self.events = []
        self.last = None
        self.tip_dx = None
        self.f = np.empty(6)
        self.replay = replay
        self.history = {key: [] for key in ("state", "velocity", "actuation", "reference", "contacts")}
        self.last_targets = []

    def step(self, pose):
        a = self.d
        m = self.m
        i = len(self.positions)
        rot = h.ROT @ d.AX @ d.rot("x", h.PHASE + pose[3]) @ d.tuner(0.0, h.CANT)
        # Convert the native follower's command back to a wrist target.
        pos = h.place(h.CONTACT + d.AX @ d.rot("x", h.PHASE) @ pose[:3])
        arm, ok, _ = d.solve((pos - h.BASES[0])[None, :], rot[None, :, :])
        if not ok[0, 1]:
            raise ValueError(i)
        target = np.r_[self.left[i], arm[0, 1], pose[4:]]
        self.last_targets.append(target)
        self.advance(target)
        return float(a.qpos[16]), self.loads[-1][2:]

    def advance(self, target):
        i = len(self.positions)
        m, a = self.m, self.d
        M = self.M
        ff = self.ff
        padids = self.padids
        if i == 0:
            a.qpos[:16] = target
            self.last = target
        start = self.last
        self.last = target
        load = np.zeros(4)
        for j in range(24):
            ref = start + (target - start) * (j / 24)
            tick = i * 24 + j
            self.history["state"].append(a.qpos.copy())
            self.history["velocity"].append(a.qvel.copy())
            self.history["reference"].append(ref)
            mj.mj_step1(m, a)
            if self.replay is None:
                mj.mj_fullM(m, a, M)
                acc = ff**2 * (ref - a.qpos[:16]) + 2 * ff * (30 * (target - start) - a.qvel[:16])
                tor = a.qfrc_bias[:16] - a.qfrc_passive[:16] + M[:16, :16] @ acc + self.preload
            else:
                tor = self.replay[tick]
            a.qfrc_applied[:16] = np.clip(tor, -self.limit, self.limit)
            self.history["actuation"].append(a.qfrc_applied[:16].copy())
            mj.mj_step2(m, a)

            for t, c in enumerate(a.contact):
                who = [g for g in c.geom if g in padids]
                if len(who) != 1 or m.geom("pick" if padids[who[0]] < 2 else "rotor").id not in c.geom:
                    raise ValueError(f"Unexpected contact {tick}")
                mj.mj_contactForce(m, a, t, self.f)
                if self.f[0] <= 0:
                    continue
                g = who[0]
                side = padids[g]
                finger = m.geom_bodyid[g]
                xyz = a.xmat[finger].reshape(3, 3).T @ (c.pos - a.xpos[finger])
                self.history["contacts"].append(
                    [tick, side, 1000 * xyz[0], 1000 * xyz[2] * (-1 if side % 2 else 1), self.f[0]]
                )
                load[side] += self.f[0] / 24.0
        self.loads.append(load)
        self.positions.append(a.qpos.copy())
        v = d.AX.T @ h.ROT.T @ (a.qpos[17:20] - h.place(d.ORIGIN))
        dx = v[0] - d.stringx(v[1])
        if (
            self.tip_dx is not None
            and self.tip_dx > 0 >= dx
            and abs(v[2] - 0.074) < 0.001
            and abs(v[1] - d.HOLE) < 0.022
        ):
            self.events.append((i, float(v[1] + 0.154), float(self.tip_dx - dx)))
        self.tip_dx = dx
        if a.warning.number.any():
            raise ValueError("A05 unstable integration")

    def output(self):
        return {
            **{k: np.asarray(v) for k, v in self.history.items()},
            "post": np.array(self.positions),
            "loads": np.array(self.loads),
            "crossings": np.array(self.events),
            "terminal_velocity": self.d.qvel.copy(),
        }


def produce(dest):
    h.locked()
    if (mj.__version__, np.__version__, d.SUB, d.END, h.EVENTS) != (
        "3.12.0",
        "1.26.4",
        24,
        660,
        (105, 235, 354, 496),
    ):
        raise ValueError("Unexpected A05 engine")
    sim = Live()
    # The original listener and acceptance function call this interface at 30 Hz.
    # The list is populated only when the freely held tip passes the string.
    with patch.object(d, "Gear", lambda model: sim), patch.object(tuning, "crossings", lambda: sim.events):
        score, trace = tuning.trial(7210000, -18.0, "normal")
    data = sim.output()
    if tuple(data["crossings"][:, 0]) != h.EVENTS:
        raise ValueError("Missing A05 pluck")
    if not np.allclose(trace["q"], sim.last_targets, atol=1.0e-9, rtol=0):
        raise ValueError("Unexpected A05 target")
    # Reintegrate with only the initial condition and recorded efforts.
    other = Live(data["actuation"])
    for i in range(660):
        other.advance(data["state"][0, :16])
    errors = {}
    for k, v in other.output().items():
        if k == "reference":
            continue
        np.testing.assert_array_equal(v, data[k])
        errors[k] = float(np.max(abs(v - data[k])))
    # Regenerate each emitted PCM packet from replayed rotor and pick motion.
    pcm = trace["pcm"]
    prev = tuning.acquire(cfg, 7210000, 0, h.EVENTS[0] * 1600)
    np.testing.assert_array_equal(prev, pcm[: len(prev)])
    for j, (i, pos, dx) in enumerate(other.events):
        end = (h.EVENTS + (660,))[j + 1]
        force, hz = tuning.pitch(-18.0, other.positions[i][16], j == 3, cfg)
        wav = tuning.acquire(cfg, 7210000, j + 1, 1600 * (end - i), force, pos, dx * cfg["transfer"][j])
        np.testing.assert_array_equal(wav, pcm[i * 1600 : end * 1600])
        event = score["events"][j]
        if event["hz_true"] != hz or event["frame"] != i or event["decision"] != i + 12:
            raise ValueError("Changed A05 response")
        np.testing.assert_array_equal(trace["fed"][j], wav[:19200])
    wavfile.write(dest / "mic.wav", 48000, pcm)
    with (dest / "arm.npz").open("xb") as out:
        np.savez_compressed(out, **data, **trace)
    report = dict(
        case=0,
        arm_pilot="piper-peg",
        version="A05-Iteration-1",
        worker_sha256=digest(Path(__file__)),
        mic_sha256=digest(dest / "mic.wav"),
        audio_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),
        regenerated_samples=len(pcm),
        ticks=15840,
        hz=720,
        native_score=score,
        passed=score["passed"],
        physics=dict(mujoco=mj.__version__, numpy=np.__version__, sha256=dependencies()),
        controller=dict(
            limits=sim.limit.tolist(), frequency=sim.ff.tolist(), pick_preload_N=1.0, pick_mass_kg=0.00085
        ),
        peak_effort=abs(data["actuation"]).max(0).tolist(),
        peak_velocity=abs(data["velocity"][:, :16]).max(0).tolist(),
        replay_max_error=errors,
        contact_extents_mm=np.max(abs(data["contacts"][:, 2:4]), axis=0).tolist(),
    )
    (dest / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    produce(Path(sys.argv[3]))
