"""Validate the current A05 pilot and preserve measured left and right pad signals."""

import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from ..current import LOCK, digest, read
from .cell_data import joint14
from .geometry import CAMS, pinhole
from .kinematic import tuning_mel
from .native_evidence import decision_windows, pcm16
from .rig import FOV, WRIST_FOV, lab_pose
from .studio import FELT_SHA

RATE = 720
PILOT = "piper-peg"
ASSEMBLY = "piper_neote"
SOURCE = "A05_coupled_piper_peg"
AUDIO = "A05_dual_piper_PCM16"
WORKER = Path(__file__).with_name("peg_arm.py")
VERSION = "A05-Iteration-1"
EVENTS = np.array([105, 235, 354, 496])
FRAME = np.arange(1, 659)
CALIBRATION = [FOV, WRIST_FOV, WRIST_FOV]
K = np.stack([pinhole(112 / np.tan(np.deg2rad(f) / 2)) for f in CALIBRATION])
CAP = np.tile([30.0, 30.0, 22.0, 8.0, 8.0, 8.0, 10.0, 10.0], 2)
ORIGIN = [0.656457902055521, 0.07876198591337516, 0.03422166155464529]
BASIS = Rotation.from_euler("ZX", [0.333, -0.1295]).as_matrix()
EYE = np.array([0.04765931363, 0, 0.06088345251])
AXES = np.array([[0, 0.5582737434, -0.8296568131], [-1, 0, 0], [0, 0.8296568131, 0.5582737434]])


def check_evidence(raw, record):
    r = read(raw / "metrics.json")
    lock = read(LOCK)
    kit = "audio/Twin26-Team-20261213/baseline/Twin26-20261215-r1/files/"
    home = "audio/SenseTwin-Audio-Engine-V2/"
    keys = [kit + "piper/A05/" + name for name in ("bearing.xml", "pieces.json", "dynamics.py", "ear.py")]
    keys += [kit + "piper/" + name for name in ("inverse.py", "arms.py")]
    keys += [home + "R1-Audio-Check/" + name for name in ("scan.py", "verify_audio.py")]
    robot = kit + "tasks/D06/piper-neote/"
    keys += [robot + k for k in ("kin.py", "dimensions.json", "source/piper.urdf", "model/piper_neote.xml")]
    keys += [k for k in lock if k.startswith((home + VERSION + "/", robot + "model/meshes/"))]
    deps = {k: lock[k][-1] for k in keys}
    pick = home + VERSION + "/plectrum.py"
    deps[pick] = read(LOCK.with_name("visuals.lock.json"))[pick][1]
    for name in ("twin26_audio/__init__.py", "twin26_audio/string.py"):
        deps[name] = lock["audio/temp/a500-a01/" + name][-1]
    if (
        record["code"] != "A05"
        or record["passed"] is not True
        or record["lock_sha256"] != digest(LOCK)
        or not record["version"] == r["version"] == VERSION
        or not record["arm_pilot"] == r["arm_pilot"] == PILOT
        or not record["case"] == r["case"] == 0
        or r["worker_sha256"] != digest(WORKER)
        or r["passed"] is not True
        or record["trajectory_sha256"] != digest(raw / "arm.npz")
        or record["metrics_sha256"] != digest(raw / "metrics.json")
        or not record["mic_sha256"] == r["mic_sha256"] == digest(raw / "mic.wav")
        or r["physics"] != dict(mujoco="3.12.0", numpy="1.26.4", sha256=deps)
    ):
        raise ValueError("Unverified A05 worker, case, trajectory or physics")


def plucks(tip):
    # Invert the instrument transform before testing the physical tip sweep.
    x, y, z = ((tip - ORIGIN) @ BASIS).T
    dx = x + 0.015 + 0.0024 * (y + 0.154) / 0.337
    k = (
        np.flatnonzero(
            (dx[:-1] > 0) & (dx[1:] <= 0) & (abs(z[1:] - 0.074) < 0.001) & (abs(y[1:] - 0.092) < 0.022)
        )
        + 1
    )
    if not np.array_equal(k, EVENTS):
        raise ValueError("Missing or extra A05 measured pick crossing")
    return np.c_[k, y[k] + 0.154, dx[k - 1] - dx[k]]


def pitch(shaft, free, cfg):
    # Re-evaluate the original tension and pitch independently of the listener.
    length = 0.337
    area = np.pi * 0.00043**2
    mu = 1780 * area
    bend = 4.6e9 * np.pi * 0.00043**4 / 4 * (np.pi / length) ** 2
    active = np.sign(shaft) * max(0.0, abs(shaft) - cfg["slack"]) * cfg["coupling"]
    tension = (
        (2 * length * (440 * 2 ** (-18 / 1200))) ** 2 * mu
        - bend
        + 4.6e9 * area / 0.402 * 0.0036 / 14.0 * active
    )
    if free:
        tension *= 2 ** (cfg["settling_cents"] / 600.0)
    return tension, np.sqrt((tension + bend) / mu) / (2 * length)


def check_music(a, t, r):
    score = r["native_score"]
    tr = t["track"]
    pcm = t["pcm"]
    if (
        (score["seed"], score["offset"], score["goal"], score["mode"]) != (7210000, -18, 440, "normal")
        or score["passed"] is not True
        or not score["released"]
        or score["checks"]
        != {k: True for k in ("held", "unheld", "stable", "confirmed", "intonation", "kinematics")}
        or pcm.shape != (660 * 1600,)
        or pcm.dtype != np.int16
        or len(pcm) != r["regenerated_samples"]
        or hashlib.sha256(pcm.tobytes()).hexdigest() != r["audio_sha256"]
        or not np.array_equal(
            t["listening_samples"], decision_windows("A05", score, pcm, {"trial/fed": t["fed"]})
        )
        or not np.array_equal(t["listening_samples"], np.c_[EVENTS, EVENTS + 12, EVENTS + 12] * 1600)
        or not np.array_equal(tr[:, 0], a["post"][:, 16])
        or not np.array_equal(tr[:, 1:3], a["loads"][:, 2:])
        or not np.array_equal(tr[:, 7:], t["q"][:, 14:])
        or np.min(tr[105:367, 1:3]) <= 0.01
        or np.max(tr[435:, 1:3]) >= 0.001
        or np.max(tr[435:, 3]) >= -0.04
        or np.ptp(tr[435:, 0]) >= 0.001
    ):
        raise ValueError("A05 native sound, held interval or release changed")
    sweep = plucks(a["post"][:, 17:20])
    if not np.allclose(sweep, a["crossings"], rtol=0, atol=1e-12):
        raise ValueError("A05 pick coordinates differ from the measured excitation")
    cfg = score["config"]
    for j, (i, kind) in enumerate(zip(EVENTS, ("tighten", "tighten", "release", "confirmed"))):
        e = score["events"][j]
        tension, hz = pitch(tr[i, 0], j == 3, cfg)
        if (
            (e["frame"], e["decision"], e["kind"], e["free"], e["held"]) != (i, i + 12, kind, j == 3, j < 3)
            or not np.array_equal(e["loads"], a["loads"][i, 2:])
            or not np.allclose(
                [e["tension"], e["hz_true"], e["shaft"], e["depth"]],
                [tension, hz, tr[i, 0], sweep[j, 2] * cfg["transfer"][j]],
                rtol=0,
                atol=1e-10,
            )
        ):
            raise ValueError("A05 event, pitch or pick excursion mismatch")
    angle = np.zeros(660)
    for j, (value, start, end) in enumerate(score["turns"]):
        if start != EVENTS[j] + 17 or end - start != (94, 78)[j] or value != score["events"][j]["radians"]:
            raise ValueError("A05 premature or changed tuning correction")
        t0 = np.clip((np.arange(660) - start) / (end - start), 0.0, 1.0)
        angle += value * t0**3 * (10 - 15 * t0 + 6 * t0 * t0)
    # After unloading, the empty wrist returns to neutral while the peg stays put.
    h = np.clip((np.arange(660) - 442) / (579 - 442), 0.0, 1.0)
    angle *= 1 - h**3 * (10 - 15 * h + 6 * h * h)
    final = pitch(tr[-1, 0], True, cfg)[1]
    cents = 1200 * np.log2(final / 440.0)
    if (
        len(score["turns"]) != 2
        or not np.allclose(tr[:, 6], angle, rtol=0, atol=1e-11)
        or max(abs(cents), abs(1200 * np.log2(hz / 440.0))) >= 1
        or not np.allclose([final, cents], [score["final_hz"], score["final_cents"]], atol=1e-10, rtol=0)
    ):
        raise ValueError("A05 tuning target or post-release score changed")


def contacts(rows, loads):
    if (
        rows.ndim != 2
        or rows.shape[1] != 5
        or not len(rows)
        or not np.isfinite(rows).all()
        or (rows[:, :2] % 1).any()
        or not np.isin(rows[:, 1], np.arange(4)).all()
        or rows[0, 0] < 0
        or rows[-1, 0] >= 15840
        or (np.diff(rows[:, 0]) < 0).any()
        or (rows[:, 4] <= 0).any()
        or np.any(abs(rows[:, 2:4]) > [12.55, 8.05])
    ):
        raise ValueError("A05 invalid pick or rotor contacts")
    avg = rows.copy()
    avg[:, 0] //= 24
    avg[:, 4] /= 24
    force = np.zeros((660, 4))
    np.add.at(force, tuple(avg[:, :2].astype(int).T), avg[:, 4])
    if not np.array_equal(loads, force) or np.any(force[:, :2] <= 0):
        raise ValueError("A05 lost plectrum grip or changed load")
    selected = avg[(avg[:, 0] >= 1) & (avg[:, 0] < 659)]
    selected[:, 0] -= 1
    return selected


def decode(a, t, r, T):
    for group, shapes in (
        (
            a,
            dict(
                state=(15840, 24),
                velocity=(15840, 23),
                actuation=(15840, 16),
                reference=(15840, 16),
                post=(660, 24),
                loads=(660, 4),
                crossings=(4, 3),
                terminal_velocity=(23,),
                hand=(658, 2, 3, 4),
            ),
        ),
        (t, dict(q=(660, 16), pick=(660, 4, 4), track=(660, 9), fed=(4, 19200))),
    ):
        for name, shape in shapes.items():
            if group[name].shape != shape or not np.isfinite(group[name]).all():
                raise ValueError("A05 invalid " + name)
    keys = ("state", "velocity", "actuation", "post", "loads", "crossings", "contacts", "terminal_velocity")
    q = t["q"]
    prev = np.vstack((q[0], q[:-1]))
    ref = prev[:, None, :] + (q - prev)[:, None, :] * (np.arange(24)[None, :, None] / 24)
    if (
        r["hz"] != RATE
        or r["ticks"] != 15840
        or r["replay_max_error"] != {k: 0.0 for k in keys}
        or not np.array_equal(a["indices"], FRAME)
        or not np.array_equal(a["post"][:-1], a["state"][24::24])
        or not np.allclose(a["reference"], ref.reshape(-1, 16), rtol=0, atol=1e-9)
        or np.any(abs(a["actuation"]) >= CAP)
        or not np.array_equal(abs(a["actuation"]).max(0), r["peak_effort"])
        or not np.array_equal(abs(a["velocity"][:, :16]).max(0), r["peak_velocity"])
        or r["controller"]
        != dict(
            limits=CAP.tolist(),
            frequency=np.tile([245.0] * 6 + [float(np.sqrt(12000.0 / 0.067))] * 2, 2).tolist(),
            pick_preload_N=1.0,
            pick_mass_kg=0.00085,
        )
        or not np.allclose(a["post"][:, :16], q, rtol=0, atol=0.0002)
        or np.linalg.norm(a["post"][:, 17:20] - t["pick"][:, :3, 3], axis=1).max() > 0.001
        or not np.allclose(np.linalg.norm(a["post"][:, 20:], axis=1), 1.0, rtol=0, atol=1e-10)
    ):
        raise ValueError("A05 servo, pick or replay changed")
    check_music(a, t, r)
    hand = a["hand"]
    rot = hand[:, :, :, :3]
    if (
        T.shape != (658, 3, 4, 4)
        or not np.allclose(T[:, 0], lab_pose(), rtol=0, atol=1e-8)
        or not np.allclose(T[:, 1:, :3, :3], rot @ AXES, atol=1e-9, rtol=0)
        or not np.allclose(T[:, 1:, :3, 3], hand[:, :, :, 3] + rot @ EYE, atol=1e-9, rtol=0)
    ):
        raise ValueError("Detached A05 camera")
    return a["post"][1:-1, :16], q[2:], contacts(t["substeps"], a["loads"])


def timing():
    t = FRAME / 30
    return np.repeat(np.c_[t, t, t, np.ones(len(FRAME))][:, None, :], 3, axis=1)


def read_arm(source, images, evidence):
    with np.load(source, allow_pickle=False) as z:
        a = dict(z)
    r = read(source.with_name("metrics.json"))
    with np.load(images, allow_pickle=False) as z:
        if not np.array_equal(z["fov"], CALIBRATION):
            raise ValueError("A05 camera FOV changed")
        rgb, depth, T, a["hand"], a["indices"] = (z[k] for k in ("rgb", "depth_mm", "T", "hand", "indices"))
    t = {k: a.pop(k) for k in ("track", "pcm", "fed", "q", "pick")}
    if not np.array_equal(t["pcm"], pcm16(source.with_name("mic.wav"))):
        raise ValueError("A05 WAV mismatch")
    t["substeps"] = a.pop("contacts")
    t["listening_samples"] = decision_windows("A05", r["native_score"], t["pcm"], {"trial/fed": t["fed"]})
    x, y, rows = decode(a, t, r, T)
    render = dict(
        **r,
        backend="mujoco_egl",
        native_hz=RATE,
        solver="3.12.0",
        whole_arm=True,
        virtual_wrist=True,
        lab_surface_sha256=FELT_SHA,
        depth_samples=1,
        studio="lab_felt_v5_heightfield",
        fidelity="Two driven PiPERs. Free pick initially between pads. Native reduced pluck and bearing. No string reaction or instrument body contacts.",
        wrist_mount="Current PiPER model wrist camera on each hand",
        native_command="Per arm six radians and two slides (m). Policy uses the first slide per arm.",
        timeline="After step i, action i+1. Audio strictly before i/30. Mean pad traction over the preceding 24 substeps.",
        audio_driver="Measured tip passage and shaft drive the original string and room model.",
    )
    return dict(
        state=joint14(x),
        target=joint14(y),
        x=x,
        action=y,
        peg=a,
        tuning=t,
        contacts=rows,
        rgb=rgb,
        depth_mm=depth,
        T=T,
        index=np.arange(658),
        timing=timing(),
        source=SOURCE,
        hashes=evidence,
        cameras=CAMS[1],
        K=K,
        pcm=t["pcm"][1600:-1600].astype("f") / 32768,
        audio_source=AUDIO,
        render=render,
    )


def verify_archive(ep, meta):
    r = meta["render"]
    if (
        meta["robot"]["name"] != ASSEMBLY
        or meta["source"]["capture"] != SOURCE
        or meta["source"]["case"] != 0
        or meta["space"] != "joint"
        or r["arm_pilot"] != PILOT
        or r["native_hz"] != RATE
        or not r["whole_arm"]
        or not r["passed"]
    ):
        raise ValueError("Unexpected A05 embodiment")
    a = {k: v[:] for k, v in ep["native/peg"].items()}
    t = {k: v[:] for k, v in ep["native/tuning"].items()}
    s = ep["observation.sensors"]
    mic = s["audio:mic"]
    views = [s["depth:" + cam] for cam in CAMS[1]]
    x, y, rows = decode(a, t, r, np.stack([v["camera_to_world_m"][:] for v in views], axis=1))
    if (
        not np.array_equal(ep["timestamp"][:], FRAME / 30)
        or any(not np.array_equal(v["timing"][:], timing()[:, i]) for i, v in enumerate(views))
        or not np.allclose(np.stack([v["K"][:] for v in views]), K, atol=1e-8, rtol=0)
        or not np.array_equal(ep["native/state"][:], x)
        or not np.array_equal(ep["native/command"][:], y)
        or not np.array_equal(ep["observation.state"][:], joint14(x).astype("f"))
        or not np.array_equal(ep["action"][:], joint14(y).astype("f"))
        or not np.array_equal(ep["native/contact_rows"][:], rows)
        or not np.array_equal(ep["native/normal_load_N"][:], a["loads"][1:-1])
        or mic.attrs["source"] != AUDIO
        or not np.array_equal(mic["waveform"][:], t["pcm"][1600:-1600].astype("f") / 32768.0)
        or not np.allclose(mic["values"][:], tuning_mel(t["pcm"]), rtol=0, atol=1e-6)
    ):
        raise ValueError("A05 archive changed clock, controls, contacts or microphone")
