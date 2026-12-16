"""Joint-space inspection of the A02 Panda dose and its three-DOF bottle."""

import hashlib
from pathlib import Path
import numpy as np

from ..current import LOCK, digest, read
from .geometry import CAMS
from .rig import FOV, WRIST_FOV, lab_pose, look_at
from .can_data import intrinsics
from .native_evidence import pcm16
from .signals import organize, pre_action_mel
from .studio import FELT_SHA

PILOT = "panda-bead"
ASSEMBLY = "panda_2f85_a02"
SOURCE = "A02_coupled_panda_2f85"
VERSION = "A02-Iteration-7"
AUDIO = "A02_native_continuous_PCM16"
WORKER = Path(__file__).with_name("bead_arm.py")
MOUNT = "panda_side_negative_x_90mm"
RATE = 2000
LIMIT = np.array([87.0] * 4 + [12.0] * 3 + [2.0] * 6)
CHECKS = set("dose accounted stable home released transport".split())


def bottle_gap(xy, s):
    # Coordinates in measured pad axes. Beam inward along +/-Y, in-plane X and Z.
    if s.shape != (14,) or not np.isfinite(s).all() or s[1] not in (0, 1):
        raise ValueError("Invalid A02 pad frame")
    side = int(s[1])
    base = s[2:5]
    R = s[5:].reshape(3, 3)
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-8, rtol=0) or not np.isclose(np.linalg.det(R), 1):
        raise ValueError("Invalid A02 pad rotation")
    phase = (np.arange(24) + 0.5) * np.pi / 12
    normals = np.c_[np.cos(phase), np.sin(phase), np.zeros(24)] @ R.T
    axis = 1 if side == 0 else -1
    direction = normals[:, 1] * axis
    origin = np.c_[xy[:, 0], np.zeros(len(xy)), xy[:, 1]]
    slack = 24.05 * np.cos(np.pi / 24) - (origin - base) @ normals.T
    selected = direction < -1e-9
    gap = np.max(slack[:, selected] / direction[selected], axis=1)
    positive = direction > 1e-9
    far = np.min(slack[:, positive] / direction[positive], axis=1)
    height = (origin - base) @ R[:, 2] + gap * axis * R[1, 2]
    if (
        not np.isfinite(gap).all()
        or gap.min() < 0
        or (gap > far).any()
        or (slack[:, ~(positive | selected)] < 0).any()
        or height.min() < 8.0
        or height.max() > 63.0
    ):
        raise ValueError(f"Outside bottle barrel {height.min()} {height.max()} {gap.min()}")
    return gap - gap.min()


def check_trial(m):
    score = m["score"]
    r = m["report"]
    for item in (score, m["measured_score"]):
        if (
            item["passed"] is not True
            or item["cup"] != 1
            or item["bottle"] != 5
            or set(item["checks"]) != CHECKS
            or any(x is not True for x in item["checks"].values())
        ):
            raise ValueError("A02 failed one or more original checks")
    if (
        r["seed"] != 7180000
        or r["target"] != 1
        or r["muted"] is not False
        or r["feedback"] is not True
        or score["valid"] is not True
        or score["count_ok"] is not True
        or score["geometry"] is not True
        or score["estimate"] != r["estimate"]
        or r["estimate"] != r["cup"]
        or r["cup"] != 1
        or score["contacts"] != score["heard"]
        or score["contacts"] != [1]
        or not 0 <= score["max_overlap_mm"] < 1.9
        or score["max_overlap_mm"] != r["max_overlap_mm"]
        or r["fps"] != 60
        or r["sample_rate"] != 48000
        or r["mass_g"] != 16.84
        or r["bore_mm"] != 19
        or r["seconds"] != 13.5
        or len(r["decisions"]) != 1
        or len(r["pulses"]) != 1
        or len(m["audio_audit"]) != 1
        or m["replay_max_error"] != [0.0] * 4
        or m["saturated"] != [0] * 13
        or m["controller"] != dict(arm_rate=310.0, jaw_rate=165.0, preload_m=0.00115, limits=LIMIT.tolist())
    ):
        raise ValueError("Unexpected A02 dose, controls or torque replay")


def check_evidence(raw, record):
    m = read(raw / "metrics.json")
    lock = read(LOCK)
    deps = m["physics"]["sha256"]
    required = {
        "A.xml",
        "cup.usdc",
        "physics.py",
        "robot.py",
        "arm.py",
        "pour.py",
        "check.py",
        "run.py",
        "dose.py",
        "pace.py",
        "single.py",
        "third.py",
        "live_task.py",
        "prefix.py",
        "runner.py",
        "trials.py",
        "packet_physics.py",
        "profile100.py",
        "verify_audio.py",
        "sources.json",
        "simulate.py",
        "sensetwin-0.1.0-py3-none-any.whl",
    }
    if (
        record["code"] != "A02"
        or record.get("arm_pilot") != PILOT
        or record.get("passed") is not True
        or record["case"] != 0
        or record["version"] != VERSION
        or record["lock_sha256"] != digest(LOCK)
        or m["arm_pilot"] != PILOT
        or m["version"] != VERSION
        or m["case"] != 0
        or m["passed"] is not True
        or m["worker_sha256"] != digest(WORKER)
        or record["trajectory_sha256"] != digest(raw / "arm.npz")
        or record["metrics_sha256"] != digest(raw / "metrics.json")
        or not record["mic_sha256"] == m["mic_sha256"] == digest(raw / "mic.wav")
        or (m["physics"]["mujoco"], m["physics"]["numpy"]) != ("3.12.0", "1.26.4")
        or len(deps) != len(required)
        or {Path(k).name for k in deps} != required
        or any(k not in lock or lock[k][-1] != v for k, v in deps.items())
        or m["hz"] != RATE
        or m["ticks"] != 27000
        or m["unintended_contacts"]
        or not m["joint_margin_deg"] > 0
    ):
        raise ValueError("Unverified A02 Panda pilot or dynamics assets")
    check_trial(m)


def sample_contacts(a):
    ticks = a["ticks"]
    n = len(ticks)
    rows = a["contacts"]
    _, forces, excluded = organize(rows, len(a["state"]), False)
    if (
        excluded
        or not len(rows)
        or np.any(rows[:, 4] <= 0)
        or not np.allclose(forces, a["loads"][:, 2:4], rtol=0, atol=1e-9)
    ):
        raise ValueError("A02 measured finger loads differ from the contact stream")
    selected = rows[np.isin(rows[:, 0], ticks - 1)].copy()
    selected[:, 0] = np.searchsorted(ticks, selected[:, 0] + 1)
    surf = a["surfaces"].copy()
    if (
        surf.ndim != 2
        or surf.shape[1] != 14
        or not np.isfinite(surf).all()
        or (surf[:, :2] % 1).any()
        or not np.isin(surf[:, 0], ticks - 1).all()
    ):
        raise ValueError("A02 barrel surface out of sync")
    surf[:, 0] = np.searchsorted(ticks, surf[:, 0] + 1)
    index = {(int(row[0]), int(row[1])): row for row in surf}
    if len(index) != len(surf) or set(index) != {tuple(x) for x in selected[:, :2]} or not len(index):
        raise ValueError("Expected one A02 barrel surface per loaded finger")
    return selected, index


def command_ticks(n):
    return (np.arange(1, n + 1) * RATE + 29) // 30


def verify_audio(pcm, r, audit):
    start = round(r["pulses"][0]["start"] * 48000)
    d = r["decisions"][0]
    packets = audit["packet_count"]
    stop = start + 960 * packets
    if (
        pcm.dtype != np.dtype("<i2")
        or pcm.shape != (648000,)
        or not np.any(pcm)
        or d["start"] != 4.85
        or start != 232800
        or not 40 <= packets <= 88
        or stop != audit["decision_sample"]
        or abs(packets * 0.02 - d["trigger_s"]) > 1e-10
        or audit["command_sample"] != round((d["start"] + d["command_s"]) * 48000)
        or not stop <= audit["command_sample"] < start + 110400
        or hashlib.sha256(pcm[start:stop].tobytes()).hexdigest() != audit["prefix_sha256"]
    ):
        raise ValueError("A02 microphone prefix or return timing changed")
    return np.array([[start, stop, audit["command_sample"]]], dtype=np.int64)


def decode(a, beads, m, T):
    check_trial(m)
    n = 404
    for name, shape in dict(
        state=(27000, 58),
        velocity=(27000, 52),
        reference=(27000, 13),
        actuation=(27000, 13),
        gap=(27000,),
        plan=(27000, 3),
        loads=(27000, 5),
        terminal=(58,),
        hand=(n, 3, 4),
    ).items():
        if a[name].shape != shape or not np.isfinite(a[name]).all():
            raise ValueError("Invalid A02 stream " + name)
    ticks = a["ticks"]
    q = a["state"]
    sampled = q[np.rint(np.arange(810) * RATE / 60).astype(int)]
    frames = np.c_[sampled[:, :3], sampled[:, 3:45].reshape(-1, 6, 7)[:, :, :3].reshape(810, 18)]
    ref = a["reference"]
    commands = command_ticks(n)
    effort = abs(a["actuation"])
    if (
        ticks.dtype.kind not in "iu"
        or not np.array_equal(ticks, np.arange(1, n + 1) * RATE // 30)
        or not np.array_equal(commands, a["command_ticks"])
        or not np.array_equal(frames, beads["frames"])
        or np.any(effort >= LIMIT)
        or not np.array_equal(effort.max(0), m["peak_effort"])
        or not np.array_equal(abs(a["velocity"][:, 39:46]).max(0), m["peak_velocity"])
        or not np.array_equal(a["loads"].max(0), m["peak_force"])
        or np.any(a["loads"] < 0)
        or np.any((a["gap"] <= 0) | (a["gap"] > 0.0873))
        or not (a["gap"][-800:] > 0.07).all()
        or a["gap"].min() > 0.0495
        or not np.all(ref[:, 7:] == ref[:, 7:8])
    ):
        raise ValueError("A02 state, control or original geometry mismatch")
    for i, h in enumerate(a["hand"]):
        p, R = h[:, 3], h[:, :3]
        wrist = look_at(p + R @ [-0.09, 0, 0.06], p + R @ [0, 0, 0.215], -R[:, 0])
        if wrist[2, 3] <= 0 or not np.allclose(T[i], [lab_pose(), wrist], atol=1e-7, rtol=0):
            raise ValueError("A02 hand camera below table or detached")
    spans = verify_audio(beads["pcm"], m["report"], m["audio_audit"][0])
    if not np.array_equal(spans, beads["listening_samples"]):
        raise ValueError("A02 listening boundaries moved")
    rows, index = sample_contacts(a)
    angle = ref[commands, 7]
    width = 2 * (0.0436434 + 0.038209 * (np.cos(angle) - 1) - 0.042505 * np.sin(angle))
    return np.c_[q[ticks, 45:52], a["gap"][ticks]], np.c_[ref[commands, :7], width], rows, index


def read_arm(source, images, evidence):
    m = read(source.with_name("metrics.json"))
    with np.load(source, allow_pickle=False) as z:
        a = dict(z)
    with np.load(images, allow_pickle=False) as z:
        if not np.array_equal(z["ticks"], a["ticks"]) or not np.array_equal(z["fov"], [FOV, WRIST_FOV]):
            raise ValueError("A02 camera clock or calibration mismatch")
        rgb, depth, T, a["hand"] = (z[k] for k in ("rgb", "depth_mm", "T", "hand"))
    a["command_ticks"] = command_ticks(len(a["ticks"]))
    pcm = pcm16(source.with_name("mic.wav"))
    r = m["report"]
    beads = dict(
        pcm=pcm,
        frames=a.pop("frames"),
        strikes=a.pop("strikes"),
        listening_samples=verify_audio(pcm, r, m["audio_audit"][0]),
    )
    state, target, contacts, index = decode(a, beads, m, T)
    ts = np.arange(1, len(state) + 1) / 30
    exposure = a["ticks"] / RATE
    timing = np.repeat(np.c_[exposure, exposure, ts, np.ones(len(ts))][:, None, :], 2, axis=1)
    render = dict(
        backend="mujoco_egl",
        arm_pilot=PILOT,
        native_hz=RATE,
        solver="3.12.0",
        whole_arm=True,
        fidelity="Panda and coupled 2F85. Passive bottle constrained to original planar mechanism",
        virtual_wrist=True,
        wrist_mount=MOUNT,
        lab_surface_sha256=FELT_SHA,
        depth_samples=1,
        studio="lab_felt_v5_heightfield",
        max_exposure_age_s=float(np.max(ts - exposure)),
        native_command="7 arm targets in rad and 2F85 opening in m. State at floor tick, reference at ceil tick",
        loads="bead to cup and bottle, left and right pad, bottle to desk (N)",
        audio_driver="A02 bead strikes and steel vessel only. Listener consumes 20 ms packets",
        **{
            k: m[k]
            for k in (
                "controller",
                "score",
                "measured_score",
                "report",
                "audio_audit",
                "replay_max_error",
                "peak_force",
                "peak_effort",
                "peak_velocity",
                "joint_margin_deg",
                "saturated",
                "physics",
                "pad_depth_mm",
            )
        },
    )
    return dict(
        state=state,
        x=state,
        target=target,
        action=target,
        bead=a,
        beads=beads,
        surface_index=index,
        gap_model=bottle_gap,
        contacts=contacts,
        rgb=rgb,
        depth_mm=depth,
        T=T,
        index=np.arange(len(ts)),
        timing=timing,
        source=SOURCE,
        hashes=evidence,
        cameras=CAMS[0],
        K=intrinsics(),
        pcm=pcm[1600:].astype("f") / 32768.0,
        audio_source=AUDIO,
        render=render,
    )


def verify_archive(ep, meta):
    m = meta["render"]
    if (
        meta["robot"]["name"] != ASSEMBLY
        or meta["source"]["capture"] != SOURCE
        or meta["space"] != "joint"
        or m["arm_pilot"] != PILOT
        or m["native_hz"] != RATE
        or m["wrist_mount"] != MOUNT
    ):
        raise ValueError("Unexpected A02 Panda capture")
    a = {k: v[:] for k, v in ep["native/bead"].items()}
    beads = {k: v[:] for k, v in ep["native/beads"].items()}
    s = ep["observation.sensors"]
    mic = s["audio:mic"]
    views = [s["depth:" + cam] for cam in CAMS[0]]
    T = np.stack([v["camera_to_world_m"][:] for v in views], axis=1)
    x, y, rows, _ = decode(a, beads, m, T)
    pcm = beads["pcm"].astype("f") / 32768.0
    sec = np.arange(1, len(x) + 1) / 30
    exposure = a["ticks"] / RATE
    if (
        not np.array_equal(ep["timestamp"][:], sec)
        or any(not np.array_equal(v["timing"][:, :3], np.c_[exposure, exposure, sec]) for v in views)
        or not np.allclose(np.stack([v["K"][:] for v in views]), intrinsics(), rtol=0, atol=1e-8)
        or not np.array_equal(ep["native/state"][:], x)
        or not np.array_equal(ep["native/command"][:], y)
        or not np.array_equal(ep["observation.state"][:], x.astype("f"))
        or not np.array_equal(ep["action"][:], y.astype("f"))
        or not np.array_equal(ep["native/contact_rows"][:], rows)
        or "force:beads" in s
        or mic.attrs["source"] != AUDIO
        or not np.array_equal(mic["waveform"][:], pcm[1600:])
        or not np.allclose(mic["values"][:], pre_action_mel(pcm)[1:], rtol=0, atol=1e-6)
    ):
        raise ValueError("A02 lost pre-action timing, finger contact, arm state or audio")
