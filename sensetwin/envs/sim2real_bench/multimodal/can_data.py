"""Validate the coupled A03 pilot, including its complete pre-action listening history."""

import hashlib
from pathlib import Path

import numpy as np

from ..current import LOCK, digest, read
from .geometry import CAMS, pinhole
from .native_evidence import pcm16, decision_windows
from .rig import FOV, WRIST_FOV, lab_pose, look_at
from .signals import organize, pre_action_mel
from .studio import FELT_SHA
from .tin_data import surface_index

PILOT = "panda-can"
SOURCE = "A03_coupled_panda_parallel"
ASSEMBLY = "panda_a03_parallel_slide"
AUDIO = "A03_native_continuous_PCM16"
RATE = 1200
SUB = 40
VERSION = "A03-Iteration-2"
WORKER = Path(__file__).with_name("can_arm.py")
LIMIT = np.array([87.0] * 4 + [12.0] * 3 + [40.0] * 2)
CHECKS = set("shaken held carried released grounded upright centered stable".split())


def check_score(score):
    if (
        score["passed"] is not True
        or len(score["cans"]) != 3
        or any(
            c["passed"] is not True
            or set(c["tests"]) != CHECKS
            or any(v is not True for v in c["tests"].values())
            for c in score["cans"]
        )
    ):
        raise ValueError("Incomplete or failed original A03 can checks")


def check_trial(meta, case):
    r = meta["native_score"]
    check_score(r)
    check_score(meta["command_score"])
    if (
        case not in (0, 1)
        or r["seed"] != 7190000 + case
        or r["truth"] != ([0, 1, 2], [2, 1, 0])[case]
        or r["mode"] != "normal"
        or not 0 <= r["worst_overlap_mm"] < 1.5
        or len(r["clips"]) != 3
        or meta["replay_max_error"] != [0.0] * 4
        or len(meta["audio_audit"]) != 3
        or meta["controller"]
        != {"arm_rate": 310.0, "slide_rate": 580.0, "preload_m": 0.00065, "effort_limits": LIMIT.tolist()}
    ):
        raise ValueError("A03 scene, effort replay or control mismatch")
    for i, (c, audit) in enumerate(zip(r["clips"], meta["audio_audit"])):
        x = audit["measured"]
        if (
            c["slot"] != i
            or c["valid"] is not True
            or c["pred"] != r["truth"][i]
            or (x["dock"], x["reason"], x["max_pcm16_delta"]) != (c["pred"], c["reason"], 0)
            or audit["measured_xyz"] != x
            or audit["measured_gap"] != audit["nominal"]
            or c["stop"] != c["shake"] + 45
            or c["decision"] != c["stop"] + 4
            or (audit["motion_cut"], audit["stop"], audit["decision"])
            != (c["shake"] + 22, c["stop"], c["decision"])
            or not audit["motion_cut"] * 1600 <= audit["first_pcm_change"] < c["stop"] * 1600
        ):
            raise ValueError("A03 decision changed or leaked future movement")


def check_evidence(raw, record):
    m = read(raw / "metrics.json")
    team = "audio/Twin26-Team-20261213/"
    folder = "audio/SenseTwin-Audio-Engine-V2/" + VERSION + "/"
    paths = [
        folder + p
        for p in ("dist/sensetwin-0.1.0-py3-none-any.whl", "cans.py", "closed.py", "motion.py", "sort.py")
    ]
    paths.extend([team + "audio-collection-1216/" + p for p in ("simulate.py", "sources.json")])
    paths.extend(
        [
            team + "baseline/Twin26-20261215-r1/files/tasks/D05/render-task/arm.py",
            "geometry/kit/review3d/D05/rose355/fullarm/A.xml",
        ]
    )
    lock = read(LOCK)
    if (
        record["code"] != "A03"
        or record.get("arm_pilot") != PILOT
        or record["passed"] is not True
        or record["lock_sha256"] != digest(LOCK)
        or record["version"] != VERSION
        or m["case"] != record["case"]
        or m["version"] != VERSION
        or m["arm_pilot"] != PILOT
        or m["worker_sha256"] != digest(WORKER)
        or m["passed"] is not True
        or record["trajectory_sha256"] != digest(raw / "arm.npz")
        or record["metrics_sha256"] != digest(raw / "metrics.json")
        or not record["mic_sha256"] == m["mic_sha256"] == digest(raw / "mic.wav")
        or m["physics"] != dict(mujoco="3.12.0", numpy="1.26.4", sha256={p: lock[p][-1] for p in paths})
        or m["hz"] != RATE
        or m["ticks"] != m["native_score"]["frames"] * SUB
        or m["unintended_contacts"]
        or not m["joint_margin_deg"] > 0
    ):
        raise ValueError("Unverified A03 arm artifacts or physics")
    check_trial(m, record["case"])


def joint8(x):
    return np.c_[x[:, :7], x[:, 7] + x[:, 8]]


def decode(a, tins, meta, T, case):
    check_trial(meta, case)
    r = meta["native_score"]
    count = r["frames"]
    steps = SUB * count
    ticks = a["ticks"]
    if (
        ticks.dtype.kind not in "iu"
        or not np.array_equal(ticks, np.arange(SUB, steps + 1, SUB))
        or a["phase"].shape != (count,)
        or not np.all(a["phase"] != b"")
    ):
        raise ValueError("Broken A03 control clock")
    for key, shape in dict(
        state=(steps, 30),
        velocity=(steps, 27),
        actuation=(steps, 9),
        reference=(steps, 9),
        plan=(steps, 4),
        loads=(steps, 3, 3),
        frame_q=(count, 30),
        commanded_path=(count, 4),
        hand=(count - 1, 3, 4),
    ).items():
        if a[key].shape != shape or not np.isfinite(a[key]).all():
            raise ValueError("Invalid A03 stream " + key)
    q = a["frame_q"]
    idx = ticks[:-1]
    last = ticks - 1
    effort = abs(a["actuation"])
    ref = a["reference"]
    half = a["plan"][:, 3] / 2 - 0.00065 * np.clip((0.059 - a["plan"][:, 3]) / 0.004, 0, 1)
    if (
        np.any(effort > LIMIT)
        or not np.array_equal(effort.max(0), meta["peak_effort"])
        or not np.array_equal(abs(a["velocity"][:, :7]).max(0), meta["peak_velocity"])
        or not np.array_equal(ref[:, 7], half)
        or not np.array_equal(ref[:, 8], half)
        or not np.array_equal(q[:-1], a["state"][idx])
        or not np.array_equal(q[:, 9:].reshape(-1, 3, 7), tins["poses"])
        or not np.array_equal(a["plan"][last], a["commanded_path"])
        or not np.array_equal(tins["path"][:, 3], q[:, 7] + q[:, 8])
    ):
        raise ValueError("A03 effort, grip reference or measured states changed")

    for i, h in enumerate(a["hand"]):
        p, R = h[:, 3], h[:, :3]
        wrist = look_at(p + R @ [0.09, 0, 0.06], p + R @ [0, 0, 0.215], R[:, 0])
        if not np.allclose(T[i], [lab_pose(), wrist], atol=1e-7, rtol=0) or not np.allclose(
            p + R @ [0, (q[i, 8] - q[i, 7]) / 2, 0.173], tins["path"][i, :3], atol=1e-10, rtol=0
        ):
            raise ValueError("A03 wrist detached from the moving grip")

    rows = a["contacts"]
    _, measured, dropped = organize(rows, count - 1, False)
    loads = a["loads"][last]
    flags = tins["contact_flags"]
    surfaces = surface_index(tins["surfaces"], rows)
    if (
        dropped
        or not len(rows)
        or np.any(rows[:, 4] <= 0)
        or flags.shape != loads.shape
        or np.any((loads > 0) & ~flags)
        or np.any(a["loads"] < 0)
        or not np.allclose(measured, loads[:-1].sum(1)[:, [2, 1]], rtol=0, atol=1e-9)
        or any(not loads[i, int(s[2]), 2 - j] > 0 for (i, j), s in surfaces.items())
    ):
        raise ValueError("A03 pad forces disagree with solved contact geometry")
    pcm = tins["pcm"]
    spans = decision_windows("A03", r, pcm, {"trial/raw": tins["raw"], "trial/fed": tins["fed"]})
    if (
        pcm.dtype != np.dtype("<i2")
        or pcm.shape != (1600 * count,)
        or not np.array_equal(spans, tins["listening_samples"])
        or any(
            hashlib.sha256(x.tobytes()).hexdigest() != audit["measured"]["sha256"]
            for x, audit in zip(tins["fed"], meta["audio_audit"])
        )
    ):
        raise ValueError("A03 original microphone samples changed")
    return joint8(q[:-1]), joint8(ref[idx]), surfaces


def intrinsics():
    return np.stack([pinhole(112 / np.tan(np.deg2rad(f) / 2)) for f in [FOV, WRIST_FOV]])


def read_arm(source, images, evidence):
    with np.load(source, allow_pickle=False) as z:
        a = dict(z)
    meta = read(source.with_name("metrics.json"))
    with np.load(images, allow_pickle=False) as z:
        if not np.array_equal(z["ticks"], a["ticks"][:-1]) or not np.array_equal(z["fov"], [FOV, WRIST_FOV]):
            raise ValueError("A03 camera calibration or clock changed")
        rgb, depth, T, a["hand"] = (z[k] for k in ("rgb", "depth_mm", "T", "hand"))
    pcm = pcm16(source.with_name("mic.wav"))
    tins = dict(
        pcm=pcm,
        raw=a.pop("raw"),
        fed=a.pop("fed"),
        path=a.pop("path"),
        poses=a.pop("tins"),
        contact_flags=a.pop("flags"),
        surfaces=a.pop("surfaces"),
    )
    r = meta["native_score"]
    tins["listening_samples"] = decision_windows(
        "A03", r, pcm, {"trial/raw": tins["raw"], "trial/fed": tins["fed"]}
    )
    state, target, surfaces = decode(a, tins, meta, T, meta["case"])
    render = dict(
        backend="mujoco_egl",
        arm_pilot=PILOT,
        native_hz=RATE,
        solver="3.12.0",
        whole_arm=True,
        fidelity="Panda_with_original_A03_jaws_on_two_force_limited_slides",
        virtual_wrist=True,
        wrist_mount="Panda hand camera at [90,0,60] mm looking at [0,0,215] mm, hand X up",
        lab_surface_sha256=FELT_SHA,
        depth_samples=1,
        studio="lab_felt_v5_heightfield",
        lab_from_native=np.eye(4).tolist(),
        max_exposure_age_s=0.0,
        omitted_reset_ticks=SUB,
        unpaired_tail_ticks=0,
        native_command="7 arm targets in rad and preloaded opening in m at next tick, complete references at 1200 Hz",
        audio_driver="A03 native motor from measured grip XYZ, contents from solved tin motion, impacts at setdown",
        timeline="At tick 40k read post-step state, previous solved contact and PCM[:1600k], command index 40k",
        loads="tin 0..2 by desk, negative Y pad, positive Y pad (N)",
        events=[
            dict(step=c["decision"] - 1, slot=c["slot"], reason=c["reason"], dock=c["pred"])
            for c in r["clips"]
        ],
        **{
            key: meta[key]
            for key in (
                "native_score",
                "command_score",
                "controller",
                "audio_audit",
                "replay_max_error",
                "peak_effort",
                "peak_velocity",
                "joint_margin_deg",
                "physics",
            )
        },
    )
    ts = a["ticks"][:-1] / RATE
    timing = np.repeat(np.c_[ts, ts, ts, np.ones(len(ts))][:, None, :], 2, axis=1)
    return dict(
        state=state,
        x=state,
        target=target,
        action=target,
        can=a,
        tins=tins,
        surface_index=surfaces,
        contacts=a["contacts"],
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
    if (
        meta["robot"]["name"] != ASSEMBLY
        or meta["source"]["capture"] != SOURCE
        or meta["space"] != "joint"
        or meta["render"]["arm_pilot"] != PILOT
        or meta["render"]["native_hz"] != RATE
    ):
        raise ValueError("Unexpected A03 embodiment")
    a = {k: v[:] for k, v in ep["native/can"].items()}
    tins = {k: v[:] for k, v in ep["native/tins"].items()}
    s = ep["observation.sensors"]
    mic = s["audio:mic"]
    views = [s["depth:" + cam] for cam in CAMS[0]]
    T = np.stack([v["camera_to_world_m"][:] for v in views], axis=1)
    x, y, _ = decode(a, tins, meta["render"], T, meta["source"]["case"])
    pcm = tins["pcm"].astype("f") / 32768.0
    sec = a["ticks"][:-1] / RATE
    if (
        not np.array_equal(ep["timestamp"][:], sec)
        or any(not np.array_equal(v["timing"][:, :3], np.stack([sec] * 3, axis=1)) for v in views)
        or not np.allclose(np.stack([v["K"][:] for v in views]), intrinsics(), rtol=0, atol=1e-8)
        or not np.array_equal(ep["native/state"][:], x)
        or not np.array_equal(ep["native/command"][:], y)
        or not np.array_equal(ep["observation.state"][:], x.astype("f"))
        or not np.array_equal(ep["action"][:], y.astype("f"))
        or not np.array_equal(ep["native/contact_rows"][:], a["contacts"])
        or mic.attrs["source"] != AUDIO
        or not np.array_equal(mic["waveform"][:], pcm[1600:])
        or not np.allclose(mic["values"][:], pre_action_mel(pcm)[1:], rtol=0, atol=1e-6)
    ):
        raise ValueError("A03 archive lost pre-action timing, contacts, controls or microphone")
