"""Read back the A04 paired press and verify the listener, button and arm clocks."""

import hashlib
from pathlib import Path

import numpy as np
from ..current import LOCK, digest, read
from .arm_pilots import sample_contacts
from .can_data import intrinsics
from .geometry import CAMS
from .kinematic import tuning_mel
from .native_evidence import pcm16
from .rig import FOV, WRIST_FOV, lab_pose, look_at
from .studio import FELT_SHA

PILOT = "panda-press"
SOURCE = "A04_coupled_panda_2f85"
ASSEMBLY = "panda_2f85_downward_xense"
AUDIO = "A04_current_full_PCM16"
RATE = 1200
SUB = 40
VERSION = "A04-Iteration-2"
WORKER = Path(__file__).with_name("press_arm.py")
CAP = np.array([87.0] * 4 + [12.0] * 3 + [2.0] * 6)


def check_evidence(raw, record):
    m = read(raw / "metrics.json")
    team = "audio/Twin26-Team-20261213/"
    base = team + "baseline/Twin26-20261215-r1/files/tasks/"
    pkg = "audio/SenseTwin-Audio-Engine-V2/"
    paths = [
        pkg + VERSION + "/" + p
        for p in ["dist/sensetwin-0.1.0-py3-none-any.whl", "progress.py", "run_mill.py"]
    ]
    # Current listener imports the original mill physics directly.
    paths.extend(pkg + "A04-Iteration-1/" + p for p in ("grind.py", "scenes.py", "control.py"))
    paths.extend(team + "audio-collection-1216/" + p for p in ("simulate.py", "sources.json"))
    paths.extend(
        [
            pkg + "R1-Audio-Check/verify_audio.py",
            base + "D05/render-task/arm.py",
            base + "A04/mill-v2/mill.py",
            "geometry/kit/review3d/D05/rose355/fullarm/A.xml",
        ]
    )
    glb = team + "tasks/A04/mill-v2/models/empty.glb"
    lock = read(LOCK)
    deps = {p: lock[p][-1] for p in paths}
    deps[glb] = read(LOCK.with_name("visuals.lock.json"))[glb][1]
    deps["twin26_audio/grains.py"] = lock["audio/temp/a500-a01/twin26_audio/grains.py"][-1]
    if (
        record["code"] != "A04"
        or record["arm_pilot"] != PILOT
        or record["passed"] is not True
        or record["lock_sha256"] != digest(LOCK)
        or not record["version"] == m["version"] == VERSION
        or not record["case"] == m["case"] == 0
        or m["arm_pilot"] != PILOT
        or m["passed"] is not True
        or m["worker_sha256"] != digest(WORKER)
        or record["trajectory_sha256"] != digest(raw / "arm.npz")
        or record["metrics_sha256"] != digest(raw / "metrics.json")
        or not record["mic_sha256"] == m["mic_sha256"] == digest(raw / "mic.wav")
        or m["physics"] != dict(mujoco="3.12.0", numpy="1.26.4", sha256=deps)
        or m["hz"] != RATE
        or m["ticks"] != (m["native_score"]["current"]["command"] + 96) * SUB
        or m["unintended_contacts"]
    ):
        raise ValueError("Unverified A04 arm artifacts or physics")


def cap_gap(xy, surface):
    """Mill-v2 128-gon cap on the gel patch, avoiding the raised center glyph."""
    xyz, R = surface
    p = 1000 * xyz - [436, 0, 0] + xy @ R[:, [0, 2]].T
    angle = np.arctan2(p[:, 1], p[:, 0])
    half = np.pi / 128
    r = np.linalg.norm(p[:, :2], axis=1) * np.cos(angle % (2 * half) - half) / np.cos(half)
    if (abs(p[:, 1]) <= 7.95).any() or (r >= 29.36).any():
        raise ValueError("A04 patch overlaps the raised symbol or cap edge")
    # The inlay is 40 um high with a 25 um chamfer down to a 15 um lip.
    ramp = np.minimum(r - 27.86, 28.40 - r)
    inlay = np.where(ramp >= 0, 0.015 + np.minimum(0.025, ramp), 0.0)
    gap = p[:, 2] - inlay
    return gap - gap.min()


def verify_press(a, button):
    z, v, active = a["plunger"].T
    s = a["depression"]
    delta = s - z[:, None]
    speed = np.diff(s, axis=0, prepend=s[:1]) * RATE
    loads = np.where(delta > 0, np.maximum(0.0, 4.5 * delta + 0.0055 * (speed - v[:, None])), 0.0)
    v2 = v + (loads.sum(1) - 0.72 * z - 0.007 * v) * 1000 / 0.041 / RATE
    z2 = z + v2 / RATE
    v2 = np.where(z2 <= 0, 0.0, np.where(z2 >= 3.6, np.minimum(v2, 0.0), v2))
    z2 = np.clip(z2, 0, 3.6)
    power = np.where(z2 >= 2.6, 1, np.where(z2 <= 1.8, 0, active))
    ticks = a["ticks"]
    pre = np.vstack((a["plunger"][1:], a["terminal"][-3:]))
    expected = np.c_[s[ticks].mean(1), z[ticks], np.r_[0.0, loads[ticks[1:] - 1].sum(1)], active[ticks]]
    if (
        a["plunger"][0].any()
        or not np.array_equal(s, (0.16435 - a["xyz"][:, :, 2]) * 1000)
        or not np.array_equal(loads, a["loads"])
        or not np.array_equal(pre, np.c_[z2, v2, power])
        or not np.array_equal(expected, button)
        or (a["clearance"] <= 0).any()
        or not np.allclose(a["axes"].swapaxes(-1, -2) @ a["axes"], np.eye(3), atol=1e-10, rtol=0)
        or not np.allclose(a["axes"][:, :, 2, 1], [-1, 1], atol=1e-6, rtol=0)
    ):
        raise ValueError("A04 plunger, load or downward mounting mismatch")
    rows = sample_contacts(a["contacts"], ticks, loads)
    rows[:, 0] -= 1
    k, j = a["contacts"][:, :2].astype(int).T
    local = delta[k, j, None] * a["axes"][k, j, 2][:, [0, 2]]
    if not np.allclose(local, a["contacts"][:, 2:4], rtol=0, atol=1e-9) or not np.array_equal(
        loads[k, j], a["contacts"][:, 4]
    ):
        raise ValueError("A04 reaction moved off its measured pad")
    surfaces = {}
    for idx, side in rows[:, :2].astype(int):
        k = ticks[idx + 1] - 1
        surfaces[idx, side] = a["xyz"][k, side], a["axes"][k, side]
    return rows, surfaces


def verify_mill(mill, meta):
    summary = meta["native_score"]
    cur = summary["current"]
    cmd = cur["command"]
    off = cmd + 8
    n = cmd + 96
    b, pcm, state = mill["button"], mill["pcm"], mill["state"]
    if (
        summary["seed"] != 7200000
        or summary["drift"] != 0
        or summary["acceptable"] != [165, 206]
        or (cur["tick"], cur["off"], cur["reason"], cur["result"], cur["gain"])
        != (cmd - 72, off, None, "ok", 0.0)
        or not 165 <= cmd - 72 <= 206
        or not np.array_equal(mill["release_frame"], [cmd])
        or meta["audio_audit"] != dict(complete=cmd, prior=None, changed_future=cmd, muted=None)
        or b.shape != (n, 4)
        or not np.array_equal(np.flatnonzero(b[:, 3]), np.arange(72, off))
        or (b[72:off, 2] <= 0).any()
        or b[-1, 1] >= 0.001
        or b[cmd + 3, 0] >= b[cmd, 0]
        or pcm.dtype != np.int16
        or pcm.shape != (n * 1600,)
        or mill["fed"].shape != (cmd, 1600)
        or not np.array_equal(mill["fed"].ravel(), pcm[: cmd * 1600])
        or hashlib.sha256(pcm.tobytes()).hexdigest() != meta["pcm_sha256"]
        or state.shape != (4 * (n - 72) + 1, 5)
        or not np.isfinite(state).all()
        or state.min() < 0
        or not np.allclose(state[:, :4].sum(1), 1.0, rtol=0, atol=1e-10)
    ):
        raise ValueError("A04 microphone, drive or power interval mismatch")
    y = state[4 * (off - 72 + 30)]
    if (
        y[0] + y[1] > 0.26
        or y[3] > 0.22
        or y[4] >= 0.003
        or cur["grade"] != dict(coarse=y[0] + y[1], target=y[2], dust=y[3], speed=y[4])
    ):
        raise ValueError("A04 original grade changed")
    return n


def joint8(q):
    a = q[:, 7]
    return np.c_[q[:, :7], 2 * (0.0436434 + 0.038209 * (np.cos(a) - 1) - 0.042505 * np.sin(a))]


def decode(a, mill, meta, T):
    n = verify_mill(mill, meta)
    ticks = a["ticks"]
    steps = n * SUB
    if ticks.dtype.kind not in "iu" or not np.array_equal(ticks, np.arange(n) * SUB):
        raise ValueError("A04 tick mismatch")
    for k, shape in dict(
        state=(steps, 13),
        velocity=(steps, 13),
        actuation=(steps, 13),
        reference=(steps, 13),
        axes=(steps, 2, 3, 3),
        xyz=(steps, 2, 3),
        plunger=(steps, 3),
        loads=(steps, 2),
        depression=(steps, 2),
        center=(steps, 3),
        clearance=(steps, 2),
        terminal=(29,),
        hand=(n - 2, 3, 4),
    ).items():
        if a[k].shape != shape or not np.isfinite(a[k]).all():
            raise ValueError("A04 invalid " + k)
    if (
        meta["replay_max_error"] != [0.0] * 6
        or meta["joint_margin_deg"] <= 0
        or meta["controller"]
        != dict(rate=[310.0] * 7 + [180.0] * 6, limits=CAP.tolist(), linkage_gap=0.017, pad_offset=0.01674)
        or np.any(abs(a["actuation"]) >= CAP)
        or not np.array_equal(abs(a["actuation"]).max(0), meta["peak_effort"])
        or not np.array_equal(abs(a["velocity"][:, :7]).max(0), meta["peak_velocity"])
        or not np.array_equal(a["loads"].max(0), meta["peak_force"])
        or not np.array_equal(a["clearance"].min(0), meta["min_clearance_mm"])
        or not np.allclose(joint8(a["reference"])[:, 7], 0.017, rtol=0, atol=1e-9)
    ):
        raise ValueError("A04 actuation or replay mismatch")
    for i, h in enumerate(a["hand"]):
        p, R = h[:, 3], h[:, :3]
        wrist = look_at(p + R @ [0.09, 0, 0.06], p + R @ [0, 0, 0.215], R[:, 0])
        if not np.allclose(T[i], [lab_pose(), wrist], atol=1e-7, rtol=0):
            raise ValueError("Detached A04 cameras")
    rows, surfaces = verify_press(a, mill["button"])
    idx = ticks[1:-1]
    return joint8(a["state"][idx]), joint8(a["reference"][idx]), rows, surfaces


def read_arm(source, images, evidence):
    with np.load(source, allow_pickle=False) as z:
        a = dict(z)
    meta = read(source.with_name("metrics.json"))
    with np.load(images, allow_pickle=False) as z:
        if not np.array_equal(z["ticks"], a["ticks"][1:-1]) or not np.array_equal(z["fov"], [FOV, WRIST_FOV]):
            raise ValueError("A04 camera clock or calibration changed")
        rgb, depth, T, a["hand"] = (z[k] for k in ("rgb", "depth_mm", "T", "hand"))
    pcm = pcm16(source.with_name("mic.wav"))
    cmd = meta["native_score"]["current"]["command"]
    mill = dict(
        pcm=pcm, state=a.pop("drive"), button=a.pop("button"), fed=a.pop("fed"), release_frame=np.array([cmd])
    )
    meta["pcm_sha256"] = hashlib.sha256(pcm.tobytes()).hexdigest()
    state, target, rows, surfaces = decode(a, mill, meta, T)
    render = dict(
        backend="mujoco_egl",
        arm_pilot=PILOT,
        native_hz=RATE,
        drive_hz=120,
        solver="3.12.0",
        whole_arm=True,
        fidelity="Panda 2F85 with two downward Xense mounts and native mill-v2 plunger, no display beans",
        virtual_wrist=True,
        wrist_mount="Panda hand camera at [90,0,60] mm looking at [0,0,215] mm, hand X up",
        lab_surface_sha256=FELT_SHA,
        depth_samples=1,
        studio="lab_felt_v5_heightfield",
        lab_from_native=np.eye(4).tolist(),
        max_exposure_age_s=0.0,
        omitted_reset_ticks=SUB,
        unpaired_tail_ticks=SUB,
        native_command="7 arm targets (rad) and linkage equivalent opening (m), not pad spacing. Full torque and reference at 1200 Hz",
        audio_driver="Native sustained mill until measured power loss, verified against switched PCM before release",
        timeline="Frame i=1..end-2 at tick 40i, contact from tick 40i-1, PCM[:1600i], control at tick 40i",
        clearance="Non-pad to highest moving cap point and pad to fixed lid, mm",
        mechanics="Two parallel half-stiffness normal contacts. No friction, mill body fixed, shell clearance monitored.",
        release_frame=cmd,
        **{
            k: meta[k]
            for k in (
                "native_score",
                "audio_audit",
                "replay_max_error",
                "controller",
                "peak_effort",
                "peak_velocity",
                "joint_margin_deg",
                "physics",
                "pcm_sha256",
                "peak_force",
                "min_clearance_mm",
            )
        },
    )
    ts = a["ticks"][1:-1] / RATE
    timing = np.repeat(np.c_[ts, ts, ts, np.ones(len(ts))][:, None, :], 2, axis=1)
    return dict(
        state=state,
        x=state,
        target=target,
        action=target,
        press=a,
        mill=mill,
        surface_index=surfaces,
        gap_model=cap_gap,
        contacts=rows,
        rgb=rgb,
        depth_mm=depth,
        T=T,
        index=np.arange(len(ts)),
        timing=timing,
        source=SOURCE,
        hashes=evidence,
        cameras=CAMS[0],
        K=intrinsics(),
        pcm=pcm[1600:-1600].astype("f") / 32768,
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
    ):
        raise ValueError("Unexpected A04 embodiment")
    a = {k: v[:] for k, v in ep["native/press"].items()}
    mill = {k: v[:] for k, v in ep["native/mill"].items()}
    s = ep["observation.sensors"]
    mic = s["audio:mic"]
    views = [s["depth:" + cam] for cam in CAMS[0]]
    T = np.stack([v["camera_to_world_m"][:] for v in views], axis=1)
    x, y, rows, _ = decode(a, mill, r, T)
    sec = a["ticks"][1:-1] / RATE
    if (
        not np.array_equal(ep["timestamp"][:], sec)
        or any(not np.array_equal(v["timing"][:, :3], np.stack([sec] * 3, axis=1)) for v in views)
        or not np.allclose(np.stack([v["K"][:] for v in views]), intrinsics(), rtol=0, atol=1e-8)
        or not np.array_equal(ep["native/state"][:], x)
        or not np.array_equal(ep["native/command"][:], y)
        or not np.array_equal(ep["observation.state"][:], x.astype("f"))
        or not np.array_equal(ep["action"][:], y.astype("f"))
        or not np.array_equal(ep["native/contact_rows"][:], rows)
        or not np.array_equal(ep["native/normal_load_N"][:], a["loads"][a["ticks"][1:-1] - 1])
        or mic.attrs["source"] != AUDIO
        or not np.array_equal(mic["waveform"][:], mill["pcm"][1600:-1600].astype("f") / 32768.0)
        or not np.allclose(mic["values"][:], tuning_mel(mill["pcm"]), rtol=0, atol=1e-6)
    ):
        raise ValueError("A04 archive lost pre-action timing, contacts, controls or microphone")
