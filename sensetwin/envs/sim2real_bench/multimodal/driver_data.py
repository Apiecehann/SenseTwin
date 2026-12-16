"""O01 coupled grip with 2 kHz contact, 100 Hz teacher and 30 Hz observations."""

import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull

from ..current import LOCK, digest, read
from .arm_pilots import sample_contacts
from .can_data import intrinsics
from .geometry import CAMS
from .native_evidence import pcm16
from .press_data import CAP, joint8
from .rig import FOV, WRIST_FOV, lab_pose, look_at
from .tool_data import tool_wave
from .studio import FELT_SHA

PILOT = "panda-driver"
SOURCE = "O01_coupled_panda_driver"
ASSEMBLY = "panda_2f85_go2_vertical"
AUDIO = "O01_native_continuous_PCM16"
RATE = 2000
VERSION = "approach-v2"
WORKER = Path(__file__).with_name("driver_arm.py")
ROT = np.array([[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])


def check_evidence(raw, record):
    m = read(raw / "metrics.json")
    lock = read(LOCK)
    deps = {
        k: v[-1]
        for k, v in lock.items()
        if k.startswith("team/tasks/O01/")
        or k in ("team/tasks/D05/render-task/arm.py", "geometry/kit/review3d/D05/rose355/fullarm/A.xml")
    }
    glb = "team/tasks/O01/driver-v1/GO2.glb"
    deps[glb] = read(LOCK.with_name("visuals.lock.json"))[glb][1]
    deps["twin26_audio/tasks.py"] = lock["audio/temp/a500-a01/twin26_audio/tasks.py"][-1]
    if (
        record["code"] != "O01"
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
        or m["ticks"] != m["native_score"]["steps"] * 20
        or m["unintended_contacts"]
    ):
        raise ValueError("Unverified O01 arm artifacts or physics")


def clock(n):
    i = np.arange(1, n * 30 // 100, dtype=np.int64)
    # At 40 ms all 4 initial blocks are available, including sample 1599.
    # This phase is the minimum fixed shift that works at every 30 Hz step.
    phase = 5 * i + 1
    samples = i * 1600
    available = (samples + 479) // 480
    if np.any(available * 3 > phase * 2) or np.any(available > n):
        raise ValueError("O01 microphone packet is still open")
    return phase / 150, phase * RATE // 150, (phase * RATE + 149) // 150, samples, available


def handle_gap(xy, surface):
    eq, pos, R, side = surface
    normals = eq[:, :3]
    points = pos + xy @ R[:, [0, 2]].T
    slope = normals @ (R[:, 1] * (1 - 2 * side))
    face = slope < -1e-9
    bound = -(normals @ points.T + eq[:, 3, None])
    gap = (bound[face] / slope[face, None]).max(0)
    top = slope > 1e-9
    if np.any(bound[abs(slope) <= 1e-9] < -1e-9) or (gap > (bound[top] / slope[top, None]).min(0)).any():
        raise ValueError("O01 gel outside grip patch")
    return gap - gap.min()


def check_tool(a, tool, r):
    s = r["native_score"]
    audit = r["audio_audit"]
    n = s["steps"]
    k = audit["heard_block"]
    pcm = tool["pcm"]
    if (
        (s["i"], s["seed"], s["group"], s["condition"]) != (0, 412000, 412000, "random")
        or not all(
            s[name] is True
            for name in ("initial_miss", "corrected", "plant_ok", "passed", "drive", "seated", "withdrawn")
        )
        or s["timeout"]
        or s["guard"] is not None
        or s["stop"] != "clutch_train"
        or not 0 < s["retry_tick"] < k < n
        or not 0 <= s["delay"] <= 1.5
        or not 0 < s["peak"] <= 20
        or audit["matched_blocks"] != n
        or audit["future"] != k
        or audit["muted"] is not None
        or audit["heard_samples"] != k * 480
        or pcm.dtype != np.int16
        or pcm.shape != (n * 480,)
        or hashlib.sha256(pcm.tobytes()).hexdigest() != audit["pcm_sha256"]
    ):
        raise ValueError("O01 altered microphone, retry or verdict")
    tr = tool["solver"]
    for name, shape in dict(solver=(20 * n, 11), controls=(n, 5), observed=(n, 3), offset=(20 * n,)).items():
        if tool[name].shape != shape or not np.isfinite(tool[name]).all():
            raise ValueError("Invalid O01 " + name)
    xyz = np.vstack((a["state"][1:, 13:16], a["terminal"][13:16]))
    vz = np.r_[a["velocity"][1:, 15], a["terminal"][16 + 15]]
    rng = np.random.default_rng(s["group"])
    noise = rng.normal(0.0, 0.08, n)
    history = np.c_[tr[19::20, 0], tr[19::20, 10], np.maximum(0.0, tr[19::20, 4] + noise)]
    t = np.flatnonzero((tr[:, 6] >= 0.265) & (tr[:, 4] > 2))
    loads = np.flatnonzero(tr[:, 4] > 2)
    endpoints = tr[19::20, 0]
    travel = np.maximum.accumulate(endpoints) - endpoints
    xy = a["plan"][19::20, :2] * 1000 - s["work"][:2]
    if (
        not np.array_equal(history.astype("f"), tool["observed"])
        or not np.array_equal(a["reaction"], np.r_[0.0, tr[:-1, 4]])
        or not np.allclose(tr[:, 0], 53.6 - xyz[:, 2] * 1000, atol=1e-10, rtol=0)
        or not np.allclose(tr[:, 10], -vz * 1000, atol=1e-10, rtol=0)
        or not np.allclose(
            tool["offset"], np.linalg.norm(xyz[:, :2] * 1000 - s["work"][:2], axis=1), rtol=0, atol=1e-10
        )
        or not np.allclose(xy, tool["controls"][:, 3:], atol=1e-6, rtol=0)
        or not len(t)
        or not len(loads)
        or round((1 + int(loads[-1]) - int(t[0])) / RATE, 5) != s["delay"]
        or not np.array_equal(np.flatnonzero(travel >= 7.5), [n - 1])
        or tr[-200:, 4].max() >= 0.1
        or tr[-200:, [5, 9]].any()
        or round(float(tr[:, 4].max()), 3) != s["peak"]
        or not -0.2 <= tr[-1, 2] <= 1.5
        or not np.allclose(tr[:, 2], s["gap"] - 0.8 * tr[:, 1], atol=1e-11, rtol=0)
        or tr[20 * s["retry_tick"] : 20 * (s["retry_tick"] + 30), 4].any()
    ):
        raise ValueError("O01 measured spindle or release mismatch")


def decode(a, tool, r, T):
    n = r["native_score"]["steps"]
    sec, ticks, after, samples, available = clock(n)
    count = len(ticks)
    if (
        not np.array_equal(a["ticks"], ticks)
        or not np.array_equal(a["action_ticks"], after)
        or not np.array_equal(tool["pcm_cutoff"], samples)
        or not np.array_equal(tool["blocks_needed"], available)
    ):
        raise ValueError("O01 incomplete pre-action packet or shifted exposure")
    for k, shape in dict(
        state=(20 * n, 16),
        velocity=(20 * n, 16),
        actuation=(20 * n, 13),
        reference=(20 * n, 13),
        plan=(20 * n, 3),
        loads=(20 * n, 2),
        reaction=(20 * n,),
        hull=(240, 3),
        surfaces=(count, 2, 12),
        hand=(count, 3, 4),
        terminal=(32,),
    ).items():
        if a[k].shape != shape or not np.isfinite(a[k]).all():
            raise ValueError("O01 invalid " + k)
    check_tool(a, tool, r)
    if (
        r["replay_max_error"] != [0.0] * 5
        or r["joint_margin_deg"] <= 0
        or np.any(abs(a["actuation"]) >= CAP)
        or r["controller"]
        != dict(rate=[310.0] * 7 + [165.0] * 6, limits=CAP.tolist(), preload_m=0.0008, body_kg=0.28)
        or not np.array_equal(abs(a["actuation"]).max(0), r["peak_effort"])
        or not np.array_equal(abs(a["velocity"][:, :7]).max(0), r["peak_velocity"])
        or not np.array_equal(a["loads"].max(0), r["peak_force"])
        or np.any(a["loads"] <= 0)
        or not np.array_equal(a["loads"][ticks - 1].max(0), r["sampled_force_peak"])
        or not np.allclose(joint8(a["reference"])[:, 7], 0.0374, rtol=0, atol=1e-9)
    ):
        raise ValueError("O01 arm or grip changed")
    for i, h in enumerate(a["hand"]):
        p, R = h[:, 3], h[:, :3]
        wrist = look_at(p + R @ [0.145, 0, 0.13], p + R @ [0, 0, 0.30], R[:, 0])
        if not np.allclose(T[i], [lab_pose(), wrist], atol=1e-7, rtol=0):
            raise ValueError("Detached O01 cameras")
    last = ticks - 1
    rows = sample_contacts(a["contacts"], np.r_[0, ticks, n * 20], a["loads"])
    rows[:, 0] -= 1
    poses = a["surfaces"]
    center = (poses[:, :, :3] - a["state"][last, None, 13:]) * 1000
    axes = poses[:, :, 3:].reshape(count, 2, 3, 3)
    if (
        not np.allclose(axes.swapaxes(-1, -2) @ axes, np.eye(3), rtol=0, atol=1e-10)
        or np.max(abs(center - [[0.0, 20.25, 167.15], [0.0, -20.25, 167.15]])) > 0.5
        or np.any(abs(rows[:, 2:4]) > [8.74, 14.69])
    ):
        raise ValueError("O01 grip left the real pad footprint")
    eq = ConvexHull(a["hull"]).equations
    surfaces = {(i, j): (eq, center[i, j], axes[i, j], j) for i in range(count) for j in range(2)}
    return joint8(a["state"][ticks]), joint8(a["reference"][after]), rows, surfaces


def read_arm(source, images, evidence):
    with np.load(source, allow_pickle=False) as z:
        a = dict(z)
    meta = read(source.with_name("metrics.json"))
    with np.load(images, allow_pickle=False) as z:
        if not np.array_equal(z["ticks"], a["ticks"]) or not np.array_equal(z["fov"], [FOV, WRIST_FOV]):
            raise ValueError("O01 camera clock or calibration changed")
        rgb, depth, T, a["hand"] = (z[k] for k in ("rgb", "depth_mm", "T", "hand"))
    pcm = pcm16(source.with_name("mic.wav"))
    sec, ticks, after, samples, available = clock(len(a["controls"]))
    a["action_ticks"] = after
    tool = {k: a.pop(k) for k in ("controls", "solver", "observed", "offset")}
    tool.update(pcm=pcm, pcm_cutoff=samples, blocks_needed=available)
    state, target, rows, surfaces = decode(a, tool, meta, T)
    exposure = ticks / RATE
    render = dict(
        backend="mujoco_egl",
        arm_pilot=PILOT,
        native_hz=RATE,
        control_hz_native=100,
        solver="3.12.0",
        whole_arm=True,
        fidelity="Panda and 2F85 hold GO2 at start of approach-v2. No pickup or return to dock.",
        virtual_wrist=True,
        wrist_mount="Panda hand [145,0,130] mm to [0,0,300] mm, hand X up",
        lab_surface_sha256=FELT_SHA,
        depth_samples=1,
        studio="lab_felt_v5_heightfield",
        lab_from_native=np.block([[ROT, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]).tolist(),
        max_exposure_age_s=float(np.max(sec - exposure)),
        max_command_wait_s=float(np.max(after / RATE - sec)),
        native_command="7 arm references in rad and linkage opening in m at first tick on or after boundary. Teacher at 100 Hz.",
        audio_driver="Original O01 motor, clutch and tip from measured tool, 10 ms packets. Delivery latency 320 samples.",
        timeline="Decision (5i+1)/150 s, exposure floor tick, audio through sample 1600i-1, action at ceil tick",
        mechanics="Vertical orientation constrained. XYZ motion from contact. Previous 2 kHz axial reaction on shell. Guide carries reaction torque.",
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
                "peak_force",
                "sampled_force_peak",
            )
        },
    )
    timing = np.repeat(np.c_[exposure, exposure, sec, np.ones(len(sec))][:, None, :], 2, axis=1)
    wave, mel = tool_wave(pcm)
    return dict(
        state=state,
        x=state,
        target=target,
        action=target,
        driver=a,
        tool=tool,
        surface_index=surfaces,
        gap_model=handle_gap,
        contacts=rows,
        rgb=rgb,
        depth_mm=depth,
        T=T,
        index=np.arange(len(sec)),
        timing=timing,
        source=SOURCE,
        hashes=evidence,
        cameras=CAMS[0],
        K=intrinsics(),
        pcm=wave,
        mel=mel,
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
        raise ValueError("Unexpected O01 embodiment")
    a = {k: v[:] for k, v in ep["native/driver"].items()}
    tool = {k: v[:] for k, v in ep["native/tool"].items()}
    s = ep["observation.sensors"]
    mic = s["audio:mic"]
    views = [s["depth:" + cam] for cam in CAMS[0]]
    T = np.stack([v["camera_to_world_m"][:] for v in views], axis=1)
    x, y, rows, _ = decode(a, tool, r, T)
    sec, ticks, _, samples, blocks = clock(len(tool["controls"]))
    exposure = ticks / RATE
    wave, mel = tool_wave(tool["pcm"])
    if (
        not np.array_equal(ep["timestamp"][:], sec)
        or np.any(blocks / 100 > sec + 1e-12)
        or not np.allclose(sec * 48000 - samples, 320.0, atol=1e-8, rtol=0)
        or any(not np.array_equal(v["timing"][:, :3], np.c_[exposure, exposure, sec]) for v in views)
        or not np.allclose(np.stack([v["K"][:] for v in views]), intrinsics(), rtol=0, atol=1e-8)
        or not np.array_equal(ep["native/state"][:], x)
        or not np.array_equal(ep["native/command"][:], y)
        or not np.array_equal(ep["observation.state"][:], x.astype("f"))
        or not np.array_equal(ep["action"][:], y.astype("f"))
        or not np.array_equal(ep["native/contact_rows"][:], rows)
        or not np.allclose(ep["native/normal_load_N"][:], a["loads"][ticks - 1], atol=1e-10, rtol=0)
        or mic.attrs["source"] != AUDIO
        or mic.attrs["latency_samples"] != 320
        or not np.array_equal(mic["waveform"][:], wave)
        or not np.allclose(mic["values"][:], mel, rtol=0, atol=1e-6)
    ):
        raise ValueError("O01 archive lost pre-action timing, contacts, controls or microphone")
