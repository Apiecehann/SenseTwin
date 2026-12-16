"""Read back A01 with measured pitch, original listener packets and full torque evidence."""

import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from ..current import LOCK, digest, read
from .arm_pilots import sample_contacts
from .can_data import intrinsics
from .geometry import CAMS
from .jet_data import flow_observations
from .native_evidence import pcm16
from .press_data import joint8, CAP
from .rig import FOV, WRIST_FOV, lab_pose, look_at
from .signals import pre_action_mel
from .studio import FELT_SHA

PILOT = "panda-pour"
SOURCE = "A01_coupled_panda_pour"
ASSEMBLY = "panda_2f85_xense"
AUDIO = "A01_native_continuous_PCM16"
RATE = 2400
WARM = 320
SUB = 80
WORKER = Path(__file__).with_name("pour_arm.py")
JET_KEYS = (
    "packets",
    "decisions",
    "parcels",
    "levels",
    "sent_ml",
    "received_ml",
    "outlet_ml_s",
    "arrival_ml_s",
    "impact_m_s",
)


def check_evidence(raw, record):
    meta = read(raw / "metrics.json")
    lock = read(LOCK)
    paths = [
        "geometry/kit/review3d/D05/rose355/fullarm/A.xml",
        "native/d02_review/pitcher/d02_mug.usdc",
        "audio/Twin26-Team-20261213/baseline/Twin26-20261215-r1/files/tasks/D05/render-task/arm.py",
        "audio/temp/a500-a01/scripts/audio_v2_continuous.py",
        "audio/temp/a500-a01/sensetwin/sensors/audio/v2/continuous.py",
        "audio/temp/a500-a01/sensetwin/sensors/audio/v2/shallow.py",
    ]
    if (
        record["code"] != "A01"
        or not record["arm_pilot"] == meta["arm_pilot"] == PILOT
        or record["passed"] is not True
        or meta["passed"] is not True
        or record["lock_sha256"] != digest(LOCK)
        or not record["version"] == meta["version"] == "A01-Continuous"
        or not record["case"] == meta["case"] == 0
        or meta["worker_sha256"] != digest(WORKER)
        or meta["jet_sha256"] != digest(WORKER.with_name("jet.py"))
        or record["trajectory_sha256"] != digest(raw / "arm.npz")
        or record["metrics_sha256"] != digest(raw / "metrics.json")
        or not record["mic_sha256"] == meta["mic_sha256"] == digest(raw / "mic.wav")
        or meta["physics"] != dict(mujoco="3.12.0", numpy="1.26.4", sha256={p: lock[p][-1] for p in paths})
        or meta["native_score"] != read(raw / "trial.json")
        or meta["trial_sha256"] != digest(raw / "trial.json")
        or meta["trace_sha256"] != digest(raw / "trace.npz")
        or meta["hz"] != RATE
    ):
        raise ValueError("Unverified A01 arm pilot artifacts")
    with (
        np.load(raw / "arm.npz", allow_pickle=False) as a,
        np.load(raw / "trace.npz", allow_pickle=False) as z,
    ):
        if (
            set(z.files) != set(JET_KEYS[4:])
            or any(not np.array_equal(a[k], z[k]) for k in z.files)
            or meta["ticks"] != len(a["state"])
        ):
            raise ValueError("A01 lost original flow trace")


def ear_gap(xy, surface):
    """Intersect inward gel rays with the union of the two loaded USD handle hulls."""
    hulls, center, axes, side = surface
    points = center + xy @ axes[:, [0, 2]].T
    near = np.full(len(xy), np.inf)
    for eq in hulls:
        slope = eq[:, :3] @ (axes[:, 1] * (1 - 2 * side))
        lower, upper = slope < -1e-9, slope > 1e-9
        b = -(eq[:, :3] @ points.T + eq[:, 3, None])
        enter = (b[lower] / slope[lower, None]).max(0)
        leave = (b[upper] / slope[upper, None]).min(0)
        hit = (enter <= leave) & (b[~(lower | upper)] >= -1e-9).all(0)
        near[hit] = np.minimum(near[hit], enter[hit])
    if not np.isfinite(near).any():
        raise ValueError("A01 gel misses handle")
    # The solid solver takes a finite gap in mm. Exclude rays outside the handle.
    return np.where(np.isfinite(near), near - near.min(), 100.0)


def verify_jet(a, jet, meta):
    ts, levels, flags, flow = flow_observations(jet)
    score = meta["native_score"]
    total = len(jet["levels"])
    n = len(ts)
    slow = np.flatnonzero(flags[:, 0]) + 1
    rng = np.random.default_rng([7170000, 114])
    initial, target, rate = [rng.uniform(x, y) for x, y in ((0, 8.64), (17.28, 25.92), (10, 22))]
    final = initial + jet["received_ml"][-1]
    if (
        not len(slow)
        or score["seed"] != 7170000
        or [initial, target, rate] != [score[k] for k in ("initial_ml", "target_ml", "rate_ml_s")]
        or not np.allclose(jet["levels"][:, 2], initial + jet["received_ml"], rtol=0, atol=1e-10)
        or score["invalid"]
        or score["timed_out"]
        or score["gain_db"] != 0
        or not score["calibrated"]
        or score["noise_dbfs"] is not None
        or not score["active_stop"]
        or not score["passed"]
        or score["final_ml"] != final
        or score["error_ml"] != final - target
        or abs(final - target) > 2.88
        or score["added_ml"] != jet["received_ml"][-1]
        or score["added_ml"] < 4.32
        or score["slow_frame"] != slow[0]
        or score["cut_frame"] != n
        or total < n + 3
        or score["in_flight_ml"] != levels[-1, 0] - levels[-1, 1]
        or score["braking_ml"] != jet["sent_ml"][-1] - levels[-1, 0]
        or abs(jet["sent_ml"][-1] - jet["received_ml"][-1]) > 1.0e-8
        or jet["outlet_ml_s"][n + 3 :].any()
        or meta["audio_audit"]
        != dict(complete=[slow[0], n], prior=[slow[0], None], muted=[None, None], changed_future=[slow[0], n])
        or hashlib.sha256(jet["pcm"].tobytes()).hexdigest() != meta["pcm_sha256"]
    ):
        raise ValueError("A01 native score or listener drift")
    # Independently integrate the original pressure decay and ripple. Every
    # substep samples the achieved pitch five servo ticks after its start.
    rnd = np.random.default_rng([7170000, 937])
    phi, psi, _ = rnd.uniform(0, 2 * np.pi, 3)
    sag = rnd.uniform(0.008, 0.025)
    t = (np.arange(total * 8) + 0.5) / 240
    opened = np.clip((a["pitch"][WARM + 4 :: 10] - 83.2) / 2.25, 0, 1)
    dm = (
        rate * opened * (1 - sag * t) * (1 + 0.028 * np.sin(7 * t + phi) + 0.016 * np.sin(14 * t + psi)) / 240
    )
    sent = np.cumsum(dm)
    gravity = 0.00981 * (32 - np.r_[np.zeros(WARM), np.repeat(np.r_[0, sent[:-1]], 10)])
    if not np.allclose(sent[7::8], jet["sent_ml"], rtol=0, atol=1e-10) or not np.allclose(
        gravity, a["weight"], rtol=0, atol=1e-12
    ):
        raise ValueError("A01 outlet or water load detached from pitcher")
    return ts, flow


def signature(*groups):
    h = hashlib.sha256()
    for group in groups:
        for k, v in sorted(group.items()):
            h.update(str((k, v.shape, v.dtype.str)).encode())
            h.update(v.tobytes())
    return h.hexdigest()


def decode(a, jet, meta, T):
    n = len(jet["decisions"])
    count = WARM + len(jet["levels"]) * SUB
    ticks = a["ticks"]
    if ticks.dtype.kind not in "iu" or not np.array_equal(ticks, WARM + SUB * np.arange(1, n + 1)):
        raise ValueError("A01 invalid clock")
    for k, shape in dict(
        state=(count, 20),
        velocity=(count, 19),
        reference=(count, 13),
        actuation=(count, 13),
        pitch=(count,),
        offset=(count, 3),
        weight=(count,),
        loads=(count, 2),
        xyz=(count, 2, 3),
        axes=(count, 2, 3, 3),
        piece=(len(a["contacts"]),),
        terminal=(39,),
        hand=(n, 3, 4),
        ear0=(40, 3),
        ear1=(80, 3),
    ).items():
        if a[k].shape != shape or not np.isfinite(a[k]).all():
            raise ValueError("A01 invalid " + k)
    ts, flow = verify_jet(a, jet, meta)
    # State is pre-step and pitch/offset are post-step, including terminal.
    state = np.vstack([a["state"], a["terminal"][:20]])
    rot = Rotation.from_quat(state[:, [17, 18, 19, 16]]).as_matrix()
    aligned = rot[1:] @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    lip = state[1:, 13:16] + aligned @ [0, 0.042353, 0.088856] - [0.48, 0.088, 0.166]
    pitch = np.rad2deg(np.arctan2(aligned[:, 1, 2], aligned[:, 2, 2]))
    if (
        not np.allclose(pitch, a["pitch"], rtol=0, atol=1e-10)
        or not np.allclose(lip, a["offset"], rtol=0, atol=1e-12)
        or np.linalg.norm(lip, axis=1).max() > 0.0001
        or not np.isclose(
            1000 * np.linalg.norm(lip, axis=1).max(), meta["max_lip_error_mm"], rtol=0, atol=1e-9
        )
        or not np.allclose(joint8(a["reference"])[:, 7], 0.01175, rtol=0, atol=1e-9)
        or not np.array_equal(abs(a["actuation"]).max(0), meta["peak_effort"])
        or np.any(abs(a["actuation"]) >= CAP)
        or meta["joint_margin_deg"] <= 0
        or not meta["replay_exact"]
        or not np.array_equal(a["loads"].max(0), meta["peak_force"])
        or (a["loads"][WARM:] <= 0).any()
        or not np.isin(a["piece"], [0, 1]).all()
        or (abs(a["contacts"][:, 2:4]) > [8.739, 14.684]).any()
        or not np.allclose(a["axes"].swapaxes(-1, -2) @ a["axes"], np.eye(3), rtol=0, atol=1e-10)
    ):
        raise ValueError("A01 actuator, free pitcher or contact drift")
    rows = sample_contacts(a["contacts"], np.r_[WARM, ticks, count], a["loads"])
    rows[:, 0] -= 1
    hulls = [ConvexHull(a["ear" + str(i)]).equations for i in range(2)]
    surfaces = {}
    for i, k in enumerate(ticks - 1):
        for side in (0, 1):
            center = rot[k].T @ (a["xyz"][k, side] - state[k, 13:16]) * 1000
            surfaces[i, side] = hulls, center, rot[k].T @ a["axes"][k, side], side
        h = a["hand"][i]
        p, r = h[:, 3], h[:, :3]
        wrist = look_at(p + r @ [0.035, 0.16, 0.075], p + r @ [0.115, 0, 0.15], -r[:, 0])
        if not np.allclose(T[i], [lab_pose(), wrist], atol=1e-7, rtol=0):
            raise ValueError("A01 detached wrist")
    if signature(a, jet) != meta["streams_sha256"]:
        raise ValueError("A01 changed native streams")
    return ts, flow, joint8(state[ticks]), joint8(a["reference"][ticks + SUB - 1]), rows, surfaces


def read_arm(source, images, evidence):
    with np.load(source, allow_pickle=False) as z:
        a = dict(z)
    with np.load(images, allow_pickle=False) as z:
        if not np.array_equal(z["ticks"], a["ticks"]) or not np.array_equal(z["fov"], [FOV, WRIST_FOV]):
            raise ValueError("A01 mismatched camera records")
        rgb, depth, T, a["hand"] = (z[k] for k in ("rgb", "depth_mm", "T", "hand"))
    jet = {k: a.pop(k) for k in JET_KEYS}
    jet["pcm"] = pcm16(source.with_name("mic.wav"))
    wave = jet["pcm"].astype("f") / 32768
    meta = read(source.with_name("metrics.json"))
    meta["streams_sha256"] = signature(a, jet)
    meta["pcm_sha256"] = hashlib.sha256(jet["pcm"].tobytes()).hexdigest()
    ts, flow, state, target, rows, surfaces = decode(a, jet, meta, T)
    n = len(ts)
    render = dict(
        backend="mujoco_egl",
        native_hz=RATE,
        drive_hz=240,
        whole_arm=True,
        robot=True,
        virtual_wrist=True,
        fidelity="Free USD pitcher and tapered receiving cup. Original reduced jet driven by measured angle, with reservoir gravity at pitcher COM. No slosh or changing inertia.",
        wrist_mount="Panda hand [35,160,75] mm looking at [115,0,150] mm, negative hand X up",
        lab_surface_sha256=FELT_SHA,
        depth_samples=1,
        studio="lab_felt_v5_heightfield",
        lab_from_native=np.eye(4).tolist(),
        max_exposure_age_s=0.0,
        native_command="Panda 7 joint targets in rad plus equivalent linkage opening in m at end of upcoming 30 Hz interval. All 13 servo targets and torques archived at 2400 Hz.",
        timeline="Starts grasped. 320 preload ticks before sound. Decision i=1..cut sees state at 320+80i, preceding pad reaction, jet frame i-1 and PCM[:1600i]. Keep braking and tail in native records.",
        mechanics="83.2 to 85.45 deg linear angular aperture around calibrated lip at (480,88,166) mm. Opaque liquid segments start 9 mm below lip. Substep weight held for ten ticks.",
        **meta,
    )
    return dict(
        state=state,
        x=state,
        target=target,
        action=target,
        pour=a,
        jet=jet,
        flow=flow,
        surface_index=surfaces,
        gap_model=ear_gap,
        contacts=rows,
        rgb=rgb,
        depth_mm=depth,
        T=T,
        index=np.arange(n),
        timing=np.repeat(np.c_[ts, ts, ts, np.ones(n)][:, None, :], 2, axis=1),
        source=SOURCE,
        hashes=evidence,
        cameras=CAMS[0],
        K=intrinsics(),
        pcm=wave[1600 : (n + 1) * 1600],
        mel=pre_action_mel(wave)[1 : n + 1],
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
        raise ValueError("Unexpected A01 embodiment")
    a = {k: v[:] for k, v in ep["native/pour"].items()}
    jet = {k: v[:] for k, v in ep["native/jet"].items()}
    s = ep["observation.sensors"]
    mic = s["audio:mic"]
    views = [s["depth:" + cam] for cam in CAMS[0]]
    T = np.stack([v["camera_to_world_m"][:] for v in views], axis=1)
    ts, flow, x, y, rows, _ = decode(a, jet, r, T)
    wave = jet["pcm"].astype("f") / 32768
    if (
        not np.array_equal(ep["timestamp"][:], ts)
        or any(not np.array_equal(v["timing"][:, :3], np.stack([ts] * 3, axis=1)) for v in views)
        or not np.allclose(np.stack([v["K"][:] for v in views]), intrinsics(), rtol=0, atol=1.0e-8)
        or not np.array_equal(ep["native/state"][:], x)
        or not np.array_equal(ep["native/command"][:], y)
        or not np.array_equal(ep["observation.state"][:], x.astype("f"))
        or not np.array_equal(ep["action"][:], y.astype("f"))
        or not np.array_equal(ep["native/contact_rows"][:], rows)
        or not np.array_equal(ep["native/normal_load_N"][:], a["loads"][a["ticks"] - 1])
        or not np.array_equal(s["flow:jet/values"][:], flow)
        or mic.attrs["source"] != AUDIO
        or not np.array_equal(mic["waveform"][:], wave[1600 : (len(ts) + 1) * 1600])
        or not np.allclose(mic["values"][:], pre_action_mel(wave)[1 : len(ts) + 1], rtol=0, atol=1e-6)
    ):
        raise ValueError("A01 archive lost pre-action timing, contacts, flow, controls or microphone")
