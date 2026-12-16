"""Read back the O05 dual PiPER trial without importing MuJoCo or its task bundle."""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from ..current import LOCK, digest, read
from .geometry import CAMS, pinhole
from .rig import FOV, WRIST_FOV, lab_pose, look_at
from .studio import FELT_SHA
from .signals import pre_action_mel

RATE = 4000
N = 24642
SPLIT = 13041
PILOT = "piper-cell"
ASSEMBLY = "piper_neote"
SOURCE = "O05_coupled_piper_cell"
AUDIO = "O05_dual_piper_contact_modal_4kHz"
WORKER = Path(__file__).with_name("cell_arm.py")
FRAME = np.arange(N * 30 // RATE)
TICKS = FRAME * RATE // 30
AFTER = (FRAME * RATE + 29) // 30
CALIBRATION = [FOV, WRIST_FOV, WRIST_FOV]
K = np.stack([pinhole(112 / np.tan(np.deg2rad(f) / 2)) for f in CALIBRATION])
LAB = np.eye(4)
LAB[:3, 3] = [0.4, 0.0, 0.02855]
CAP = np.tile([30.0, 30.0, 22.0, 8.0, 8.0, 8.0, 10.0, 10.0], 2)
PAD_COLUMNS = [3, 4, 2, 1]


def check_evidence(raw, record):
    r = read(raw / "metrics.json")
    deps = {
        k: v[-1]
        for k, v in read(LOCK).items()
        if k.startswith(("team/tasks/O05/", "team/tasks/D06/"))
        or k in ("team/piper/inverse.py", "team/piper/T08/scene.xml")
    }
    if (
        record["code"] != "O05"
        or record["passed"] is not True
        or record["lock_sha256"] != digest(LOCK)
        or not record["version"] == r["version"] == "retry-v1"
        or not record["arm_pilot"] == r["arm_pilot"] == PILOT
        or not record["case"] == r["case"] == 0
        or r["worker_sha256"] != digest(WORKER)
        or r["passed"] is not True
        or record["trajectory_sha256"] != digest(raw / "arm.npz")
        or record["metrics_sha256"] != digest(raw / "metrics.json")
        or r["physics"] != dict(mujoco="3.12.0", numpy="1.26.4", sha256=deps)
    ):
        raise ValueError("Unverified O05 worker, case, trajectory or physics")


def audio(f):
    # Same nominal response as the fixture. Each solved force first becomes
    # available after its tick. No gate noise, gain fitting or success labels.
    y = np.zeros(len(f))
    t = np.arange(240) / RATE
    for a, b, hz, gain in [(1, 5, 485, 0.06), (5, 7, 1440, 0.18), (7, 10, 960, 0.1)]:
        load = f[:, a:b].sum(1)
        ir = np.exp(-t / 0.013) * np.sin(2 * np.pi * hz * t)
        y += gain * np.convolve(np.diff(load, prepend=load[0]), ir)[: len(f)]
    return np.repeat(np.r_[0.0, np.tanh(y)], 12)[: len(TICKS) * 1600].astype("f")


def verdict(f, track):
    # Independent implementation of physics.summary on post-step object poses.
    v = track[::20][-200:]
    inv = Rotation.from_quat(v[:, [18, 19, 20, 17]]).inv()
    pos = inv.apply((v[:, 7:10] - v[:, 14:17]) * 1000)
    axis = (inv * Rotation.from_quat(v[:, [11, 12, 13, 10]])).as_matrix()[:, 0]
    angle = np.rad2deg(np.arccos(np.clip(axis[:, 0], -1, 1))).max()
    err = abs(pos).max()
    slip = np.ptp(pos, axis=0).max()
    terminals = f[-4000:, 5:7].reshape(10, 400, 2).mean(1).min(0)
    release = f[-4000:, [1, 2, 8]].max()
    support = f[1:, 3:5].reshape(-1, 20, 2).mean(1).min()
    peak = f[:, 1:3].max()
    depth = f[:, 11].max()
    seat = angle < 2 and err < 0.6 and slip < 0.10 and min(terminals) > 0.05 and release < 0.01
    passed = (
        seat
        and support > 0.01
        and depth < 1.1
        and f[:, 1:7].max() < 70
        and f[:, 10].max() < 0.001
        and f[:, 8].max() < 70
    )
    return np.r_[
        int(passed),
        int(seat),
        angle,
        err,
        slip,
        terminals,
        release,
        support,
        peak,
        depth,
        f[:, 1:3].sum() / RATE,
    ]


def verify_retry(f, u):
    # Reconstruct the controller from only earlier solved forces.
    cmd = u[SPLIT:]
    if np.ptp(u[:, 14:], axis=0).any() or not np.array_equal(u[SPLIT - 1], cmd[0]):
        raise ValueError("O05 changed its support or restarted between attempts")
    start = cmd[2480, 2]
    z = start
    filtered = rate = 0.0
    path = []
    for i in range(2480, 5680):
        h = min(1.0, (i - 2480) / 40)
        z = max(start - 0.00515 * h * h * (3 - 2 * h), z + rate / RATE)
        path.append(z)
        row = f[SPLIT + i]
        filtered = 0.88 * filtered + 0.12 * (row[1] + row[2] + row[8])
        rate = np.clip((filtered - 2.7) * 0.005, -0.007, 0.018)
    h = np.minimum(1.0, np.arange(len(cmd) - 5680) / 1520)
    height = np.r_[path, z + (cmd[0, 2] - z) * h * h * (3 - 2 * h)]
    if not np.allclose(height, cmd[2480:, 2], rtol=0, atol=1e-12) or np.ptp(cmd[:, 9] - cmd[:, 2]) > 1e-12:
        raise ValueError("O05 force feedback, finger spacing or withdrawal changed")


def verify_cameras(hand, T):
    if T.shape != (len(TICKS), 3, 4, 4) or not np.allclose(T[:, 0], lab_pose(), rtol=0, atol=1e-8):
        raise ValueError("O05 off-lab scene")
    for j in (0, 1):
        expected = []
        for h in hand[:, j]:
            p, r = h[:, 3], h[:, :3]
            expected.append(LAB @ look_at(p + r @ [0.049, 0, 0.059], p + r @ [0.153, 0.0, 0.0], r[:, 2]))
        if not np.allclose(T[:, 1 + j], expected, rtol=0, atol=1e-9):
            raise ValueError("O05 detached wrist")


def contacts(rows, f):
    if (
        rows.ndim != 2
        or rows.shape[1] != 5
        or not len(rows)
        or not np.isfinite(rows).all()
        or (rows[:, :2] % 1).any()
        or not np.isin(rows[:, 1], np.arange(4)).all()
        or rows[0, 0] < 0
        or rows[-1, 0] >= N
        or (np.diff(rows[:, 0]) < 0).any()
        or (rows[:, 4] <= 0).any()
        or np.any(abs(rows[:, 2:4]) > [12.55, 8.05])
    ):
        raise ValueError("O05 invalid contact manifold")
    loads = np.zeros((N, 4))
    np.add.at(loads, tuple(rows[:, :2].astype(int).T), rows[:, 4])
    if not np.allclose(loads, f[:, PAD_COLUMNS], atol=1e-10, rtol=0):
        raise ValueError("O05 pad force mismatch")
    selected = rows[np.isin(rows[:, 0], TICKS[1:] - 1)].copy()
    selected[:, 0] = np.searchsorted(TICKS, selected[:, 0] + 1)
    return selected


def decode(a, r, T):
    for name, shape in dict(
        state=(N, 38),
        velocity=(N, 35),
        actuation=(N, 16),
        reference=(N, 16),
        force=(N, 12),
        terminal=(73,),
        commands=(N, 28),
        hand=(len(TICKS), 2, 3, 4),
        parameters=(6,),
        gate_rgb=(72, 96, 3),
        gate_depth=(72, 96),
        gate_touch=(88, 4),
        gate_command=(88, 12),
        gate_audio=(1760,),
    ).items():
        if a[name].shape != shape or not np.isfinite(a[name]).all():
            raise ValueError("Invalid O05 " + name)
    if not np.array_equal(a["ticks"], TICKS) or not np.array_equal(a["action_ticks"], AFTER):
        raise ValueError("O05 clock changed")
    fields = (
        "state",
        "velocity",
        "actuation",
        "force",
        "contacts",
        "terminal",
        "gate_rgb",
        "gate_depth",
        "gate_touch",
        "gate_command",
        "gate_audio",
    )
    f = a["force"]
    u = a["commands"]
    q = a["state"][:, 22:]
    ref = a["reference"]
    params = np.random.default_rng(12000 + 861607).uniform(
        [-1.55, -0.70, -0.40, 250.0, 0.6, 0.88], [1.55, 0.70, 0.40, 470.0, 1.16, 1.44]
    )
    bounds = np.tile(
        [
            [-2.618, 2.618],
            [0, 3.14],
            [-2.967, 0],
            [-1.745, 1.745],
            [-1.22, 1.22],
            [-1.745329252, 1.745329252],
            [0, 0.035],
            [0, 0.035],
        ],
        (2, 1),
    )
    if (
        (r["scene"], r["act"], r["id"], r["hz"], r["ticks"], r["split"]) != (12000, 2, 20000, RATE, N, SPLIT)
        or not np.array_equal(a["parameters"], params)
        or r["replay_max_error"] != {k: 0.0 for k in fields}
        or r["controller"]
        != dict(
            limits=CAP.tolist(),
            frequency=np.tile([1000.0] * 6 + [1600.0] * 2, 2).tolist(),
            retry=[14.0, 0.0, 14.95, 2.7],
        )
        or np.any(abs(a["actuation"]) >= CAP)
        or not np.array_equal(r["peak_effort"], abs(a["actuation"]).max(0))
        or not np.array_equal(r["peak_velocity"], abs(a["velocity"][:, 19:]).max(0))
        or not np.array_equal(r["peak_force"], f.max(0))
        or np.any(f < 0)
        or not np.array_equal(q[0], ref[0])
        or np.ptp(ref[:, :8], axis=0).any()
        or any((j < bounds[:, 0]).any() or (j > bounds[:, 1]).any() for j in [q, ref])
        or np.any(abs(q - ref) > np.tile([0.001] * 6 + [0.0001] * 2, 2))
    ):
        raise ValueError("O05 invalid dynamics, case, range or replay")
    verify_retry(f, u)
    verify_cameras(a["hand"], T)
    track = np.vstack([a["state"][1:, :22], a["terminal"][:22]])
    before = verdict(f[:SPLIT], track[:SPLIT])
    after = verdict(f[SPLIT:], track[SPLIT:])
    retry = np.r_[after, f[SPLIT:, 8].max(), u[SPLIT:, 2].min() * 1000, f[SPLIT:, 8].sum() / RATE]
    if (
        not retry[0]
        or not np.allclose(r["first"], before, rtol=0, atol=1e-9)
        or not np.allclose(r["retry"], retry, rtol=0, atol=1e-9)
    ):
        raise ValueError("O05 native verdict changed")
    return q[TICKS], ref[AFTER], contacts(a["contacts"], f)


def joint14(x):
    # Same PiPER convention as T06-T08, retain both sliders in native streams.
    return x.reshape(len(x), 2, 8)[:, :, :7].reshape(len(x), 14)


def timing():
    t = TICKS / RATE
    return np.repeat(np.c_[t, t, FRAME / 30, np.ones(len(FRAME))][:, None, :], 3, axis=1)


def read_arm(source, images, evidence):
    with np.load(source, allow_pickle=False) as z:
        a = dict(z)
    r = read(source.with_name("metrics.json"))
    with np.load(images, allow_pickle=False) as z:
        if not np.array_equal(z["ticks"], TICKS) or not np.array_equal(z["fov"], CALIBRATION):
            raise ValueError("O05 camera time or FOV changed")
        rgb, depth, T, a["hand"] = (z[k] for k in ("rgb", "depth_mm", "T", "hand"))
    a["action_ticks"] = AFTER
    x, y, rows = decode(a, r, T)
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
        lab_from_native=LAB.tolist(),
        fidelity="PiPER pair starts supporting mouse and approaching cell. No battery pickup. Native pad and housing contact masks.",
        wrist_mount="PiPER +49,0,59 mm to +153,0,0 mm. Hand Z up.",
        native_command="Per arm six radians and two slides (m). Policy uses the first slide per arm.",
        timeline="State at floor tick, prior solved contact, action at ceil tick. Gate sensor history through tick 6041 is auxiliary only.",
        audio_driver="Normal forces of pads, terminals and housing interactions. Nominal modal response held at 4 kHz.",
        pad_order=["Lf0", "Lf1", "f1", "f0"],
    )
    return dict(
        state=joint14(x),
        target=joint14(y),
        x=x,
        action=y,
        cell=a,
        contacts=rows,
        rgb=rgb,
        depth_mm=depth,
        T=T,
        index=FRAME,
        timing=timing(),
        source=SOURCE,
        hashes=evidence,
        cameras=CAMS[1],
        K=K,
        pcm=audio(a["force"]),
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
        or r["pad_order"] != ["Lf0", "Lf1", "f1", "f0"]
        or r["passed"] is not True
    ):
        raise ValueError("Unexpected O05 embodiment")
    a = {k: v[:] for k, v in ep["native/cell"].items()}
    s = ep["observation.sensors"]
    mic = s["audio:mic"]
    views = [s["depth:" + cam] for cam in CAMS[1]]
    x, y, rows = decode(a, r, np.stack([v["camera_to_world_m"][:] for v in views], axis=1))
    wave = audio(a["force"])
    if (
        not np.array_equal(ep["timestamp"][:], FRAME / 30)
        or any(not np.array_equal(v["timing"][:], timing()[:, i]) for i, v in enumerate(views))
        or not np.allclose(np.stack([v["K"][:] for v in views]), K, atol=1e-8, rtol=0)
        or not np.array_equal(ep["native/state"][:], x)
        or not np.array_equal(ep["native/command"][:], y)
        or not np.array_equal(ep["observation.state"][:], joint14(x).astype("f"))
        or not np.array_equal(ep["action"][:], joint14(y).astype("f"))
        or not np.array_equal(ep["native/contact_rows"][:], rows)
        or not np.allclose(
            ep["native/normal_load_N"][:],
            np.vstack([np.zeros(4), a["force"][TICKS[1:] - 1][:, PAD_COLUMNS]]),
            atol=1e-10,
            rtol=0,
        )
        or mic.attrs["source"] != AUDIO
        or mic.attrs["driver_delay_samples"] != 12
        or mic.attrs["driver_hz"] != RATE
        or not np.array_equal(mic["waveform"][:], wave)
        or not np.allclose(mic["values"][:], pre_action_mel(wave), rtol=0, atol=1e-6)
    ):
        raise ValueError("O05 archive changed clock, controls, contacts or microphone")
