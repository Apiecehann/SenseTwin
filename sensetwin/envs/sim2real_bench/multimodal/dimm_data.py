"""Inspection and provenance for the separate O02 FR3 + native parallel-pad pilot."""

from pathlib import Path
import sys
import os
import numpy as np
from ..current import LOCK, digest, read
from .arm_pilots import verified_worker
from .fr3_camera import MOUNT, wrist as wrist_pose, check_depth
from .geometry import CAMS, pinhole
from .studio import FELT_SHA
from .signals import MATERIALS

PILOT = "fr3-dimm"
SOURCE = "O02_coupled_fr3_parallel"
RATE = 4000
TICKS = 27200
STEPS = 204
ASSEMBLY = "fr3_o02_parallel_slide"
CRITERIA = frozenset(
    "interlock bank_compression lift ordered_both bilateral_seat release_after_seat withdraw keyed both_supported held no_rebound no_overlap_spike".split()
)
AUDIO = "worldsonus_4kHz_dimm_contact_energy"
WORKER = Path(__file__).with_name("dimm_arm.py")


def check_evidence(raw, record):
    m = read(raw / "metrics.json")
    score = m["native_score"]
    arm = read(LOCK)["team/tasks/arm-t01-t05/fr3.xml"][-1]
    if (
        record["code"] != "O02"
        or record["version"] != "depth-v4-1"
        or record.get("arm_pilot") != PILOT
        or m["case"] != record["case"]
        or m["scene"]["i"] != m["case"]
        or m["scene"]["split"] != "train"
        or m["version"] != record["version"]
        or m["arm_pilot"] != PILOT
        or m["solver"] != "3.3.7"
        or m["arm_model_sha256"] != arm
        or not verified_worker(record, m["worker_sha256"], digest(WORKER))
        or digest(raw / "arm.npz") != record["trajectory_sha256"]
        or digest(raw / "metrics.json") != record["metrics_sha256"]
        or m["ticks"] != TICKS
        or m["hz"] != RATE
        or len(m["scoring_columns"]) != 39
    ):
        raise ValueError("Unverified O02 arm source")
    errors = np.array(m["reference_max_error_by_column"])
    replay = np.array(m["replay_max_error"])
    if (
        errors.shape != (39,)
        or replay.shape != (2,)
        or not np.all((0 <= errors) & (errors <= 1e-8))
        or not np.all((0 <= replay) & (replay <= 1e-9))
        or m["unintended_contacts"]
        or m["passed"] is not True
        or record["passed"] is not True
        or score["passed"] is not True
        or score["released_tail"] is not True
        or set(score["criteria"]) != CRITERIA
        or not all(v is True for v in score["criteria"].values())
    ):
        raise ValueError("Failed O02 score, native parity or torque replay")
    return m


def index_contacts(rows, ticks, trace):
    """Use only a completed solve. The state at tick 0 precedes all contacts."""
    if (
        rows.ndim != 2
        or rows.shape[1] != 5
        or not len(rows)
        or not np.isfinite(rows).all()
        or (rows[:, :2] % 1).any()
        or not np.isin(rows[:, 1], [0, 1]).all()
        or np.any(rows[:, 4] <= 0)
        or rows[0, 0] < 0
        or rows[-1, 0] >= len(trace)
        or (np.diff(rows[:, 0]) < 0).any()
    ):
        raise ValueError("Invalid DIMM pad contacts")
    forces = np.zeros((len(trace), 2))
    np.add.at(forces, tuple(rows[:, :2].astype(int).T), rows[:, 4])
    if not np.allclose(forces, trace[:, 15:17], rtol=0.0, atol=1e-9):
        raise ValueError("DIMM load differs from scorer")
    selected = rows[np.isin(rows[:, 0], ticks[1:-1] - 1)].copy()
    selected[:, 0] = np.searchsorted(ticks, selected[:, 0] + 1)
    return selected


def decode(data):
    ticks = data["ticks"]
    if ticks.dtype.kind not in "iu" or not np.array_equal(ticks, np.arange(STEPS + 1) * RATE // 30):
        raise ValueError("Inconsistent DIMM decision clock")
    shapes = {
        "trace": 39,
        "teacher_trace": 39,
        "teacher_cmd": 4,
        "state": 26,
        "velocity": 25,
        "reference": 9,
        "reference_vel": 9,
        "reference_acc": 9,
        "actuation": 9,
    }
    for key, size in shapes.items():
        if data[key].shape != (TICKS, size) or not np.isfinite(data[key]).all():
            raise ValueError(f"Bad DIMM {key}")
    raw, trace, ref = data["state"], data["trace"], data["reference"]
    if (
        not np.array_equal(trace[:, 0], np.arange(TICKS) / RATE)
        or not np.array_equal(raw[:, :3], trace[:, 4:7])
        # mj_kinematics normalizes the free-joint quaternion when forming xquat.
        or not np.allclose(raw[:, 3:7], trace[:, 7:11], atol=2e-15, rtol=0)
        or not np.allclose(raw[:, 9:17] * 1000, trace[:, 27:35], atol=1e-10, rtol=0)
        or not np.allclose(np.rad2deg(raw[:, 7:9]), trace[:, 11:13], rtol=0, atol=1e-10)
        or not np.allclose((raw[:, 24:26].sum(1) - 0.002) * 1000, trace[:, 3], rtol=0, atol=1e-10)
        or not np.allclose(ref[:, 7:], (data["teacher_cmd"][:, 3:] * 0.0005 + 0.001), rtol=0, atol=1e-12)
        or not np.allclose(data["teacher_cmd"], data["teacher_trace"][:, [1, 38, 2, 3]], atol=1e-9, rtol=0)
        or np.any(np.abs(data["actuation"]) > np.array([87] * 4 + [12] * 3 + [40] * 2))
    ):
        raise ValueError("Inconsistent FR3 servo or measured task state")
    idx = ticks[:-1]
    x = np.c_[raw[idx, 17:24], raw[idx, 24:26].sum(1) - 0.002]
    y = np.c_[ref[idx, :7], ref[idx, 7:9].sum(1) - 0.002]
    return x, y, index_contacts(data["contacts"], ticks, trace)


def energy_samples(trace):
    """Causal energy increments from both fingers, socket supports, rails, latch teeth and contact bank."""
    loads = trace[:, [15, 16, 17, 18, 19, 20, 21, 22, 35]]
    if np.any(loads < 0) or not np.isfinite(loads).all():
        raise ValueError("Invalid O02 contact source")
    energy = np.square(loads) / (2 * 25000.0)
    return np.maximum(np.diff(energy, axis=0, prepend=energy[:1]), 0.0).sum(axis=1)


def acoustic_driver(energy):
    # A solve completed at (k+1)/4000 becomes available at sample 12*(k+1).
    pulse = np.zeros(len(energy) * 12)
    pulse[12::12] = energy[:-1]
    return pulse


def synthesize(energy):
    return synthesize_packets(acoustic_driver(energy), MATERIALS["O02"])


def synthesize_packets(pulses, material):
    root = Path(os.environ["WORLDSONUS_ROOT"]).resolve(strict=True)
    sys.path.insert(0, str(root))
    try:
        from worldsonus.physical_synthesis import PhysicalSynthesizer, SynthesisConfig, SR
    finally:
        sys.path.pop(0)
    if SR != 48000:
        raise ValueError("Expected a 48 kHz WorldSonus build")
    machine = PhysicalSynthesizer(
        Path(os.environ["PHYSICAL_MAPPER_ROOT"]),
        SynthesisConfig(material=material, mechanism="impact"),
    )
    try:
        packets = pulses.reshape(-1, 1600)
        return np.concatenate([machine.push(x, np.zeros((1600, 4))) for x in packets]).astype("f")
    finally:
        machine.close()


def check_rig(hand, fixed, T):
    from .rig import lab_pose

    if hand.shape != (STEPS, 3, 4) or not np.allclose(
        fixed, [[0, -1, 0, 0.4], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    ):
        raise ValueError("Unverified O02 rig transform")
    for i, H in enumerate(hand):
        p, R = H[:, 3], H[:, :3]
        wrist = wrist_pose(p, R)
        if not np.allclose(T[i], [lab_pose(), fixed @ wrist], atol=1e-8, rtol=0):
            raise ValueError("O02 wrist is detached from the simulated FR3")


def read_arm(source, images, evidence):
    with np.load(source, allow_pickle=False) as z:
        native = dict(z)
    state, target, contacts = decode(native)
    with np.load(images, allow_pickle=False) as z:
        if not np.array_equal(z["ticks"], native["ticks"][:-1]):
            raise ValueError("O02 RGB-D decision clock changed")
        rgb, depth, T, fov, fixed, hand = (
            z[k] for k in ("rgb", "depth_mm", "T", "fov", "lab_from_native", "hand")
        )
    check_depth(depth[:, 1])
    native["hand"] = hand
    check_rig(hand, fixed, T)
    sec = np.arange(STEPS) / 30
    snapped = native["ticks"][:-1] / RATE
    timing = np.repeat(np.c_[snapped, snapped, sec, np.ones(STEPS)][:, None, :], 2, axis=1)
    energy = energy_samples(native["trace"])
    meta = read(source.with_name("metrics.json"))
    return dict(
        state=state,
        x=state,
        target=target,
        action=target,
        dimm=native,
        contacts=contacts,
        rgb=rgb,
        depth_mm=depth,
        T=T,
        index=np.arange(STEPS),
        timing=timing,
        source=SOURCE,
        hashes=evidence,
        cameras=CAMS[0],
        K=np.stack([pinhole(112 / np.tan(np.deg2rad(f) / 2)) for f in fov]),
        pcm=synthesize(energy),
        audio_source=AUDIO,
        energy=energy,
        render=dict(
            backend="mujoco_egl",
            arm_pilot=PILOT,
            native_hz=RATE,
            solver="3.3.7",
            whole_arm=True,
            fidelity="FR3_with_original_O02_parallel_pads_and_lumped_slide_inertia",
            virtual_wrist=True,
            wrist_mount=MOUNT,
            lab_surface_sha256=FELT_SHA,
            depth_samples=1,
            studio="lab_felt_v5_heightfield",
            lab_from_native=fixed.tolist(),
            max_exposure_age_s=float(max(sec - snapped)),
            native_score=meta["native_score"],
            effort_peak=meta["peak_effort"],
            replay_max_error=meta["replay_max_error"],
            native_command="7 arm targets in rad and total opening in m, full reference and motor effort at 4 kHz",
        ),
    )


def verify_archive(ep, meta):
    if meta["render"].get("wrist_mount") != MOUNT:
        raise ValueError("Missing FR3 wrist mount provenance")
    check_depth(ep["observation.sensors/depth:wrist/values"][:])
    if meta["robot"]["name"] != ASSEMBLY or meta["source"]["capture"] != SOURCE or meta["space"] != "joint":
        raise ValueError("Unexpected O02 embodiment")
    data = {k: v[:] for k, v in ep["native/dimm"].items()}
    x, y, rows = decode(data)
    T = np.stack(
        [ep["observation.sensors/depth:" + cam + "/camera_to_world_m"][:] for cam in CAMS[0]], axis=1
    )
    check_rig(data["hand"], np.asarray(meta["render"]["lab_from_native"]), T)
    mic = ep["observation.sensors/audio:mic"]
    if (
        ep["timestamp"].shape != (STEPS,)
        or not np.array_equal(x, ep["native/state"][:])
        or not np.array_equal(y, ep["native/command"][:])
        or not np.array_equal(x.astype("f"), ep["observation.state"][:])
        or not np.array_equal(y.astype("f"), ep["action"][:])
        or not np.array_equal(rows, ep["native/contact_rows"][:])
        or mic.attrs["source"] != AUDIO
        or mic.attrs["driver_hz"] != RATE
        or not np.array_equal(energy_samples(data["trace"]), mic["energy_J"][:])
    ):
        raise ValueError("O02 archive lost servo, tactile or audio alignment")
