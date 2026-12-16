"""T02 development case 0. Audit the current v14 controller, contact stream, scene and wrist cameras and audio clock."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from ..current import LOCK, digest, read
from .geometry import CAMS, pinhole
from .studio import FELT_SHA
from .signals import MATERIALS
from .dimm_data import synthesize_packets

PILOT = "fr3-pdu"
SOURCE = "T02_coupled_fr3_parallel"
ASSEMBLY = "fr3_t02_compliant_slide"
AUDIO = "worldsonus_2kHz_pdu_contact_energy"
WORKER = Path(__file__).with_name("pdu_arm.py")
RATE = 2000
SUB = 20
INPUTS = frozenset(
    """contact-v14/bench14.py contact-v14/control14.py contact-v14/batch14.py
contact-v13/wrist.py contact-v13/control13.py contact-v13/twist13.py
contact-v12/scenarios.py contact-v12/policy.py contact-v12/settings.json
contact-v11/fixture.py contact-v11/insert.py contact-v11/collision.npz""".split()
)


def check_evidence(raw, record):
    m = read(raw / "metrics.json")
    score = m["native_score"]
    files = read(LOCK)
    deps = m["physics"]["sha256"]
    if (
        record["code"] != "T02"
        or record["version"] != "contact-v14"
        or record.get("arm_pilot") != PILOT
        or record["case"] != 0
        or m["case"] != 0
        or score["key"] != "easy-s1207-p1-00"
        or score["split"] != "development"
        or m["version"] != record["version"]
        or m["arm_pilot"] != PILOT
        or m["physics"]["mujoco"] != "3.12.0"
        or set(deps) != INPUTS
        or m["physics"]["numpy"] != "1.26.4"
        or any(files.get("team/tasks/T02/" + k, [None])[-1] != v for k, v in deps.items())
        or m["arm_model_sha256"] != files["team/tasks/arm-t01-t05/fr3.xml"][-1]
        or m["worker_sha256"] != digest(WORKER)
        or digest(raw / "arm.npz") != record["trajectory_sha256"]
        or digest(raw / "metrics.json") != record["metrics_sha256"]
        or m["hz"] != RATE
        or m["ticks"] != round(score["seconds"] * RATE)
    ):
        raise ValueError("Unverified T02 arm source")
    replay = np.asarray(m["replay_max_error"])
    if (
        replay.shape != (3,)
        or not np.all((replay >= 0) & (replay <= 1e-10))
        or m["unintended_contacts"]
        or m["passed"] is not True
        or record["passed"] is not True
        or score["passed"] is not True
        or score["v11_pass"] is not True
        or score["mode"] != "normal"
        or score["reason"] != "seated"
        or not score["released"]
        or score["stable_frames"] != 170
        or score["pre_depth"] < 15
        or score["blade_margin"] < 0
    ):
        raise ValueError("Failed T02 score, stability or torque replay")
    return m


def sample_contacts(rows, ticks, loads):
    if (
        rows.ndim != 2
        or rows.shape[1] != 5
        or not len(rows)
        or not np.isfinite(rows).all()
        or (rows[:, :2] % 1).any()
        or not np.isin(rows[:, 1], [0, 1]).all()
        or np.any(rows[:, 4] <= 0)
        or rows[0, 0] < 0
        or rows[-1, 0] >= len(loads)
        or (np.diff(rows[:, 0]) < 0).any()
    ):
        raise ValueError("Invalid PDU pad contacts")
    force = np.zeros((len(loads), 2))
    np.add.at(force, tuple(rows[:, :2].astype(int).T), rows[:, 4])
    if not np.allclose(force, loads[:, :2], rtol=0, atol=1e-9):
        raise ValueError("PDU pad loads differ from scored contacts")
    selected = rows[np.isin(rows[:, 0], ticks[1:-1] - 1)].copy()
    selected[:, 0] = np.searchsorted(ticks, selected[:, 0] + 1)
    return selected


def decode(a, score):
    ticks = a["ticks"]
    count = len(a["state"])
    m = count // SUB
    if (
        count != round(score["seconds"] * RATE)
        or count % SUB
        or m <= 170
        or ticks.dtype.kind not in "iu"
        or not np.array_equal(ticks, np.arange(count * 30 // RATE + 1) * RATE // 30)
    ):
        raise ValueError("PDU clock changed")
    for k, w in dict(state=20, velocity=19, reference=9, actuation=9, loads=6).items():
        if a[k].shape != (count, w) or not np.isfinite(a[k]).all():
            raise ValueError(f"Invalid PDU {k}")
    if not 0 < score["released"] < m - 170 or any(
        not np.isfinite(value).all() for value in a.values() if value.dtype.kind == "f"
    ):
        raise ValueError("Invalid PDU release time or non-finite measurements")
    loads = a["loads"]
    peak = np.c_[loads[:, :2], loads[:, 2:].sum(1)].reshape(m, SUB, 3).max(1)
    if (
        np.any(loads < 0)
        or not np.allclose(peak, a["peak"], rtol=0, atol=1e-9)
        or not np.allclose(loads[:, 2:].reshape(m, SUB, 4).mean(1), a["contact"], rtol=0, atol=1e-9)
        or abs(peak[:, 2].max() - score["peak_N"]) > 5.01e-6
        or not np.array_equal(a["read"], np.maximum(0, np.arange(m) - round(score["delay_ms"] / 10)))
        or not np.array_equal(a["obs"], a["raw"][a["read"]])
        or not np.all(a["phase"][-170:] == b"stable")
        or not np.all(a["geom"][-170:, -1] == 1)
        or not np.all(a["margin"][-170:] >= 0)
        or not (peak[-170:, :2] < 0.001).all()
        or a["phase"][score["released"]] != b"release"
        or not np.allclose(
            a["geom"][[score["released"] - 1, -1], 2],
            [score["pre_depth"], score["depth"]],
            atol=5.01e-6,
            rtol=0,
        )
    ):
        raise ValueError("PDU release, contact or sensor stream differs from score")
    raw, ref = a["state"], a["reference"]
    if (
        np.any(abs(a["actuation"]) > np.array([87] * 4 + [12] * 3 + [40] * 2))
        or not np.allclose(ref[SUB - 1 :: SUB, 7:], a["half"][:, None] * 0.001, rtol=0, atol=1e-12)
        or np.any(abs(raw[:, [15, 16, 18, 19]]) > 0.003)
    ):
        raise ValueError("Invalid PDU actuation or pad travel")
    idx = ticks[:-1]
    state = np.c_[raw[idx, 7:14], raw[idx, 14] + raw[idx, 17] - 0.008]
    command = np.c_[ref[idx, :7], ref[idx, 7:].sum(1) - 0.008]
    return state, command, sample_contacts(a["contacts"], ticks, loads)


def energy_samples(loads):
    if loads.ndim != 2 or loads.shape[1] != 6 or not np.isfinite(loads).all() or np.any(loads < 0):
        raise ValueError("Invalid T02 contact loads")
    energy = loads**2 / (2 * 25000.0)
    return np.maximum(np.diff(energy, axis=0, prepend=energy[:1]), 0).sum(1)


def acoustic_driver(energy):
    # One window has 66 or 67 solves. The last, incomplete window stays in native/pdu.
    n = len(energy) * 30 // RATE
    pulses = np.zeros(n * 1600)
    slots = pulses[24::24]
    slots[:] = energy[: len(slots)]
    return pulses


def synthesize(loads):
    return synthesize_packets(acoustic_driver(energy_samples(loads)), MATERIALS["T02"])


def check_rig(hand, fixed, T, score, steps):
    from .rig import lab_pose, look_at

    expected = np.eye(4)
    G = Rotation.from_euler("xy", [score["roll"], score["pitch"]], degrees=True).as_matrix()
    expected[:3, :3] = G
    expected[:3, 3] = [0.4, 0, 0.044] - G @ [0, 0, 0.044]
    if hand.shape != (steps, 3, 4) or not np.allclose(fixed, expected, atol=1e-10, rtol=0):
        raise ValueError("Unverified T02 laboratory transform")
    for i, H in enumerate(hand):
        p, R = H[:, 3], H[:, :3]
        wrist = look_at(p + R @ [0.09, 0, 0.06], p + R @ [0, 0, 0.215], R[:, 0])
        if not np.allclose(T[i], [lab_pose(), fixed @ wrist], rtol=0, atol=1e-6):
            raise ValueError("T02 camera is detached from the FR3")


def read_arm(source, images, evidence):
    with np.load(source, allow_pickle=False) as z:
        native = dict(z)
    meta = read(source.with_name("metrics.json"))
    score = meta["native_score"]
    state, target, contacts = decode(native, score)
    n = len(state)
    with np.load(images, allow_pickle=False) as z:
        if not np.array_equal(z["ticks"], native["ticks"][:-1]):
            raise ValueError("T02 RGB-D clock changed")
        rgb, depth, T, fov, fixed, hand = (
            z[k] for k in ("rgb", "depth_mm", "T", "fov", "lab_from_native", "hand")
        )
    native["hand"] = hand
    check_rig(hand, fixed, T, score, n)
    sec = np.arange(n) / 30
    snapped = native["ticks"][:-1] / RATE
    timing = np.repeat(np.c_[snapped, snapped, sec, np.ones(n)][:, None, :], 2, axis=1)
    return dict(
        state=state,
        x=state,
        target=target,
        action=target,
        pdu=native,
        contacts=contacts,
        rgb=rgb,
        depth_mm=depth,
        T=T,
        index=np.arange(n),
        timing=timing,
        source=SOURCE,
        hashes=evidence,
        cameras=CAMS[0],
        K=np.stack([pinhole(112 / np.tan(np.deg2rad(f) / 2)) for f in fov]),
        pcm=synthesize(native["loads"]),
        audio_source=AUDIO,
        energy=energy_samples(native["loads"]),
        render=dict(
            backend="mujoco_egl",
            arm_pilot=PILOT,
            native_hz=RATE,
            solver="3.12.0",
            whole_arm=True,
            fidelity="FR3_with_original_T02_pads_and_passive_xz_compliance",
            virtual_wrist=True,
            lab_surface_sha256=FELT_SHA,
            depth_samples=1,
            studio="lab_felt_v5_heightfield",
            lab_from_native=fixed.tolist(),
            max_exposure_age_s=float(max(sec - snapped)),
            native_score=score,
            effort_peak=meta["peak_effort"],
            replay_max_error=meta["replay_max_error"],
            unpaired_tail_ticks=int(len(native["state"]) - native["ticks"][-1]),
            native_command="7 arm targets in rad and inner pad opening in m, full commands at 2 kHz",
        ),
    )


def verify_archive(ep, meta):
    if meta["robot"]["name"] != ASSEMBLY or meta["source"]["capture"] != SOURCE or meta["space"] != "joint":
        raise ValueError("Unexpected T02 embodiment")
    a = {k: v[:] for k, v in ep["native/pdu"].items()}
    render = meta["render"]
    x, y, rows = decode(a, render["native_score"])
    s = ep["observation.sensors"]
    mic = s["audio:mic"]
    T = np.stack([s["depth:" + cam + "/camera_to_world_m"][:] for cam in CAMS[0]], axis=1)
    check_rig(a["hand"], np.asarray(render["lab_from_native"]), T, render["native_score"], len(x))
    if (
        not np.array_equal(ep["timestamp"][:], np.arange(len(x)) / 30)
        or any(
            not np.array_equal(s["depth:" + cam + "/timing"][:, 0], a["ticks"][:-1] / RATE) for cam in CAMS[0]
        )
        or not np.array_equal(x, ep["native/state"][:])
        or not np.array_equal(y, ep["native/command"][:])
        or not np.array_equal(x.astype("f"), ep["observation.state"][:])
        or not np.array_equal(y.astype("f"), ep["action"][:])
        or not np.array_equal(rows, ep["native/contact_rows"][:])
        or mic.attrs["source"] != AUDIO
        or mic.attrs["driver_hz"] != RATE
        or mic.attrs["driver_delay_samples"] != 24
        or not np.array_equal(energy_samples(a["loads"]), mic["energy_J"][:])
    ):
        raise ValueError("T02 archive lost servo, tactile or audio alignment")
