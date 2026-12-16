"""T03 wipe-v6 pilot. Preserve 1200 Hz mechanics and check the delayed 200 Hz feedback."""

from pathlib import Path

import numpy as np

from ..current import LOCK, digest, read
from .arm_pilots import sample_contacts, verified_worker
from .fr3_camera import MOUNT, wrist as wrist_pose, check_depth
from .geometry import CAMS, pinhole
from .studio import FELT_SHA
from .signals import MATERIALS
from .dimm_data import synthesize_packets

PILOT = "fr3-wipe"
SOURCE = "T03_coupled_fr3_parallel"
ASSEMBLY = "fr3_t03_parallel_slide"
AUDIO = "worldsonus_1200Hz_wipe_contact_energy"
WORKER = Path(__file__).with_name("wipe_arm.py")
RATE = 1200
BLOCK = 6
STRIDE = 40
CAP = np.array([87] * 4 + [12] * 3 + [40] * 2)
FINGER_PRELOAD = 0.00032


def check_score(score):
    if (
        score["key"] != "s1619-up-01"
        or score["split"] != "rapid"
        or score["case"] != "s1619-up-01-plane-coarse-event-full"
        or score["surface"] != "plane"
        or score["condition"] != "event"
        or score["mode"] != "full"
        or score["path"] != "angled"
        or score["branch"] != "two"
        or score["delay_ms"] != 5
        or score["passed"] is not True
        or score["failure"]
        or score["touches"] != 2
        or score["peak_N"] > 15
        or min(score["outbound"], score["inbound"], score["reversal"]) < 0.95
        or score["out_marks"] != 4
        or score["return_marks"] != 4
        or min(score["out_mm"], score["back_mm"]) <= 145
        or score["grasp_mm"] > 6
        or score["grasp_deg"] > 5
        or score["clearance_mm"] <= 50
    ):
        raise ValueError("Failed or incompatible T03 V6 score")


def check_evidence(raw, record):
    m = read(raw / "metrics.json")
    score = m["native_score"]
    files = read(LOCK)
    keys = {
        k.removeprefix("team/tasks/") for k in files if k.startswith("team/tasks/T03/") and k.endswith(".py")
    }
    keys.add("D05/render-task/arm.py")
    deps = m["physics"]["sha256"]
    if (
        record["code"] != "T03"
        or record["version"] != "wipe-v6"
        or record.get("arm_pilot") != PILOT
        or record["case"] != 0
        or m["case"] != 0
        or m["version"] != record["version"]
        or m["arm_pilot"] != PILOT
        or m["physics"]["mujoco"] != "3.4.0"
        or m["physics"]["numpy"] != "1.26.4"
        or set(deps) != keys
        or any(files.get("team/tasks/" + k, [None])[-1] != v for k, v in deps.items())
        or m["arm_model_sha256"] != files["team/tasks/arm-t01-t05/fr3.xml"][-1]
        or not verified_worker(record, m["worker_sha256"], digest(WORKER))
        or digest(raw / "arm.npz") != record["trajectory_sha256"]
        or digest(raw / "metrics.json") != record["metrics_sha256"]
        or m["hz"] != RATE
        or m["ticks"] != round(score["duration_s"] * RATE)
    ):
        raise ValueError("Unverified T03 arm source")
    check_score(score)
    measured = m["measured_score"]
    check_score(measured)
    error = np.asarray(m["replay_max_error"])
    if (
        error.shape != (3,)
        or not np.all((error >= 0) & (error <= 1e-10))
        or m["unintended_contacts"]
        or m["passed"] is not True
        or record["passed"] is not True
        or any(score[k] != measured[k] for k in score if k not in ("grasp_mm", "grasp_deg"))
        or len(m["events"]) != 2
        or m["controller"]["preload_m"] != FINGER_PRELOAD
        or not np.array_equal(np.min(m["hits"], axis=0), m["marks"])
    ):
        raise ValueError("T03 torque replay or measured-grasp check failed")
    return m


def check_feedback(a, score, begin):
    pad = a["pad"]
    count = len(pad) // BLOCK
    split = begin // BLOCK
    noise = np.random.default_rng(score["noise"]).normal(0, 0.035, (count, 2, 3))
    noise[split:] = np.random.default_rng(score["wipe_noise"]).normal(0, 0.035, (count - split, 2, 3))
    samples = pad.reshape(count, BLOCK, 2, 3).mean(1) + noise
    obs = samples[np.maximum(0, np.arange(count) - score["delay_ms"] // 5)]
    projection = obs.sum(1)[:, 2].copy()
    projection[split:] = obs[split:].sum(1) @ a["A"][begin, :, 2]
    bias = a["raw"][begin:, 11]
    correction = a["correction"]
    if (
        not np.allclose(a["samples"], samples, rtol=0, atol=1e-12)
        or not np.array_equal(a["obs"], a["samples"][np.maximum(0, np.arange(count) - 1)])
        or not np.allclose(a["raw"][:, 8], np.repeat(projection, BLOCK), rtol=0, atol=1e-10)
        or bias[0] != 0
        or correction.shape != (count - split,)
        or not np.allclose(np.diff(bias) * RATE, np.repeat(correction, BLOCK)[:-1], rtol=0, atol=1e-10)
    ):
        raise ValueError("T03 feedback, latency or correction mismatch")


def decode(a, render):
    score = render["native_score"]
    check_score(score)
    check_score(render["measured_score"])
    n = len(a["state"])
    ticks = a["ticks"]
    begin = round(score["start_s"] * RATE)
    if (
        n != round(score["duration_s"] * RATE)
        or n % BLOCK
        or begin % BLOCK
        or n - begin != 11076
        or ticks.dtype.kind not in "iu"
        or not np.array_equal(ticks, np.arange(n // STRIDE + 1) * STRIDE)
        or not np.array_equal(a["bounds"], begin + np.array([3276, 6036, 6396, 9156]))
        or any(not np.isfinite(v).all() for v in a.values())
    ):
        raise ValueError("Invalid T03 streams or clock")
    for key, dims in dict(
        state=(16,),
        velocity=(15,),
        reference=(9,),
        actuation=(9,),
        loads=(7,),
        raw=(13,),
        tool=(7,),
        pad=(2, 3),
        A=(3, 3),
        grip=(3,),
        orientation=(3, 3),
        width=(),
        p=(3,),
    ).items():
        if a[key].shape != (n, *dims):
            raise ValueError(f"Invalid T03 {key}")
    raw, loads, ref, q = a["raw"], a["loads"], a["reference"], a["state"]
    half = a["width"] * 0.5 - FINGER_PRELOAD * np.clip((0.059 - a["width"]) / 0.003, 0.0, 1.0)
    if (
        np.any(abs(a["actuation"]) > CAP)
        or not np.array_equal(abs(a["actuation"]).max(0), render["effort_peak"])
        or not np.array_equal((abs(a["actuation"]) == CAP).sum(0), render["saturated_ticks"])
        or not np.array_equal(q[:, :7], a["tool"])
        or not np.allclose(ref[:, 7:], half[:, None], atol=1e-12, rtol=0)
        or not np.allclose(raw[:, 9], np.arange(n) / RATE, atol=1e-12, rtol=0)
        or np.any(loads < 0)
        or not np.array_equal(raw[:, 6:8], loads[:, :2])
        or not np.array_equal(raw[:, 10], loads[:, 6])
        or not np.allclose(raw[:, 0], raw[:, 2:6].sum(1), rtol=0, atol=1e-10)
        or abs(raw[:, 0].max() - score["peak_N"]) > 1e-10
    ):
        raise ValueError("Invalid T03 tool, actuation or loads")
    check_feedback(a, score, begin)
    i, j, k, l = a["bounds"]
    band = (raw[:, 0] >= 2.5) & (raw[:, 0] <= 10.5)
    if (
        not np.array_equal(a["hits"], render["hits"])
        or a["hits"].shape != (2, 4)
        or not np.all((a["hits"][0] >= i) & (a["hits"][0] < j))
        or not np.all((a["hits"][1] >= k) & (a["hits"][1] < l))
        or len(render["events"]) != 2
        or any(
            not 59 <= e["frame"] < begin or raw[e["frame"] - 59 : e["frame"] + 1, 0].max() <= 0.1
            for e in render["events"]
        )
        or [band[i:j].mean(), band[j:k].mean(), band[k:l].mean()]
        != [score["outbound"], score["reversal"], score["inbound"]]
    ):
        raise ValueError("T03 probe, marks or stroke score mismatch")
    idx = ticks[:-1]
    state = np.c_[q[idx, 7:14], q[idx, 14:].sum(1)]
    command = np.c_[ref[idx, :7], ref[idx, 7:].sum(1)]
    return state, command, sample_contacts(a["contacts"], ticks, loads)


def energy_samples(loads):
    if loads.ndim != 2 or loads.shape[1] != 7 or not np.isfinite(loads).all() or np.any(loads < 0):
        raise ValueError("Invalid T03 pad, board or table loads")
    energy = loads**2 / (2 * 25000.0)
    return np.maximum(np.diff(energy, axis=0, prepend=energy[:1]), 0).sum(1)


def acoustic_driver(energy):
    pulse = np.zeros(len(energy) // STRIDE * 1600)
    slots = pulse[40::40]
    slots[:] = energy[: len(slots)]
    return pulse


def synthesize(loads):
    return synthesize_packets(acoustic_driver(energy_samples(loads)), MATERIALS["T03"])


def check_rig(a, fixed, T):
    from .rig import lab_pose

    ticks = a["ticks"][:-1]
    if a["hand"].shape != (len(ticks), 3, 4) or not np.array_equal(fixed, np.eye(4)):
        raise ValueError("Invalid T03 lab transform")
    for i, tick in enumerate(ticks):
        H = a["hand"][i]
        p, R = H[:, 3], H[:, :3]
        wrist = wrist_pose(p, R)
        left, right = a["state"][tick, 14:]
        if (
            not np.allclose(T[i], [lab_pose(), wrist], atol=1e-6, rtol=0)
            or not np.allclose(p + R @ [0, (right - left) * 0.5, 0.148], a["grip"][tick], atol=1e-10, rtol=0)
            or not np.allclose(
                R @ np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]]), a["orientation"][tick], atol=1e-10, rtol=0
            )
        ):
            raise ValueError("T03 camera detached from the measured grasp")


def read_arm(source, images, evidence):
    with np.load(source, allow_pickle=False) as z:
        native = dict(z)
    meta = read(source.with_name("metrics.json"))
    with np.load(images, allow_pickle=False) as z:
        if not np.array_equal(z["ticks"], native["ticks"][:-1]):
            raise ValueError("T03 RGB-D clock changed")
        rgb, depth, T, fov, fixed, hand = (
            z[k] for k in ("rgb", "depth_mm", "T", "fov", "lab_from_native", "hand")
        )
    check_depth(depth[:, 1])
    native["hand"] = hand
    render = dict(
        backend="mujoco_egl",
        arm_pilot=PILOT,
        native_hz=RATE,
        solver="3.4.0",
        whole_arm=True,
        fidelity="FR3_lumped_slides_with_original_T03_pads",
        virtual_wrist=True,
        wrist_mount=MOUNT,
        lab_surface_sha256=FELT_SHA,
        depth_samples=1,
        studio="lab_felt_v5_heightfield",
        lab_from_native=fixed.tolist(),
        max_exposure_age_s=0.0,
        native_score=meta["native_score"],
        measured_score=meta["measured_score"],
        effort_peak=meta["peak_effort"],
        saturated_ticks=meta["saturated_ticks"],
        hits=meta["hits"],
        events=meta["events"],
        controller=meta["controller"],
        replay_max_error=meta["replay_max_error"],
        unpaired_tail_ticks=int(len(native["state"]) - native["ticks"][-1]),
        native_command="7 arm targets in rad and preloaded inner opening in m, full commands at 1200 Hz",
        loads="pad L R, board zones 0..3, table (N)",
        mark_rule="visible through first qualifying hit tick",
    )
    state, target, contacts = decode(native, render)
    check_rig(native, fixed, T)
    n = len(state)
    sec = np.arange(n) / 30
    timing = np.repeat(np.c_[sec, sec, sec, np.ones(n)][:, None, :], 2, axis=1)
    return dict(
        state=state,
        x=state,
        target=target,
        action=target,
        wipe=native,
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
        render=render,
    )


def verify_archive(ep, meta):
    if meta["render"].get("wrist_mount") != MOUNT:
        raise ValueError("Missing FR3 wrist mount provenance")
    check_depth(ep["observation.sensors/depth:wrist/values"][:])
    if meta["robot"]["name"] != ASSEMBLY or meta["source"]["capture"] != SOURCE or meta["space"] != "joint":
        raise ValueError("Unexpected T03 embodiment")
    a = {k: v[:] for k, v in ep["native/wipe"].items()}
    render = meta["render"]
    x, y, rows = decode(a, render)
    s = ep["observation.sensors"]
    mic = s["audio:mic"]
    T = np.stack([s["depth:" + cam + "/camera_to_world_m"][:] for cam in CAMS[0]], axis=1)
    check_rig(a, np.asarray(render["lab_from_native"]), T)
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
        or mic.attrs["driver_delay_samples"] != 40
        or not np.array_equal(energy_samples(a["loads"]), mic["energy_J"][:])
    ):
        raise ValueError("T03 archive lost servo, tactile or audio alignment")
