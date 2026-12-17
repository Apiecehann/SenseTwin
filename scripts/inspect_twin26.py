"""Verify a pilot directory and export a portable, offline review. Never run an expert."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import shutil
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import h5py
import numpy as np

from sensetwin.envs.sim2real_bench import all_tasks, resolve_task
from sensetwin.envs.sim2real_bench.current import digest, read, LOCK
from sensetwin.envs.sim2real_bench.multimodal.pipeline import (
    publish,
    validate_record,
    FIXTURE_SCRIPTS,
    episodes,
)
from sensetwin.envs.sim2real_bench.multimodal.native_evidence import NATIVE_ONLY, export_native
from sensetwin.envs.sim2real_bench.multimodal.cabinet_review import diagnose
from sensetwin.envs.sim2real_bench.multimodal.cabinet import GRIP_VARIANTS


def scene_sample(ep):
    """Measure the top plane only inside the physical workbench at the initial observation."""
    from sensetwin.envs.sim2real_bench.multimodal.geometry import rays, unproject_z_mm

    s = ep["observation.sensors/depth:scene"]
    z = s["values"][0]
    xyz = unproject_z_mm(z[None], rays(s["K"][:][None]), s["camera_to_world_m"][0:1])[0]
    mask = (
        (z > 0)
        & (abs(xyz[:, :, 0] - 0.335) < 0.48)
        & (abs(xyz[:, :, 1]) < 0.675)
        & (abs(xyz[:, :, 2]) < 0.0025)
    )
    if not mask.any():
        raise ValueError("No table plane sample")
    height = xyz[:, :, 2][mask] * 1000
    return dict(
        frame=0,
        table_pixels=int(mask.sum()),
        selection_mm=2.5,
        height_p05_p50_p95_mm=np.percentile(height, [5, 50, 95]).round(4).tolist(),
        mean_rgb=np.mean(ep["observation.images.scene"][0][mask], axis=0).round(2).tolist(),
    )


def check_guest(record, render, source, raw):
    """Bind the guest, task result and archive to the same trajectory."""
    from sensetwin.envs.sim2real_bench.multimodal.chip_runtime import check_evidence

    receipt = record["expert"].get("physics_runtime_sha256")
    if receipt is None and "producer" not in render and "runtime.json" not in source["evidence"]:
        return
    if (
        receipt is None
        or receipt != source["evidence"].get("runtime.json")
        or receipt != digest(raw / "runtime.json")
        or render.get("physics_platform") != "Windows"
        or render.get("producer") != check_evidence(raw, record["case"])
    ):
        raise ValueError("Unverified T01 production environment")


def compare_chip_shards(primary, other):
    """Independent producers must generate identical arrays. Runtime metadata remains distinct."""

    def fields(h):
        keys = []

        def collect(name, item):
            if isinstance(item, h5py.Dataset):
                keys.append(name)

        h.visititems(collect)
        return keys

    with h5py.File(primary, "r") as a, h5py.File(other, "r") as b:
        keys = fields(a)
        if not keys or keys != fields(b):
            raise ValueError("Different T01 dataset keys")
        for key in keys:
            x, y = a[key], b[key]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"Different T01 layout: {key}")
            if not x.ndim or x.dtype.hasobject:
                if not np.array_equal(x[()], y[()]):
                    raise ValueError(f"Different T01 value: {key}")
            else:
                for i in range(0, len(x), 32):
                    if x[i : i + 32].tobytes() != y[i : i + 32].tobytes():
                        raise ValueError(f"Different T01 array: {key} near frame {i}")
    return keys


def compare_pickups(primary, other):
    """Compare outputs only, after both producers have passed the original pickup check."""
    a, b = primary / "raw/T01", other / "raw/T01"
    if (a / "chip.npz").samefile(b / "chip.npz") or (b / "runtime.json").exists():
        raise ValueError("Expected separate host and Windows runs")
    with np.load(a / "chip.npz", allow_pickle=False) as x, np.load(b / "chip.npz", allow_pickle=False) as y:
        keys = {
            "q0",
            "qpos",
            "ctrl",
            "poses",
            "contacts",
            "pickup",
            "prefix",
            "prefix_sha",
            "numpy",
            "mujoco",
            "platform",
        }
        if set(x.files) != keys or set(y.files) != keys:
            raise ValueError("Unexpected T01 physics evidence")
        for key in sorted(keys):
            u, v = x[key], y[key]
            if u.dtype != v.dtype or u.shape != v.shape or u.tobytes() != v.tobytes():
                raise ValueError(f"T01 producer discrepancy: {key}")
        result = dict(
            ticks=len(x["qpos"]),
            contact_rows=len(x["contacts"]),
            prefix_ticks=int(x["prefix"]),
            prefix_sha256=str(x["prefix_sha"]),
            matched=sorted(keys),
        )
    if read(a / "metrics.json") != read(b / "metrics.json"):
        raise ValueError("T01 verdicts differ")
    return result


def verify_episode(base, record, name, report, output, deep):
    from sensetwin.envs.sim2real_bench.multimodal.archive import readback, pilot_layout
    from sensetwin.envs.sim2real_bench.multimodal.geometry import require_lab, CAMS, FLOW_CAMS
    from sensetwin.learning.twin26.data_manifest import require_current_dataset, DatasetContractError

    code = record["code"]
    if Path(name).name != name:
        raise ValueError("Invalid episode name")
    path = base / "shards" / f"{code}-{name}.h5"
    if read(path.with_suffix(".json")) != report or digest(path) != report["sha256"]:
        raise ValueError("Receipt mismatch")
    source = report["source"]
    if source["code"] != code or source["case"] != record["case"] or source["episode"] != name:
        raise ValueError("Incorrect task, case or episode")
    for filename, sha in source["evidence"].items():
        if not any(
            (rel == filename or Path(rel).name == filename) and row["sha256"] == sha
            for rel, row in record["inventory"].items()
        ):
            raise ValueError(f"Missing source input {filename}")
    if deep:
        checked = readback(path, expected=source)
        if not all(
            checked[key] == report[key] for key in ("sha256", "frames", "shape", "contacts", "peak_frame")
        ):
            raise ValueError("Loader or sensor output changed")
    try:
        require_current_dataset(path)
    except DatasetContractError as exc:
        if "train collection" not in str(exc):
            raise
    else:
        raise ValueError("Training admitted a pilot")
    with h5py.File(path, "r") as hf:
        meta = json.loads(hf.attrs["manifest"])
        if meta["source"] != source or meta["sim2real_contract"].get("collection_split") != "pilot":
            raise ValueError("Invalid pilot manifest")
        if meta["render"].get("pad_pilot") != record["expert"].get("pad_pilot"):
            raise ValueError("Unmatched T05 pad pilot")
        if meta["render"].get("arm_pilot") != record["expert"].get("arm_pilot"):
            raise ValueError("Inconsistent arm pilot provenance")
        if meta.get("space") != pilot_layout(resolve_task(code), record["expert"].get("arm_pilot"))[0]:
            raise ValueError("Incorrect state or command space")
        if code == "T01":
            check_guest(record, meta["render"], source, base / record["raw"])
        ep = hf["episode_0000"]
        sample = scene_sample(ep)
        if meta["render"].get("studio") == "lab_felt_v5_heightfield":
            from sensetwin.envs.sim2real_bench.multimodal.studio import FELT_SHA

            if (
                meta["render"].get("lab_surface_sha256") != FELT_SHA
                or meta["render"].get("depth_samples") != 1
            ):
                raise ValueError("Unexpected lab profile")
            if abs(sample["height_p05_p50_p95_mm"][1]) > 0.5:
                raise ValueError("Unexpected workbench depth offset")
        record.setdefault("lab_audit", {})[name] = sample
        comparison = base / "reprojection" / (Path(record["raw"]).name + ".json")
        if comparison.exists():
            check = read(comparison)
            if (
                check["sha256"] != report["sha256"]
                or check["code"] != code
                or check["case"] != record["case"]
            ):
                raise ValueError("Mismatched visual replay audit")
            record["reprojection"] = check
        sensors = ep["observation.sensors"]
        names = (
            FLOW_CAMS
            if meta["space"] == "flow_process"
            else CAMS[int(resolve_task(code).embodiment == "piper_neote")]
        )
        require_lab(
            np.stack([sensors["depth:" + key + "/K"][:] for key in names]),
            sensors["depth:scene/camera_to_world_m"][:],
        )
        cloud = sensors["pointcloud_fused:workspace/values"][report["peak_frame"]]
        if not np.isfinite(cloud).all() or cloud.shape != (2048, 6):
            raise ValueError("Invalid cloud sample")
    preview = report["preview"]
    if preview["source_sha256"] != report["sha256"] or preview["peak_frame"] != report["peak_frame"]:
        raise ValueError("Preview source mismatch")
    for ext in ("mp4", "png"):
        expected = path.stem + "-" + report["sha256"][:12] + "." + ext
        src = base / "previews" / expected
        if preview[ext] != expected or digest(src) != preview[ext + "_sha256"]:
            raise ValueError("Invalid preview file")
        dest = output / "previews" / expected
        dest.parent.mkdir(exist_ok=True, parents=True)
        if not dest.is_file() or digest(dest) != preview[ext + "_sha256"]:
            shutil.copy2(src, dest)
    return np.round(cloud * np.array([1000, 1000, 1000, 255, 255, 255])).astype(int).ravel().tolist()


def inspect_case(base, progress, output, deep, *, label=None):
    record = read(progress)
    code = record["code"]
    task = resolve_task(code)
    expected = code if record["case"] == 0 else f"{code}-{record['case']}"
    if (
        progress.stem != expected
        or record["raw"] != "raw/" + expected
        or task.version != record["version"]
        or task.task_id != record["task_id"]
        or record.get("training_admitted") is not False
    ):
        raise ValueError("Unexpected progress identity")
    raw = base / record["raw"]
    if "expert" in record:
        validate_record(task, record["expert"], record["case"])
        if record.get("pad_pilot") != record["expert"].get("pad_pilot"):
            raise ValueError("Mislabeled T05 geometry")
        if record.get("pad_pilot") and record["expert"].get("passed"):
            from sensetwin.envs.sim2real_bench.multimodal.swipe_data import evidence

            evidence(raw, record["expert"])
        if record.get("arm_pilot") != record["expert"].get("arm_pilot"):
            raise ValueError("Mislabeled arm pilot")
        if record.get("arm_pilot") and record["expert"].get("passed"):
            from sensetwin.envs.sim2real_bench.multimodal.arm_pilots import protocol

            protocol(code, record["arm_pilot"]).check_evidence(raw, record["expert"])
        if read(raw / "result.json") != record["expert"]:
            raise ValueError("Expert verdict changed")
    for key, item in record.get("inventory", {}).items():
        p = (raw / key).resolve()
        if not p.is_relative_to(raw) or not p.is_file() or digest(p) != item["sha256"]:
            raise ValueError(f"Input digest mismatch: {key}")
    clouds = {}
    for name, report in record["episodes"].items():
        if report.get("loadable"):
            if record["expert"]["passed"] is not True or code in ("O03", "O04"):
                raise ValueError("Restricted episode")
            clouds[report["sha256"]] = verify_episode(base, record, name, report, output, deep)
    if record["stage"] in (
        "pilot_readback",
        "fixture_readback",
        "kinematic_readback",
        "tool_readback",
        "process_readback",
    ):
        expected_space = (
            "kinematic_readback"
            if code in ("A02", "A04", "A05")
            else "fixture_readback" if code in FIXTURE_SCRIPTS else "pilot_readback"
        )
        if record.get("arm_pilot"):
            expected_space = "pilot_readback"
        if code == "O01" and not record.get("arm_pilot"):
            expected_space = "tool_readback"
        elif code == "A01" and not record.get("arm_pilot"):
            expected_space = "process_readback"
        names = {name for name, _, _ in episodes(raw, code, record["case"])}
        if (
            not clouds
            or len(clouds) != len(record["episodes"])
            or record["stage"] != expected_space
            or set(record["episodes"]) != names
        ):
            raise ValueError("Incomplete or mislabeled pilot group")
    if (
        code in NATIVE_ONLY
        and not record.get("arm_pilot")
        and record["stage"]
        in (
            "expert_failed",
            "raw_only",
            "kinematic_readback",
            "fixture_readback",
            "tool_readback",
            "process_readback",
        )
    ):
        record["native"] = export_native(raw, record, output)
    publish(output / "progress" / (label or progress.name), record)
    return record, clouds


def inspect_cabinet(base, output, cache, record, diagnostic, clouds, indexed=None):
    from sensetwin.envs.sim2real_bench.multimodal.cabinet_data import cabinet_archive

    if not diagnostic or set(record["episodes"]) != {row["name"] for row in diagnostic}:
        raise ValueError("D04 score and episode set differ")
    for row in diagnostic:
        folder = base / record["raw"] / "D04" / row["name"]
        status = cabinet_archive(folder, record, cache)
        if indexed is not None:
            from sensetwin.envs.sim2real_bench.multimodal.cabinet_optics import recover

            status = recover(status, indexed)
        preview = status["preview"]
        if (
            status["loadable"]
            or status["peak_frame"] != row["step"]
            or preview["source_sha256"] != status["sha256"]
            or preview["peak_frame"] != row["step"]
        ):
            raise ValueError("Mismatched D04 diagnostic")
        with h5py.File(status["path"], "r") as h:
            e = h["episode_0000"]
            point = e["observation.sensors/pointcloud_fused:workspace/values"][row["step"]]
            if not np.isclose(e["native/normal_load_N"][row["step"]].max(), row["peak_N"]):
                raise ValueError("Incorrect load peak")
            row["lab_audit"] = scene_sample(e)
            clouds[status["sha256"]] = (
                np.round(point * np.array([1000, 1000, 1000, 255, 255, 255])).astype(int).ravel().tolist()
            )
        for ext in ("mp4", "png"):
            src = (indexed if indexed is not None else cache) / "previews" / preview[ext]
            dest = output / "previews" / src.name
            dest.parent.mkdir(exist_ok=True, parents=True)
            if not dest.is_file() or digest(dest) != preview[ext + "_sha256"]:
                shutil.copy2(src, dest)
            if digest(dest) != preview[ext + "_sha256"]:
                raise ValueError("Corrupt D04 diagnostic preview")
        row["partial"] = status


def inspect_grip_attempt(folder, output, diagnostic, deep, clouds):
    """Inspect one separately identified controller run, without changing main pilot counts."""
    folder = folder.resolve(strict=True)
    key = folder.name
    if key not in GRIP_VARIANTS or key in diagnostic:
        raise ValueError("Unexpected grip attempt")
    trial, views = inspect_case(folder, folder / "progress/D04.json", output / "attempts" / key, deep)
    if trial["expert"].get("controller_pilot") != key:
        raise ValueError("Mislabeled grip attempt")
    diagnostic[key] = diagnose(folder, trial, output)
    for row in diagnostic[key]:
        row["stage"] = trial["stage"]
        row["error"] = trial["episodes"].get(row["name"], {}).get("error")
        row["record"] = f"attempts/{key}/progress/D04.json"
        ep = trial["episodes"].get(row["name"], {})
        if ep.get("loadable"):
            if (
                not row["accepted"]
                or ep["render"].get("controller_pilot") != key
                or ep["sha256"] not in views
            ):
                raise ValueError("Unverified D04 controller episode")
            row["archive"] = ep
            row["lab_audit"] = trial["lab_audit"][row["name"]]
            clouds[ep["sha256"]] = views[ep["sha256"]]


def compare_press(base, arm):
    from sensetwin.envs.sim2real_bench.multimodal.native_evidence import pcm16

    native = base / "raw/A04/A04/000"
    root = arm / "raw/A04"
    measured = read(root / "metrics.json")
    old = read(native / "episode.json")
    if measured["native_score"] != {k: v for k, v in old.items() if k != "previous"}:
        raise ValueError("A04 changed scene, listener or score")
    cmd = old["current"]["command"]
    off = old["current"]["off"]
    pcm = pcm16(root / "mic.wav")
    with (
        np.load(native / "current.npz", allow_pickle=False) as a,
        np.load(root / "arm.npz", allow_pickle=False) as b,
    ):
        button = b["button"]
        delta = abs(a["button"] - button).max(0)
        touch = np.flatnonzero(button[:, 2] > 0)
        on = int(np.flatnonzero(button[:, 3])[0])
        if (
            not np.array_equal(pcm, a["pcm"])
            or not np.array_equal(b["drive"], a["state"])
            or not np.array_equal(b["fed"].ravel(), pcm[: cmd * 1600])
            or delta[3]
            or not (0 < delta[1] and 0 < delta[2])
            or np.any(b["loads"].max(0) <= 0)
            or not len(touch)
        ):
            raise ValueError("A04 changed acoustic history, missing contact or duplicated button")
        return dict(
            command=cmd,
            on=on,
            off=off,
            pcm_samples=len(pcm),
            drive_rows=len(b["drive"]),
            peak_force=measured["peak_force"],
            max_travel_delta_mm=float(delta[1]),
            max_force_delta_N=float(delta[2]),
            grade=old["current"]["grade"],
            min_clearance_mm=measured["min_clearance_mm"],
            events=[
                dict(name=k, frame=int(i), step=int(i) - 1)
                for k, i in [
                    ("contact", touch[0]),
                    ("on", on),
                    ("command", cmd),
                    ("off", off),
                    ("clear", touch[-1] + 1),
                ]
            ],
        )


def compare_pour(base, arm):
    original = base / "raw/A01/A01/000"
    raw = arm / "raw/A01"
    before, after = (read(p / "trial.json") for p in (original, raw))
    for key in ("seed", "initial_ml", "target_ml", "rate_ml_s", "calibrated", "noise_dbfs", "gain_db"):
        if before[key] != after[key]:
            raise ValueError("A01 mismatched water case")
    if not before["passed"] or not after["passed"] or digest(original / "mic.wav") == digest(raw / "mic.wav"):
        raise ValueError("A01 needs two independently scored microphone records")
    meta = read(raw / "metrics.json")
    events = []
    with np.load(raw / "arm.npz", allow_pickle=False) as a:
        for key, i in (
            ("arrival", np.flatnonzero(a["arrival_ml_s"] > 0)[0] + 1),
            ("slow", after["slow_frame"]),
            ("cut", after["cut_frame"]),
        ):
            tick = a["ticks"][i - 1] - 1
            events.append(
                dict(
                    name=key,
                    frame=int(i),
                    pitch_deg=float(a["pitch"][tick]),
                    volume_ml=float(a["levels"][i - 1, 2]),
                    loads_N=a["loads"][tick].tolist(),
                )
            )
        ticks = len(a["state"])
        blocks = len(a["levels"])
    return dict(
        original=before,
        measured=after,
        events=events,
        ticks=ticks,
        blocks=blocks,
        max_lip_error_mm=meta["max_lip_error_mm"],
        audio_audit=meta["audio_audit"],
        replay_exact=meta["replay_exact"],
    )


def compare_peg(base, arm):
    original = base / "raw/A05/A05/000/trial.npz"
    raw = arm / "raw/A05"
    native = read(original.with_suffix(".json"))
    live = read(raw / "metrics.json")["native_score"]
    same = ("seed", "offset", "mode", "goal", "config", "engine", "phase", "checks")
    if any(native[k] != live[k] for k in same) or not native["passed"] or not live["passed"]:
        raise ValueError("Mismatched tuning conditions or checks")
    with np.load(original, allow_pickle=False) as ref, np.load(raw / "arm.npz", allow_pickle=False) as a:
        delta = np.abs(a["pcm"].astype(np.int32) - ref["pcm"])
        qerr = abs(a["q"] - ref["q"]).max(1)
        pick_err = np.linalg.norm(a["post"][:, 17:20] - ref["pick"][:, :3, 3], axis=1)
        if (
            not np.array_equal(a["pick"], ref["pick"])
            or not delta.any()
            or np.flatnonzero(delta)[0] < 105 * 1600
            or not (qerr > 1e-8).any()
            or np.flatnonzero(qerr > 1e-8)[0] != 253
            or not 0 < pick_err.max() < 0.001
            or np.any(a["loads"][:, :2] <= 0)
        ):
            raise ValueError("A05 missing real grip or unexpected command before the second correction")
        events = []
        for j, (x, y) in enumerate(zip(native["events"], live["events"], strict=True)):
            if any(x[k] != y[k] for k in ("frame", "decision", "kind", "valid", "held", "free")):
                raise ValueError("A05 changed original listening windows")
            events.append(
                dict(
                    frame=y["frame"],
                    decision=y["decision"],
                    kind=y["kind"],
                    original_hz=x["hz"],
                    heard_hz=y["hz"],
                    shaft_hz=y["hz_true"],
                    radians=y["radians"],
                    pick_sweep_mm=float(a["crossings"][j, 2] * 1000),
                    pcm_delta=int(np.max(abs(a["fed"][j].astype(np.int32) - ref["fed"][j]))),
                )
            )
        return dict(
            events=events,
            original_cents=native["final_cents"],
            measured_cents=live["final_cents"],
            original_turns=native["turns"],
            measured_turns=live["turns"],
            max_pick_error_mm=float(pick_err.max() * 1000),
            first_pcm_delta=int(np.flatnonzero(delta)[0]),
            peak_pcm_delta=int(delta.max()),
            pick_grip_min_N=a["loads"][:, :2].min(0).tolist(),
            contact_rows=len(a["contacts"]),
        )


def compare_cell(base, arm):
    """Match the scheduled expert, keeping both scores and both solved histories."""
    orig = base / "raw/O05"
    root = arm / "raw/O05"
    fixture = read(orig / "metrics.json")
    score = read(root / "metrics.json")
    split = score["split"]
    with (
        np.load(orig / "trajectory.npz", allow_pickle=False) as schedule,
        np.load(orig / "fixture.npz", allow_pickle=False) as local,
        np.load(root / "arm.npz", allow_pickle=False) as coupled,
    ):
        if (
            any(score[k] != int(schedule[k]) for k in ("scene", "act", "id"))
            or not np.array_equal(schedule["p"], coupled["parameters"])
            or not np.array_equal(schedule["first"], fixture["first"])
            or not np.array_equal(schedule["next"], fixture["retry"])
        ):
            raise ValueError("O05 changed scheduled scene, registration or scores")
        delta = abs(local["motor_controls"] - coupled["commands"])
        force = coupled["force"]
        if (
            delta[: split + 2481].any()
            or np.delete(delta, [2, 9], axis=1).any()
            or not delta[:, 2].any()
            or np.array_equal(force, local["force_stream"])
            or not np.array_equal(coupled["ticks"], local["decision_ticks"][:-1])
        ):
            raise ValueError("O05 changed expert or duplicated fixture forces")
        first = np.flatnonzero(force[:split, 1:3].sum(1) > 0.05)
        contact = np.flatnonzero(force[split:, 8] > 0.05) + split
        events = []
        for name, tick in [
            ("contact", first[0] + 1),
            ("lift", first[-1] + 2),
            ("retry", split),
            ("housing", contact[0] + 1),
            ("peak", split + force[split:, 8].argmax() + 1),
            ("release", contact[-1] + 2),
        ]:
            step = int(np.searchsorted(coupled["ticks"], tick))
            if step >= len(coupled["ticks"]):
                raise ValueError("O05 event beyond final exposure")
            events.append(dict(name=name, tick=int(tick), step=step))
        return dict(
            fixture=fixture,
            measured={k: score[k] for k in ("first", "retry", "passed")},
            events=events,
            peak_height_change_mm=float(delta.max() * 1000),
            support_min_N=float(min(score["first"][8], score["retry"][8])),
            first_changed_tick=int(np.flatnonzero(delta[:, 2])[0]),
        )


def compare_driver(base, arm):
    from sensetwin.envs.sim2real_bench.multimodal.native_evidence import pcm16

    orig = base / "raw/O01"
    root = arm / "raw/O01"
    first = read(orig / "metrics.json")
    m = read(root / "metrics.json")
    second = m["native_score"]
    keys = "i seed group condition work lift clearance gap initial_miss corrected retry_tick guard timeout plant_ok passed final_gap seated withdrawn drive stop version"
    if (
        not all(first[k] == second[k] for k in keys.split())
        or not second["passed"]
        or not second["initial_miss"]
        or not second["corrected"]
    ):
        raise ValueError("O01 scene, retry or acceptance changed")
    with (
        np.load(orig / "demos/0000.npz", allow_pickle=False) as a,
        np.load(root / "arm.npz", allow_pickle=False) as b,
    ):
        old = a["trace"]
        tr = b["solver"]
        measured = tr[19::20]
        n = min(len(old), len(measured))
        if (
            np.array_equal(old[:n], measured[:n])
            or not np.array_equal(a["controls"][:n, 3:], b["controls"][:n, 3:])
            or np.array_equal(a["pcm"][: n * 480], pcm16(root / "mic.wav")[: n * 480])
        ):
            raise ValueError("O01 duplicate trajectory or altered alignment targets")
        travel = np.maximum.accumulate(measured[:, 0]) - measured[:, 0]
        if (travel[:-1] >= 7.5).any() or travel[-1] < 7.5:
            raise ValueError("O01 premature termination")
        events = []
        for label, k in [
            ("contact", np.flatnonzero(tr[:, 4] > 0.05)[0] + 1),
            ("retry", second["retry_tick"] * 20),
            ("seat", np.flatnonzero(tr[:, 9] >= 1.14)[0] + 1),
            ("clutch", np.flatnonzero(tr[:, 7])[0] + 1),
            ("heard", m["audio_audit"]["heard_block"] * 20),
            ("unload", np.flatnonzero(tr[:, 4] > 2)[-1] + 2),
        ]:
            step = int(np.searchsorted(b["ticks"], k))
            if step >= len(b["ticks"]):
                raise ValueError("O01 event beyond the last exposure")
            events.append(dict(name=label, tick=int(k), step=step))
        return dict(
            native=first,
            measured=second,
            events=events,
            travel_mm=travel[-2:].tolist(),
            sampled_force_peak=m["sampled_force_peak"],
            audio=m["audio_audit"],
        )


def compare_beads(base, arm):
    """Independent robot trial and original mandated-drive result, never pooled."""
    old = read(base / "raw/A02/A02/000/trial.json")
    measured = read(arm / "raw/A02/metrics.json")
    if (
        not old["score"]["passed"]
        or not measured["passed"]
        or any(
            old["report"][k] != measured["report"][k]
            for k in (
                "seed",
                "target",
                "feedback",
                "muted",
                "bore_mm",
                "mass_g",
                "fps",
                "engine",
                "sample_rate",
            )
        )
    ):
        raise ValueError("A02 scene or controller changed")
    with (
        np.load(base / "raw/A02/A02/000/trial.npz", allow_pickle=False) as a,
        np.load(arm / "raw/A02/arm.npz", allow_pickle=False) as b,
    ):
        i = np.rint(np.arange(810) * 2000 / 60).astype(int)
        if not np.array_equal(a["frames"][0], b["frames"][0]):
            raise ValueError("A02 initial layout changed")
        # The first command after hearing the steel hit can legitimately differ.
        t = min(
            r["decisions"][0]["start"] + r["decisions"][0]["command_s"]
            for r in (old["report"], measured["report"])
        )
        prefix = i <= round(t * 2000)
        if not np.array_equal(a["frames"][prefix, :3], b["plan"][i[prefix]]):
            raise ValueError("A02 dose commands changed before feedback")
        grip = b["gap"]
        loads = b["loads"]
        rise = np.flatnonzero(loads[:, 0] > 0)
        contact = (loads[:, 2:4] > 0).all(1)
        both = np.flatnonzero(contact)
        if not len(rise) or not len(both):
            raise ValueError("Missing A02 bead impacts or bilateral grasp")
        # The fingers unload independently during opening. Preserve every gap
        # and the bottle's height, including the short free descent at release.
        opening = int(np.flatnonzero(np.diff(b["reference"][:, 7]) < 0)[0]) + 1
        last = int(np.flatnonzero((loads[:, 2:4] > 0).any(1))[-1])
        desk = int(np.flatnonzero(loads[last:, 4] > 0)[0]) + last
        gaps = np.flatnonzero(~contact[both[0] : both[-1] + 1]) + both[0]
        tip = measured["audio_audit"][0]
        events = [
            ("grasp", int(both[0]) + 1),
            ("impact", int(rise[0]) + 1),
            ("trigger", int(round(tip["decision_sample"] / 24))),
            ("command", int(round(tip["command_sample"] / 24))),
            ("release", last + 2),
        ]
        return dict(
            source=str(arm),
            original=old,
            measured=measured,
            matched_targets=int(prefix.sum()),
            release=dict(
                opening_tick=opening,
                interrupted_ticks=gaps.tolist(),
                before_opening=int((gaps < opening).sum()),
                last_pad_tick=last,
                first_desk_tick=desk,
                height_mm=float(b["state"][last + 1, 1] * 1000),
            ),
            min_gap_mm=float(1000 * grip.min()),
            events=[
                dict(name=label, tick=tick, step=(tick * 30 + 1999) // 2000 - 1) for label, tick in events
            ],
        )


def compare_cans(base, arm, case):
    """Pair only the commanded prefix. The first ambiguous decision ends case 0 in the fixture."""
    import hashlib

    key = "A03-1" if case else "A03"
    folder = base / "raw" / key / "A03" / f"{case:03d}"
    fixture = read(folder / "trial.json")
    current = arm / "raw" / key
    meta = read(current / "metrics.json")
    report = meta["native_score"]
    if any(
        fixture[k] != report[k]
        for k in ("seed", "truth", "sources", "registered", "docks", "mode", "engine", "config", "loads")
    ):
        raise ValueError("A03 fixture and arm scenes differ")
    first = fixture["clips"][0]
    audit = meta["audio_audit"][0]
    prefix = fixture["frames"] if case else first["decision"]
    with (
        np.load(folder / "trial.npz", allow_pickle=False) as ref,
        np.load(current / "arm.npz", allow_pickle=False) as robot,
    ):
        if (
            not np.array_equal(ref["path"][:prefix], robot["commanded_path"][:prefix])
            or not np.array_equal(ref["raw"], ref["fed"])
            or first["decision"] != report["clips"][0]["decision"]
        ):
            raise ValueError("A03 controller prefix or unmodified microphone changed")
        original = ref["fed"][0]
        original_hash = hashlib.sha256(original.tobytes()).hexdigest()
        delta = int(abs(original.astype(int) - robot["fed"][0]).max())
    fragile = any(v["nominal"]["dock"] != v["measured"]["dock"] for v in meta["audio_audit"])
    if case == 0 and (
        first["reason"] != "ambiguous"
        or first["pred"] is not None
        or fixture["passed"]
        or not fragile
        or audit["nominal"]["sha256"] != original_hash
        or audit["nominal"]["reason"] != first["reason"]
        or audit["nominal"]["max_pcm16_delta"] != delta
    ):
        raise ValueError("A03 ambiguous fixture no longer reproduced by nominal XYZ")
    if case == 1 and (not fixture["passed"] or fixture["frames"] != report["frames"]):
        raise ValueError("A03 fixture and arm completions differ")
    return dict(
        case=case,
        source=str(arm),
        matched_command_frames=prefix,
        first_pcm16_delta=delta,
        fixture_first_sha256=original_hash,
        classification_sensitive=fragile,
        fixture=fixture,
        arm=report,
        audio_audit=meta["audio_audit"],
        replay_max_error=meta["replay_max_error"],
    )


def compare_dimm(base, arm, case):
    """Compare the teacher only after a coupled arm trial. Measured states belong to separate solves."""
    from sensetwin.envs.sim2real_bench.multimodal.dimm_data import check_evidence

    folder = arm / "raw/O02"
    report = check_evidence(folder, read(folder / "result.json"))
    reference = base / "raw/O02/demos" / f"{case:04d}.npz"
    with (
        np.load(reference, allow_pickle=False) as fixture,
        np.load(folder / "arm.npz", allow_pickle=False) as coupled,
    ):
        if not np.array_equal(fixture["trace"], coupled["teacher_trace"]):
            raise ValueError("O02 teacher changed between fixture and arm pilots")
        physical = coupled["trace"]
        displacement = float(np.max(np.abs(fixture["trace"][:, 4:7] - physical[:, 4:7])))
        if not displacement > 0 or np.array_equal(fixture["trace"][:, 15:17], physical[:, 15:17]):
            raise ValueError("Expected independent contact-driven DIMM trajectory")
    return dict(
        reference_sha256=digest(reference),
        max_board_axis_difference_m=displacement,
        source=str(arm),
        max_score_extraction_error=max(report["reference_max_error_by_column"]),
        replay_max_error=report["replay_max_error"],
        ticks=report["ticks"],
        native_score=report["native_score"],
    )


def swipe_events(folder):
    """120 Hz post-integration samples. Jump to the first 30 Hz exposure at or after each event."""
    with (
        np.load(folder / "trace.npz", allow_pickle=False) as a,
        np.load(folder / "pad.npz", allow_pickle=False) as p,
    ):
        q = a["qpos"]
        grip = p["data"][:, :2]
    if len(q) != len(grip) or not np.isfinite(q).all() or not np.isfinite(grip).all():
        raise ValueError("Unmatched T05 controller samples")
    load = np.flatnonzero((grip > 0.05).all(1))
    head = np.flatnonzero(q[:, 15] > 1e-5)
    peak = int(q[:, 15].argmax())
    if not len(load) or not len(head) or not (load[0] < head[0] <= peak <= head[-1] < len(q) - 1):
        raise ValueError("Missing T05 grip or reader event")
    indices = dict(grip=load[0], enter=head[0], peak=peak, exit=head[-1] + 1)
    events = {}
    for key, index in indices.items():
        tick = int(index) + 1
        step = (tick + 3) // 4
        if step >= len(q) // 4:
            raise ValueError("T05 event falls outside complete windows")
        events[key] = dict(tick=tick, step=step)
    return events


def compare_swipe(base, trial, case):
    """Require the same reader, controller and scene, while keeping both independent scores."""
    from sensetwin.envs.sim2real_bench.multimodal.swipe_data import evidence

    original = base / "raw/T05/r000-touch"
    raw = trial / "raw/T05"
    variant = raw / "r000-touch"
    asset, score = evidence(raw, read(raw / "result.json"))
    if (
        case != 0
        or read(original / "world.json") != read(variant / "world.json")
        or digest(original / "trace.npz") == digest(variant / "trace.npz")
    ):
        raise ValueError("Expected the same T05 case and independent trajectories")
    with np.load(original / "pad.npz") as a, np.load(variant / "pad.npz") as b:
        for key in ("q0", "u0"):
            if not np.array_equal(a[key], b[key]):
                raise ValueError("Changed T05 initial state")
    return dict(
        source=str(trial),
        events=dict(original=swipe_events(original), g1=swipe_events(variant)),
        asset=asset,
        native_score=score,
        original_score=read(original / "metrics.json"),
        reference_sha256=digest(original / "trace.npz"),
    )


def compare_pdu(base, arm, case):
    """The v14 policy must independently close its feedback loop on both sets of forces."""
    from sensetwin.envs.sim2real_bench.multimodal.pdu_data import check_evidence

    folder = arm / "raw/T02"
    report = check_evidence(folder, read(folder / "result.json"))
    reference = base / "raw/T02/trajectory.npz"
    fixture = read(reference.with_name("metrics.json"))
    score = report["native_score"]
    if (
        case != 0
        or not fixture["passed"]
        or any(
            fixture[k] != score[k]
            for k in (
                "key",
                "port",
                "deck_deg",
                "bearing",
                "seed",
                "noise",
                "split",
                "mode",
                "half",
                "pad_mu",
                "delay_ms",
            )
        )
    ):
        raise ValueError("Expected identical scene and v14 configuration")
    with np.load(reference, allow_pickle=False) as a, np.load(folder / "arm.npz", allow_pickle=False) as v:
        if np.array_equal(a["sensor"], v["sensor"]) or np.array_equal(a["q"], v["q"]):
            raise ValueError("Expected independent PDU dynamics")
        # Phase indices denote 10 ms interval starts. A contact is observable after its solve.
        schedule = [
            (name, int(np.flatnonzero(v["phase"] == name.encode())[0]) * 20)
            for name in ("weigh", "probe", "release", "withdraw", "stable")
        ]
        schedule.insert(2, ("touch", int(np.flatnonzero(v["loads"][:, 2:].sum(1) > 0)[0]) + 1))
        events = [
            dict(name=name, tick=tick, step=int(np.searchsorted(v["ticks"][:-1], tick)))
            for name, tick in schedule
        ]
        if any(e["step"] >= len(v["ticks"]) - 1 for e in events):
            raise ValueError("T02 phase outside the observed time range")
    return dict(
        reference_sha256=digest(reference),
        source=str(arm),
        ticks=report["ticks"],
        replay_max_error=report["replay_max_error"],
        fixture=fixture,
        native_score=score,
        events=events,
    )


def compare_wipe(base, arm, case):
    """Match the V6 scene and reported split, keeping both feedback histories independent."""
    from sensetwin.envs.sim2real_bench.multimodal.wipe_data import check_evidence

    folder = arm / "raw/T03"
    report = check_evidence(folder, read(folder / "result.json"))
    reference = base / "raw/T03/trajectory.npz"
    fixture = read(reference.with_name("metrics.json"))
    score = report["native_score"]
    fields = (
        "key split seed tilt yaw mu soft_s delay_ms noise wipe_noise relief_mm stroke "
        "onset_s rise_s amplitude_mm surface condition mode prior path pitch_deg"
    ).split()
    if case != 0 or not fixture["passed"] or any(fixture[k] != score[k] for k in fields):
        raise ValueError("Expected matching T03 wipe-v6 scenes")
    with np.load(reference, allow_pickle=False) as a, np.load(folder / "arm.npz", allow_pickle=False) as v:
        if np.array_equal(a["obs"], v["obs"]) or np.array_equal(a["tool"], v["tool"]):
            raise ValueError("Expected independent T03 dynamics")
        i, j, k, l = v["bounds"].tolist()
        schedule = [
            ("probe1", report["events"][0]["frame"] + 1),
            ("probe2", report["events"][1]["frame"] + 1),
            ("out", i),
            ("clear", int(v["hits"][0].max()) + 1),
            ("back", k),
            ("event", round((score["start_s"] + score["onset_s"] - 2.77) * 1200)),
            ("lift", l + round(0.30 * 1200)),
        ]
        events = [
            dict(name=key, tick=tick, step=int(np.searchsorted(v["ticks"][:-1], tick)))
            for key, tick in schedule
        ]
        if any(e["step"] >= len(v["ticks"]) - 1 for e in events):
            raise ValueError("T03 event beyond observed trajectory")
    return dict(
        reference_sha256=digest(reference),
        source=str(arm),
        ticks=report["ticks"],
        replay_max_error=report["replay_max_error"],
        fixture=fixture,
        native_score=score,
        events=events,
        measured_score=report["measured_score"],
        saturated_ticks=report["saturated_ticks"],
        hits=report["hits"],
    )


def publish_review(output, bundle, clouds, tactile_audit=None):
    if tactile_audit is not None:
        audit = read(tactile_audit)
        hashes = {
            e["sha256"]
            for k, r in bundle["records"].items()
            if k != "T01-Windows"
            for e in r["episodes"].values()
            if e.get("loadable") and e.get("modality_requirement") != "geometry_only"
        }
        hashes.update(
            c["archive"]["sha256"] for v in bundle["stats"]["d04_control_pairs"] for c in bundle["cabinet"][v]
        )
        geometry = {
            e["sha256"] for r in bundle["records"].values() for e in r["episodes"].values()
            if e.get("loadable") and e.get("modality_requirement") == "geometry_only"
        }
        if set(audit.get("geometry_only", [])) != geometry:
            raise ValueError("Geometry-only audit exclusions do not match verified D-series files")
        if set(audit["records"]) != hashes:
            raise ValueError("Tactile audit must cover exactly the verified pilot archives")
        bundle["tactile_audit"] = audit
    publish(output / "summary.json", bundle)
    page = (Path(__file__).with_name("twin26_pilot.html")).read_text(encoding="utf8")
    payload = json.dumps({**bundle, "clouds": clouds}, ensure_ascii=False, allow_nan=False).replace(
        "<", r"\u003c"
    )
    dest = output / "index.html"
    stage = dest.with_suffix(".html.tmp")
    stage.write_text(page.replace("__RECORDS__", payload), encoding="utf8")
    stage.replace(dest)


def export(
    base,
    output,
    deep=False,
    attempts=(),
    chip_origin=None,
    cabinet_dir=None,
    chip_linux=None,
    cabinet_indexed=None,
    dimm_arm=None,
    pdu_arm=None,
    tactile_audit=None,
    swipe_pad=None,
    wipe_arm=None,
    workers=1,
    can_arm=None,
    bead_arm=None,
    driver_arm=None,
    press_arm=None,
    cell_arm=None,
    peg_arm=None,
    pour_arm=None,
):
    if output == base or output.is_relative_to(base / "raw"):
        raise ValueError("Choose a separate report directory")
    records, clouds = {}, {}
    paths = sorted((base / "progress").glob("*.json"))
    if workers < 1:
        raise ValueError("Specify at least one inspection worker")

    def add(path, result):
        print("Inspected", path.stem, flush=True)
        record, views = result
        records[path.stem] = record
        clouds.update(views)

    if workers == 1:
        for path in paths:
            add(path, inspect_case(base, path, output, deep))
    elif paths:
        # Workers only read existing archives and write disjoint case reports.
        # Keep output ordering deterministic even for large pilot shards.
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context

        with ProcessPoolExecutor(
            max_workers=min(workers, len(paths)), mp_context=get_context("spawn")
        ) as pool:
            futures = [pool.submit(inspect_case, base, p, output, deep) for p in paths]
            for path, future in zip(paths, futures):
                add(path, future.result())
    for task in all_tasks().values():
        if task.code not in records:
            records[task.code] = dict(
                code=task.code,
                task_id=task.task_id,
                version=task.version,
                case=0,
                stage="missing_raw",
                episodes={},
                scope=task.scope,
            )
    ok = [v for v in records.values() if v["stage"] == "pilot_readback"]
    fixture = [v for v in records.values() if v["stage"] == "fixture_readback"]
    kinematic = [v for v in records.values() if v["stage"] == "kinematic_readback"]
    tool = [v for v in records.values() if v["stage"] == "tool_readback"]
    process = [v for v in records.values() if v["stage"] == "process_readback"]
    diagnostic = {}
    if records["D04"]["stage"] == "incomplete" and records["D04"].get("expert", {}).get("passed"):
        diagnostic["original"] = diagnose(base, records["D04"], output, video=True)
    for folder in attempts:
        inspect_grip_attempt(folder, output, diagnostic, deep, clouds)
    stats = dict(
        whole_arm_shards=sum(len(v["episodes"]) for v in ok),
        fixture_tasks=len(set(v["code"] for v in fixture)),
        fixture_shards=sum(len(v["episodes"]) for v in fixture),
        fixture_frames=sum(e["frames"] for v in fixture for e in v["episodes"].values()),
        kinematic_tasks=len(set(v["code"] for v in kinematic)),
        kinematic_frames=sum(e["frames"] for v in kinematic for e in v["episodes"].values()),
        tool_tasks=len(set(v["code"] for v in tool)),
        tool_frames=sum(e["frames"] for v in tool for e in v["episodes"].values()),
        process_tasks=len(set(v["code"] for v in process)),
        process_frames=sum(e["frames"] for v in process for e in v["episodes"].values()),
        native_records=sum("native" in v for v in records.values()),
        native_tasks=len(set(v["code"] for v in records.values() if "native" in v)),
        tasks=len(all_tasks()),
        tasks_with_pilot=len(set(r["code"] for r in ok)),
        verified_shards=len(clouds),
        frames=sum(e["frames"] for r in ok for e in r["episodes"].values()),
        torch_readback=deep,
        task_lock=digest(LOCK),
        source=str(base),
    )
    stats["d04_control_pairs"] = [
        name
        for name, items in diagnostic.items()
        if len(items) == 2
        and all(row.get("stage") == "pilot_readback" and row.get("archive") for row in items)
    ]
    for code, tool, path, compare in (
        ("O02", "dimm", dimm_arm, compare_dimm),
        ("T02", "pdu", pdu_arm, compare_pdu),
        ("T03", "wipe", wipe_arm, compare_wipe),
    ):
        if path is None:
            continue
        arm = path.resolve(strict=True)
        extra, views = inspect_case(
            arm, arm / f"progress/{code}.json", output, deep, label=f"{code}-arm.json"
        )
        original = records[code]
        if (
            extra.get("arm_pilot") != "fr3-" + tool
            or extra["stage"] != "pilot_readback"
            or len(views) != 1
            or original["stage"] != "fixture_readback"
            or original["case"] != extra["case"]
            or original["version"] != extra["version"]
        ):
            raise ValueError(f"Expected matching {code} fixture and whole-arm pilots")
        stats[tool + "_arm"] = compare(base, arm, extra["case"])
        records[code + "-arm"] = extra
        clouds.update(views)
        stats["verified_shards"] = len(clouds)
    if press_arm is not None:
        arm = press_arm.resolve(strict=True)
        extra, views = inspect_case(arm, arm / "progress/A04.json", output, deep, label="A04-arm.json")
        original = records["A04"]
        if (
            extra.get("arm_pilot") != "panda-press"
            or extra["stage"] != "pilot_readback"
            or len(views) != 1
            or original["stage"] != "kinematic_readback"
            or original["version"] != extra["version"]
            or not original["case"] == extra["case"] == 0
        ):
            raise ValueError("Mismatched A04 arm and kinematic evidence")
        stats["press_arm"] = compare_press(base, arm)
        records["A04-arm"] = extra
        clouds.update(views)
        stats["verified_shards"] = len(clouds)
    if pour_arm is not None:
        arm = pour_arm.resolve(strict=True)
        extra, views = inspect_case(arm, arm / "progress/A01.json", output, deep, label="A01-arm.json")
        original = records["A01"]
        if (
            extra.get("arm_pilot") != "panda-pour"
            or extra["stage"] != "pilot_readback"
            or len(views) != 1
            or original["stage"] != "process_readback"
            or original["version"] != extra["version"]
            or not original["case"] == extra["case"] == 0
        ):
            raise ValueError("Mismatched A01 arm and process evidence")
        stats["pour_arm"] = compare_pour(base, arm)
        records["A01-arm"] = extra
        clouds.update(views)
        stats["verified_shards"] = len(clouds)
    if peg_arm is not None:
        arm = peg_arm.resolve(strict=True)
        extra, views = inspect_case(arm, arm / "progress/A05.json", output, deep, label="A05-arm.json")
        original = records["A05"]
        if (
            extra.get("arm_pilot") != "piper-peg"
            or extra["stage"] != "pilot_readback"
            or len(views) != 1
            or original["stage"] != "kinematic_readback"
            or original["version"] != extra["version"]
            or not original["case"] == extra["case"] == 0
        ):
            raise ValueError("Mismatched A05 arm and kinematic evidence")
        stats["peg_arm"] = compare_peg(base, arm)
        records["A05-arm"] = extra
        clouds.update(views)
        stats["verified_shards"] = len(clouds)
    if cell_arm is not None:
        arm = cell_arm.resolve(strict=True)
        extra, views = inspect_case(arm, arm / "progress/O05.json", output, deep, label="O05-arm.json")
        original = records["O05"]
        if (
            extra.get("arm_pilot") != "piper-cell"
            or extra["stage"] != "pilot_readback"
            or len(views) != 1
            or original["stage"] != "fixture_readback"
            or original["version"] != extra["version"]
            or not original["case"] == extra["case"] == 0
        ):
            raise ValueError("Mismatched O05 arm and fixture evidence")
        stats["cell_arm"] = compare_cell(base, arm)
        records["O05-arm"] = extra
        clouds.update(views)
        stats["verified_shards"] = len(clouds)
    if driver_arm is not None:
        arm = driver_arm.resolve(strict=True)
        extra, views = inspect_case(arm, arm / "progress/O01.json", output, deep, label="O01-arm.json")
        original = records["O01"]
        if (
            extra.get("arm_pilot") != "panda-driver"
            or extra["stage"] != "pilot_readback"
            or len(views) != 1
            or original["stage"] != "tool_readback"
            or original["version"] != extra["version"]
            or not original["case"] == extra["case"] == 0
        ):
            raise ValueError("Mismatched O01 arm and tool evidence")
        stats["driver_arm"] = compare_driver(base, arm)
        records["O01-arm"] = extra
        clouds.update(views)
        stats["verified_shards"] = len(clouds)
    if bead_arm is not None:
        arm = bead_arm.resolve(strict=True)
        extra, views = inspect_case(arm, arm / "progress/A02.json", output, deep, label="A02-arm.json")
        original = records["A02"]
        if (
            extra.get("arm_pilot") != "panda-bead"
            or extra["stage"] != "pilot_readback"
            or len(views) != 1
            or original["stage"] != "kinematic_readback"
            or original["version"] != extra["version"]
            or not original["case"] == extra["case"] == 0
        ):
            raise ValueError("Mismatched A02 arm and kinematic evidence")
        stats["bead_arm"] = compare_beads(base, arm)
        records["A02-arm"] = extra
        clouds.update(views)
        stats["verified_shards"] = len(clouds)
    if can_arm is not None:
        arm = can_arm.resolve(strict=True)
        stats["can_arm"] = {}
        for case, key in enumerate(("A03", "A03-1")):
            label = key + "-arm"
            extra, views = inspect_case(
                arm, arm / f"progress/{key}.json", output, deep, label=label + ".json"
            )
            original = records[key]
            if (
                extra.get("arm_pilot") != "panda-can"
                or extra["stage"] != "pilot_readback"
                or len(views) != 1
                or original["stage"] != ("expert_failed", "fixture_readback")[case]
                or original["version"] != extra["version"]
                or not original["case"] == extra["case"] == case
            ):
                raise ValueError("Mismatched A03 pilot pair")
            stats["can_arm"][key] = compare_cans(base, arm, case)
            records[label] = extra
            clouds.update(views)
        stats["verified_shards"] = len(clouds)
    if swipe_pad is not None:
        trial = swipe_pad.resolve(strict=True)
        extra, views = inspect_case(trial, trial / "progress/T05.json", output, deep, label="T05-pad.json")
        orig = records["T05"]
        if (
            orig.get("pad_pilot")
            or extra.get("pad_pilot") != "g1-face"
            or len(views) != 1
            or any(v["stage"] != "pilot_readback" or v["case"] != 0 for v in (orig, extra))
            or orig["version"] != extra["version"]
        ):
            raise ValueError("Expected the original T05 and separate G1 trial")
        stats["swipe_pad"] = compare_swipe(base, trial, extra["case"])
        records["T05-pad"] = extra
        clouds.update(views)
        stats["verified_shards"] = len(clouds)
    guest = records["T01"].get("expert", {}).get("physics_runtime_sha256")
    if guest:
        stats["emulated_pickup"] = dict(code="T01", receipt_sha256=guest)
    if chip_linux:
        chip_linux = chip_linux.resolve(strict=True)
        failed, _ = inspect_case(
            chip_linux, chip_linux / "progress/T01.json", output, deep, label="T01-Linux.json"
        )
        if (
            not guest
            or failed["case"] != records["T01"]["case"]
            or failed["stage"] != "expert_incomplete"
            or "assert_array_equal" not in failed.get("error", "")
            or failed["episodes"]
        ):
            raise ValueError("Expected the recorded native Linux prefix failure")
        records["T01-Linux"] = failed
        stats["linux_attempt"] = str(chip_linux)
    if chip_origin:
        chip_origin = chip_origin.resolve(strict=True)
        if chip_origin == base:
            raise ValueError("Use an independent producer for cross-platform review")
        chip, views = inspect_case(
            chip_origin, chip_origin / "progress/T01.json", output, deep, label="T01-Windows.json"
        )
        if (
            chip["stage"] != "pilot_readback"
            or chip["case"] != records["T01"]["case"]
            or any(e["render"].get("physics_platform") != "Windows" for e in chip["episodes"].values())
        ):
            raise ValueError("Expected an independent Windows T01 pickup")
        if guest:
            stats["emulated_pickup"].update(compare_pickups(base, chip_origin))
            if deep:
                file = Path("shards/T01-case000.h5")
                stats["emulated_pickup"]["equal_shard_datasets"] = compare_chip_shards(
                    base / file, chip_origin / file
                )
        records["T01-Windows"] = chip
        clouds.update(views)
        stats["windows_capture"] = dict(
            code="T01",
            trajectories=len(views),
            frames=sum(e["frames"] for e in chip["episodes"].values()),
            source=str(chip_origin),
        )
    if cabinet_indexed is not None:
        cabinet_indexed = cabinet_indexed.resolve()
        if (
            cabinet_dir is None
            or cabinet_indexed in (base, cabinet_dir.resolve())
            or cabinet_indexed.is_relative_to(base / "raw")
            or cabinet_indexed.is_relative_to(output)
        ):
            raise ValueError("Use a dedicated D04 indexed optics directory beside the diagnostics")
    if cabinet_dir is not None:
        cache = cabinet_dir.resolve()
        if cache == base or cache.is_relative_to(base / "raw") or cache.is_relative_to(output):
            raise ValueError("Keep D04 diagnostic files separate from raw evidence and portable review")
        inspect_cabinet(
            base, output, cache, records["D04"], diagnostic.get("original"), clouds, cabinet_indexed
        )
        if cabinet_indexed is not None:
            stats["cabinet_paired_optical_steps"] = sum(
                row["partial"]["indexed_optics"]["paired_steps"] for row in diagnostic["original"]
            )
        stats["cabinet_diagnostic_frames"] = sum(row["partial"]["frames"] for row in diagnostic["original"])
    unique = {r["code"] for r in records.values() if r["stage"] == "pilot_readback"}
    if stats["d04_control_pairs"]:
        unique.add("D04")
    stats["whole_arm_codes"] = sorted(unique)
    bundle = dict(stats=stats, records=records, cabinet=diagnostic)
    publish_review(output, bundle, clouds, tactile_audit)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deep", action="store_true", help="Recheck every episode using the dataset loader")
    parser.add_argument(
        "--attempt",
        type=Path,
        action="append",
        default=[],
        help="D04 grip experiment directory (" + ", ".join(GRIP_VARIANTS) + ")",
    )
    parser.add_argument(
        "--chip-linux", type=Path, help="Retain the native Linux T01 assertion alongside a guest run"
    )
    parser.add_argument("--chip-origin", type=Path, help="Separate pilot from an exact T01 Windows pickup")
    parser.add_argument(
        "--cabinet-dir", type=Path, help="Separate diagnostic archive for original D04 optical failures"
    )
    parser.add_argument(
        "--cabinet-indexed",
        type=Path,
        help="Store recoverable D04 optical images with their original step numbers, for diagnostics only",
    )
    parser.add_argument(
        "--dimm-arm", type=Path, help="Separate O02 arm pilot with identical teacher and task scorer"
    )
    parser.add_argument("--pdu-arm", type=Path, help="Separate T02 development case with closed-loop FR3")
    parser.add_argument("--tactile-audit", type=Path, help="Match per-pad optical coverage by HDF5 SHA256")
    parser.add_argument(
        "--can-arm", type=Path, help="Pair A03 Panda cases 0 and 1 with both original judgments"
    )
    parser.add_argument("--wipe-arm", type=Path, help="Separate T03 rapid case with closed-loop FR3")
    parser.add_argument("--swipe-pad", type=Path, help="Separate T05 G1 surface trial")
    parser.add_argument(
        "--workers", type=int, default=1, help="Processes for independent readback of existing archives"
    )
    parser.add_argument("--bead-arm", type=Path, help="Pair A02 Panda dosing with the original rigid grasp")
    parser.add_argument("--press-arm", type=Path, help="Pair A04 Panda pressing with the original listener")
    parser.add_argument("--pour-arm", type=Path, help="Compare A01 measured pitch and process runs")
    parser.add_argument("--peg-arm", type=Path, help="Compare A05 dual PiPER and kinematic runs")
    parser.add_argument("--cell-arm", type=Path, help="Compare O05 PiPER with its original fixture")
    parser.add_argument("--driver-arm", type=Path, help="Compare O01 Panda with the original tool")
    args = parser.parse_args()
    export(
        args.base.resolve(strict=True),
        args.output.resolve(),
        args.deep,
        args.attempt,
        args.chip_origin,
        args.cabinet_dir,
        args.chip_linux,
        args.cabinet_indexed,
        args.dimm_arm,
        args.pdu_arm,
        args.tactile_audit,
        args.swipe_pad,
        args.wipe_arm,
        args.workers,
        args.can_arm,
        args.bead_arm,
        args.driver_arm,
        args.press_arm,
        args.cell_arm,
        args.peg_arm,
        args.pour_arm,
    )
