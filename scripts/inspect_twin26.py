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
        if meta.get("space") != pilot_layout(resolve_task(code))[0]:
            raise ValueError("Incorrect state or command space")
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
        names = FLOW_CAMS if code == "A01" else CAMS[int(resolve_task(code).embodiment == "piper_neote")]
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
        if code == "O01":
            expected_space = "tool_readback"
        elif code == "A01":
            expected_space = "process_readback"
        names = {name for name, _, _ in episodes(raw, code, record["case"])}
        if (
            not clouds
            or len(clouds) != len(record["episodes"])
            or record["stage"] != expected_space
            or set(record["episodes"]) != names
        ):
            raise ValueError("Incomplete or mislabeled pilot group")
    if code in NATIVE_ONLY and record["stage"] in (
        "expert_failed",
        "raw_only",
        "kinematic_readback",
        "fixture_readback",
        "tool_readback",
        "process_readback",
    ):
        record["native"] = export_native(raw, record, output)
    publish(output / "progress" / (label or progress.name), record)
    return record, clouds


def inspect_cabinet(base, output, cache, record, diagnostic, clouds):
    from sensetwin.envs.sim2real_bench.multimodal.cabinet_data import cabinet_archive

    if not diagnostic or set(record["episodes"]) != {row["name"] for row in diagnostic}:
        raise ValueError("D04 score and episode set differ")
    for row in diagnostic:
        folder = base / record["raw"] / "D04" / row["name"]
        status = cabinet_archive(folder, record, cache)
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
            src = cache / "previews" / preview[ext]
            dest = output / "previews" / src.name
            dest.parent.mkdir(exist_ok=True, parents=True)
            if not dest.is_file() or digest(dest) != preview[ext + "_sha256"]:
                shutil.copy2(src, dest)
            if digest(dest) != preview[ext + "_sha256"]:
                raise ValueError("Corrupt D04 diagnostic preview")
        row["partial"] = status


def inspect_grip_attempt(folder, output, diagnostic, deep):
    """Inspect one separately identified controller run, without changing main pilot counts."""
    folder = folder.resolve(strict=True)
    key = folder.name
    if key not in GRIP_VARIANTS or key in diagnostic:
        raise ValueError("Unexpected grip attempt")
    trial, _ = inspect_case(folder, folder / "progress/D04.json", output / "attempts" / key, deep)
    if trial["expert"].get("controller_pilot") != key:
        raise ValueError("Mislabeled grip attempt")
    diagnostic[key] = diagnose(folder, trial, output)
    for row in diagnostic[key]:
        row["stage"] = trial["stage"]
        row["error"] = trial["episodes"].get(row["name"], {}).get("error")
        row["record"] = f"attempts/{key}/progress/D04.json"


def publish_review(output, bundle, clouds):
    publish(output / "summary.json", bundle)
    page = (Path(__file__).with_name("twin26_pilot.html")).read_text(encoding="utf8")
    payload = json.dumps({**bundle, "clouds": clouds}, ensure_ascii=False, allow_nan=False).replace(
        "<", r"\u003c"
    )
    dest = output / "index.html"
    stage = dest.with_suffix(".html.tmp")
    stage.write_text(page.replace("__RECORDS__", payload), encoding="utf8")
    stage.replace(dest)


def export(base, output, deep=False, attempts=(), chip_origin=None, cabinet_dir=None):
    if output == base or output.is_relative_to(base / "raw"):
        raise ValueError("Choose a separate report directory")
    records, clouds = {}, {}
    for path in sorted((base / "progress").glob("*.json")):
        print("Inspect", path.stem, flush=True)
        record, views = inspect_case(base, path, output, deep)
        records[path.stem] = record
        clouds.update(views)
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
        inspect_grip_attempt(folder, output, diagnostic, deep)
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
        records["T01-Windows"] = chip
        clouds.update(views)
        stats["windows_capture"] = dict(
            code="T01",
            trajectories=len(views),
            frames=sum(e["frames"] for e in chip["episodes"].values()),
            source=str(chip_origin),
        )
    if cabinet_dir is not None:
        cache = cabinet_dir.resolve()
        if cache == base or cache.is_relative_to(base / "raw") or cache.is_relative_to(output):
            raise ValueError("Keep D04 diagnostic files separate from raw evidence and portable review")
        inspect_cabinet(base, output, cache, records["D04"], diagnostic.get("original"), clouds)
        stats["cabinet_diagnostic_frames"] = sum(row["partial"]["frames"] for row in diagnostic["original"])
    bundle = dict(stats=stats, records=records, cabinet=diagnostic)
    publish_review(output, bundle, clouds)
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
    parser.add_argument("--chip-origin", type=Path, help="Separate pilot from an exact T01 Windows pickup")
    parser.add_argument(
        "--cabinet-dir", type=Path, help="Separate diagnostic archive for original D04 optical failures"
    )
    args = parser.parse_args()
    export(
        args.base.resolve(strict=True),
        args.output.resolve(),
        args.deep,
        args.attempt,
        args.chip_origin,
        args.cabinet_dir,
    )
