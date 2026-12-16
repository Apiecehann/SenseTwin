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
from sensetwin.envs.sim2real_bench.multimodal.pipeline import publish, validate_record


def verify_episode(base, record, name, report, output, deep):
    from sensetwin.envs.sim2real_bench.multimodal.archive import readback
    from sensetwin.envs.sim2real_bench.multimodal.geometry import require_lab, CAMS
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
            Path(rel).name == filename and row["sha256"] == sha for rel, row in record["inventory"].items()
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
        ep = hf["episode_0000"]
        sensors = ep["observation.sensors"]
        names = CAMS[int(resolve_task(code).embodiment == "piper_neote")]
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


def inspect_case(base, progress, output, deep):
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
    if record["stage"] == "pilot_readback" and (not clouds or len(clouds) != len(record["episodes"])):
        raise ValueError("Incomplete pilot group")
    publish(output / "progress" / progress.name, record)
    return record, clouds


def export(base, output, deep=False):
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
    stats = dict(
        tasks=len(all_tasks()),
        tasks_with_pilot=len(set(r["code"] for r in ok)),
        verified_shards=len(clouds),
        frames=sum(e["frames"] for r in ok for e in r["episodes"].values()),
        torch_readback=deep,
        task_lock=digest(LOCK),
        source=str(base),
    )
    bundle = dict(stats=stats, records=records)
    publish(output / "summary.json", bundle)
    page = (Path(__file__).with_name("twin26_pilot.html")).read_text(encoding="utf8")
    payload = json.dumps({**bundle, "clouds": clouds}, ensure_ascii=False, allow_nan=False).replace(
        "<", r"\u003c"
    )
    dest = output / "index.html"
    stage = dest.with_suffix(".html.tmp")
    stage.write_text(page.replace("__RECORDS__", payload), encoding="utf8")
    stage.replace(dest)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deep", action="store_true", help="Recheck every episode using the dataset loader")
    args = parser.parse_args()
    export(args.base.resolve(strict=True), args.output.resolve(), args.deep)
