"""Build the current whole-arm review index from verified pilots without collecting anything."""

import argparse
import json
from uuid import uuid4
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sensetwin.envs.sim2real_bench import all_tasks
from sensetwin.envs.sim2real_bench.current import LOCK, digest, read
from sensetwin.envs.sim2real_bench.multimodal.arm_pilots import PILOTS
from sensetwin.envs.sim2real_bench.multimodal.pipeline import publish

LIMITED = {"O03": "calibration_only", "O04": "replay_only"}


def selections(code):
    """Preserve both accepted A03 cases and every multi-episode task."""
    if code in LIMITED:
        return []
    if code == "D04":
        return ["D04-glide96"]
    if code == "T05":
        return ["T05-pad"]
    if code == "A03":
        return ["A03-arm", "A03-1-arm"]
    return [code + "-arm" if code in PILOTS else code]


def under(root, relative):
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Path outside pilot tree")
    return path


def check_episode(row, code, version, case, lock):
    src = row["source"]
    shape = row["shape"]
    pads = len(row["contacts"])
    geometry = row.get("modality_requirement") == "geometry_only"
    if geometry:
        if (
            not code.startswith("D") or pads or row["audio"] is not None
            or set(shape) != {"state", "actions", "pointcloud"}
            or len(row["cameras"]) != (3 if shape["state"] == [14] else 2)
            or row["preview"].get("gain") is not None
        ):
            raise ValueError("Unexpected 3D profile for " + code)
    elif (
        pads not in (2, 4) or not any(row["contacts"].values())
        or len(row["cameras"]) != 1 + pads // 2
        or shape["tactile"] != [pads, 3, 224, 224] or shape["audio_mel"] != [1, 64, 16]
    ):
        raise ValueError(f"Invalid whole-arm record for {code}")
    if (
        row["code"] != code
        or src["code"] != code
        or src["task_version"] != version
        or src["case"] != case
        or src["lock_sha256"] != lock
        or not row["loadable"]
        or row["training_admitted"] is not False
        or row["preview"]["source_sha256"] != row["sha256"]
        or shape["state"] not in ([8], [14])
        or shape["actions"] != [8, *shape["state"]]
        or shape["pointcloud"] != [2048, 6]
    ):
        raise ValueError(f"Invalid whole-arm record for {code}")


def build(review, root, *, geometry_only=False):
    review = review.resolve(strict=True)
    root = root.resolve(strict=True)
    doc = read(review / "summary.json")
    records = doc["records"]
    current_cabinet = any(
        r.get("modality_requirement") == "geometry_only" for r in records["D04"]["episodes"].values()
    )
    if not doc["stats"]["torch_readback"] or (
        not current_cabinet and doc["stats"]["d04_control_pairs"] != ["glide96"]
    ):
        raise ValueError("Expected deep inspection including a complete D04 pair")
    tactile = {} if geometry_only else doc["tactile_audit"]["records"]
    audio = {} if geometry_only else read(review / "diagnostics/audio.json")["records"]
    points = read(review / "diagnostics/all-points.json")["shards"]
    lock = digest(LOCK)
    result = {}
    seen = set()
    for task in all_tasks().values():
        code = task.code
        if geometry_only and task.track != "geometric":
            continue
        original = records[code]
        if original["version"] != task.version or original["task_id"] != task.task_id:
            raise ValueError("Stale pilot version for " + code)
        item = dict(
            task_id=task.task_id,
            version=task.version,
            original_stage=original["stage"],
            review=sorted(k for k, v in records.items() if v["code"] == code),
            trajectories=[],
        )
        result[code] = item
        if code in LIMITED:
            if original["stage"] != LIMITED[code] or original["episodes"]:
                raise ValueError("Invalid restricted task " + code)
            item["status"] = LIMITED[code]
            continue
        item["status"] = "pilot_readback"
        cabinet_trial = code == "D04" and not current_cabinet
        for key in ([code] if code == "D04" and current_cabinet else selections(code)):
            prefix = "attempts/glide96/" if cabinet_trial else ""
            log = prefix + "progress/" + ("D04" if code == "D04" else key) + ".json"
            r = read(under(review, log))
            if not cabinet_trial and r != records[key]:
                raise ValueError("Stale progress for " + key)
            pilot = r.get("arm_pilot")
            case = 1 if key == "A03-1-arm" else 0
            if (
                r["stage"] != "pilot_readback"
                or r["code"] != code
                or r["case"] != case
                or r["expert"]["passed"] is not True
                or r["version"] != task.version
                or r["training_admitted"] is not False
                or pilot != PILOTS.get(code)
                or r["expert"].get("controller_pilot") != ("glide96" if cabinet_trial else None)
                or r.get("pad_pilot") != ("g1-face" if code == "T05" else None)
                or len(r["episodes"]) != (2 if code in ("D01", "D03", "D04") else 1)
            ):
                raise ValueError("Missing or mixed pilot for " + key)
            for name, row in r["episodes"].items():
                check_episode(row, code, task.version, case, lock)
                sha = row["sha256"]
                geometry = row.get("modality_requirement") == "geometry_only"
                if geometry_only and not geometry:
                    raise ValueError("Expected geometry-only collection for " + code)
                filename = f"{code}-{name}.h5"
                if geometry:
                    candidates = [p for p, info in points.items() if info["sha256"] == sha and p.endswith("/" + filename)]
                    if len(candidates) != 1 or sha in tactile or sha in audio:
                        raise ValueError("Expected one matching geometry audit for " + filename)
                    folder = candidates[0].rsplit("/", 1)[0]
                    optics = {}
                else:
                    pad, wave = tactile[sha], audio[sha]
                    folder, optics = pad["folder"], pad["pads"]
                    if (
                        pad["task"] != code or pad["episode"] != name or wave["code"] != code
                        or not row["frames"] == pad["frames"] == wave["steps"]
                        or len(wave["pcm_checks"]) != 3
                        or wave.get("native_delivery", {}).get("late_decisions", 0)
                        or {k: v["response_frames"] for k, v in optics.items()} != row["contacts"]
                    ):
                        raise ValueError("Invalid pad or audio evidence for " + filename)
                rel = f"{folder}/shards/{filename}"
                pc = points[folder + "/" + filename]
                video = prefix + "previews/" + row["preview"]["mp4"]
                poster = prefix + "previews/" + row["preview"]["png"]
                if (
                    sha in seen
                    or not sha == pc["sha256"] == digest(under(root, rel))
                    or digest(under(review, video)) != row["preview"]["mp4_sha256"]
                    or digest(under(review, poster)) != row["preview"]["png_sha256"]
                    or row["frames"] != pc["frames"]
                    or pc["points"] != 2048 * row["frames"]
                ):
                    raise ValueError("Invalid evidence for " + rel)
                extra = {}
                if geometry:
                    import h5py

                    with h5py.File(under(root, rel), "r") as f:
                        extra = dict(
                            modality_requirement="geometry_only",
                            instruction=json.loads(f["episode_0000"].attrs["meta"])["instruction"],
                        )
                seen.add(sha)
                item["trajectories"].append(
                    dict(
                        record=key,
                        episode=name,
                        case=case,
                        sha256=sha,
                        hdf5=rel,
                        preview=video,
                        poster=poster,
                        progress=log,
                        frames=row["frames"],
                        shape=row["shape"],
                        cameras=list(row["cameras"]),
                        audio=row["audio"],
                        optics=optics,
                        **extra,
                        excluded_contacts=row["excluded"],
                        arm_pilot=pilot,
                        pad_pilot=r.get("pad_pilot"),
                        controller_pilot=r["expert"].get("controller_pilot"),
                    )
                )
    total = sum(t["frames"] for item in result.values() for t in item["trajectories"])
    return dict(
        schema="twin26.pilot.index.v1",
        training_admitted=False,
        lock_sha256=lock,
        summary_sha256=digest(review / "summary.json"),
        tasks=result,
        archives=len(seen),
        frames=total,
        points=2048 * total,
        whole_arm_tasks=sum(bool(v["trajectories"]) for v in result.values()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument(
        "--root", type=Path, required=True, help="Parent directory of the collection directories"
    )
    parser.add_argument("--geometry-only", action="store_true", help="Review only D01-D08 using the all-scope projection audit")
    args = parser.parse_args()
    index = build(args.review, args.root, geometry_only=args.geometry_only)
    publish(args.review / "pilot-index.json", index)
    page = Path(__file__).with_name("twin26_current.html").read_text(encoding="utf8")
    payload = json.dumps(index, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    target = args.review / "current.html"
    tmp = target.with_suffix("." + uuid4().hex + ".tmp")
    tmp.write_text(page.replace("__INDEX__", payload), encoding="utf8")
    tmp.replace(target)
    print(index["whole_arm_tasks"], "tasks", index["archives"], "archives", index["frames"], "frames")


if __name__ == "__main__":
    main()
