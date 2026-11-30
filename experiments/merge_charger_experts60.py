"""Audit and merge the two ChargerSocket expert HDF5 shards without modifying them."""
import argparse
from itertools import groupby
import hashlib
import json
from pathlib import Path
import re

import h5py
import numpy as np
import yaml


SHARDS = (("charger-siglip2", 10, 10093), ("charger-experts-50", 50, 50605))
CAMERAS = ["scene", "wrist"]
MODEL = "vit_base_patch16_siglip_224.v2_webli"


def read_json(path):
    return json.loads(path.read_text())


def audit(root):
    cache = read_json(root / "runs/charger-siglip2-umi/cache/cache.json")
    assert cache["feature_dim"] == 12288 and cache.get("feature_variants", 1) == 1
    assert cache["frozen_hash_unchanged"] and len(cache["encoder_sha256"]) == 64
    assert cache["image_mean"] == cache["image_std"] == [0.5] * 3
    assert cache["input_size"] == [224, 224] and len(cache["episodes"]) == 50
    signature = cache["signature"]
    assert signature["vision_model"] == MODEL and signature["cameras"] == CAMERAS
    episodes, manifests, seeds, layouts = [], [], set(), set()
    signs, timestep_error = set(), 0.0
    intermediate_grip_frames = 0
    for run_name, count, frames in SHARDS:
        run = root / "runs" / run_name
        source = run / "dataset/franka_panda.h5"
        with h5py.File(source, "r") as store:
            manifest = json.loads(store.attrs["manifest"])
            manifests.append(manifest)
            assert manifest["fps"] == 30 and manifest["chunk_size"] == 1
            assert manifest["num_episodes"] == count and manifest["num_frames"] == frames
            assert manifest["space"] == "joint" and manifest["representation"] == "absolute"
            assert manifest["action"]["dimension"] == 8
            assert manifest["source"]["controller"] == "charger_insertion"
            spec = manifest["source"]["spec"]
            assert spec["action"]["open_value"] == 1 and spec["action"]["closed_value"] == -1
            assert spec["metadata"]["scenery"] == "indoor-office"
            assert set(manifest["videos"]) == set(CAMERAS)
            blocks = {block["name"]: block for block in manifest["state"]["blocks"]}
            absolute = blocks["arm.joints"]
            state_cols = [
                col for name in ("joint_pos_rel", "joint_vel_rel", "gripper_joint_pos")
                for block in [blocks["policy." + name]]
                for col in range(block["offset"], block["offset"] + block["width"])
            ]
            assert absolute["offset"] == 0 and absolute["width"] == 7
            assert state_cols == cache["state_columns"] and len(state_cols) == 16
            names = sorted(name for name in store if re.fullmatch(r"episode_\d{4}", name))
            assert len(names) == count
            originals = manifest["source"]["merged_sources"]
            assert len(originals) == count
            if count == 50:
                stamp = source.stat()
                assert signature["source"] == str(source)
                assert signature["size"] == stamp.st_size and signature["mtime_ns"] == stamp.st_mtime_ns
            shard_frames = 0
            for index, (name, original) in enumerate(zip(names, originals, strict=True)):
                group = store[name]
                meta = json.loads(group.attrs["meta"])
                assert meta["success"] and meta["seed"] not in seeds and meta["index"] == index
                seeds.add(meta["seed"])
                attempt = run / "attempts" / Path(original).parts[Path(original).parts.index("attempts") + 1]
                accepted = read_json(attempt / "acceptance.json")
                assert accepted["accepted"] and accepted["seed"] == meta["seed"]
                assert read_json(attempt / "collect-result.json")["returncode"] == 0
                task_path = attempt / "task.yml"
                task = yaml.safe_load(task_path.read_text())
                # Task files can contain a unique seed in addition to the layout.
                layouts.add(hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest())
                length = meta["length"]
                shard_frames += length
                action = group["action"][:]
                state = group["observation.state"][:]
                timestamps = group["timestamp"][:]
                assert action.shape == (length, 8) and state.shape == (length, manifest["state"]["dimension"])
                assert np.isfinite(action).all() and np.isfinite(state[:, :25]).all()
                signs.update(map(float, np.unique(action[:, -1])))
                intermediate_grip_frames += int(np.count_nonzero(np.abs(action[:, -1]) < 1))
                assert len(timestamps) == length and np.all(np.diff(timestamps) > 0)
                timestep_error = max(timestep_error, float(np.max(np.abs(np.diff(timestamps) - 1 / 30))))
                assert np.allclose(state[:, :7] - state[:, 9:16],
                                   (state[0, :7] - state[0, 9:16])[None], atol=2e-5)
                for camera in CAMERAS:
                    image = group["observation.images." + camera]
                    assert image.shape == (length, 240, 320, 3) and image.dtype == np.uint8
                entry = dict(source=str(source), original=original, group=name, seed=meta["seed"],
                             frames=length, task=str(task_path), cache=None)
                if count == 50:
                    row = cache["episodes"][index]
                    assert (row["name"], row["seed"], row["length"]) == (name, meta["seed"], length)
                    marker = read_json(Path(row["feature_path"]).with_name(name + ".json"))
                    assert marker["length"] == length and marker["encoder_sha256"] == cache["encoder_sha256"]
                    with np.load(row["vectors_path"]) as vectors:
                        for key, expected in (("state", state[:, state_cols]), ("action", action),
                                              ("timestamp", timestamps)):
                            assert np.array_equal(vectors[key], expected), (name, key)
                    features = np.load(row["feature_path"], mmap_mode="r")
                    assert features.shape == (length, 2, 12288) and features.dtype == np.float32
                    for start in range(0, length, 128):
                        assert np.isfinite(features[start:start + 128]).all(), name
                    entry["cache"] = row
                episodes.append(entry)
            assert shard_frames == frames
    first, second = manifests
    for key in ("action", "state", "robot", "videos", "tasks"):
        assert first[key] == second[key], key
    for key in ("spec_hash", "geometry_hash", "task_id", "observation_groups"):
        assert first["source"][key] == second["source"][key], key
    assert min(signs) == -1.0 and max(signs) == 1.0
    report = dict(episodes=episodes, total_frames=sum(ep["frames"] for ep in episodes),
                  frozen_encoder_sha256=cache["encoder_sha256"], cached_episodes=50,
                  distinct_task_files=len(layouts), timestamp_max_error_s=timestep_error,
                  intermediate_grip_frames=intermediate_grip_frames, validation_episodes=0)
    return report, first


def merge(report, manifest, destination):
    assert not destination.exists(), destination
    pending = destination.with_name(destination.name + ".partial")
    with h5py.File(pending, "x") as output:
        episodes = report["episodes"]
        for _, run_episodes in groupby(episodes, key=lambda ep: ep["source"]):
            run_episodes = list(run_episodes)
            with h5py.File(run_episodes[0]["source"]) as source:
                for entry in run_episodes:
                    index = len(output)
                    name = f"episode_{index:04d}"
                    source.copy(entry["group"], output, name=name)
                    metadata = json.loads(output[name].attrs["meta"])
                    output[name].attrs["meta"] = json.dumps({**metadata, "index": index})
                    print(f"Copied {name}, seed {entry['seed']}", flush=True)
        manifest.update(num_episodes=len(episodes), num_frames=report["total_frames"])
        manifest["source"] = {**manifest["source"], "merged_sources": [ep["original"] for ep in episodes]}
        encoded = json.dumps(manifest, sort_keys=True)
        output.attrs["manifest"] = encoded
        output.create_group("meta").attrs["manifest"] = encoded
    pending.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    report, manifest = audit(root)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "audit.json").write_text(json.dumps(report, indent=2))
    print({key: value for key, value in report.items() if key != "episodes"}, flush=True)
    if not args.audit_only:
        dataset = args.output / "dataset"
        dataset.mkdir(exist_ok=True)
        merge(report, manifest, dataset / "franka_panda.h5")


if __name__ == "__main__":
    main()

