"""Independently check every fused workspace point against its archived camera pixel."""

import argparse
from pathlib import Path
import sys
import json

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sensetwin.envs.sim2real_bench.current import digest, read
from sensetwin.envs.sim2real_bench.multimodal.geometry import CAMS, FLOW_CAMS
from sensetwin.envs.sim2real_bench.multimodal.pipeline import publish


def verify_pixels(ids, cloud, rgb, depth, intrinsics, poses):
    """Read only stored pixel identities. Do not call the point sampler or renderer."""
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids >= depth.size)
        or len(np.unique(ids)) != len(ids)
        or cloud.shape != (len(ids), 6)
        or not np.isfinite(cloud).all()
    ):
        raise ValueError("Invalid source pixels or point cloud")
    view, y, x = np.unravel_index(ids, depth.shape)
    z = depth[view, y, x].astype(np.float64) / 1000
    if (z <= 0).any():
        raise ValueError("Invalid depth at source pixel")
    k = intrinsics[view]
    cam = np.stack(
        ((x - k[:, 0, 2]) * z / k[:, 0, 0], (k[:, 1, 2] - y) * z / k[:, 1, 1], -z, np.ones_like(z)), axis=1
    )
    world = (poses[view].astype(np.float64) @ cam[:, :, None])[:, :3, 0]
    err = float(np.max(np.abs(world - cloud[:, :3])))
    if not np.isfinite(err) or err > 1e-6:
        raise ValueError("Fused point does not match source depth or camera calibration")
    if not np.allclose(rgb[view, y, x] / 255.0, cloud[:, 3:], atol=1e-7, rtol=0):
        raise ValueError("Fused colour does not match source RGB")
    return err


def depth_stats(depth):
    """Screen full images for blind areas that can disappear during point sampling.

    The 30 mm band is a diagnostic across different grippers. A near field hit
    alone does not establish an obstruction, unlike an identified rigid mount.
    """
    persistent = np.ones(depth.shape[1:], bool)
    invalid = persistent.copy()
    nearest = 65536
    near_pixels = blank = frames = 0
    for start in range(0, len(depth), 32):
        batch = depth[start : start + 32]
        valid = batch > 0
        if not valid.any((1, 2)).all():
            raise ValueError("Empty depth frame")
        nearest = min(nearest, int(batch.min(where=valid, initial=65535)))
        near = (batch < 30) & valid
        persistent &= near.all(0)
        invalid &= ~valid.any(0)
        near_pixels += int(near.sum())
        blank += int((~valid).sum())
        frames += int(near.any((1, 2)).sum())
    if not len(depth):
        raise ValueError("Empty depth sequence")
    return dict(
        min_valid_mm=nearest,
        under_30mm_pixels=near_pixels,
        frames_with_near=frames,
        fixed_near_pixels=int(persistent.sum()),
        fixed_invalid_pixels=int(invalid.sum()),
        invalid_pixels=blank,
        total_pixels=int(depth.size),
    )


def check(path, report):
    sha = digest(path)
    if not report["loadable"] or report["training_admitted"] or sha != report["sha256"]:
        raise ValueError("Expected an intact, isolated pilot shard")
    with h5py.File(path, "r") as f:
        meta = json.loads(f.attrs["manifest"])
        if meta["source"] != report["source"] or meta["sim2real_contract"]["collection_split"] != "pilot":
            raise ValueError("Unexpected source")
        ep = f["episode_0000"]
        s = ep["observation.sensors"]
        cameras = FLOW_CAMS if meta["space"] == "flow_process" else CAMS[int(len(report["cameras"]) == 3)]
        if set(cameras) != set(report["cameras"]):
            raise ValueError("Unexpected camera configuration")
        depths = [s["depth:" + name] for name in cameras]
        rgb = [ep["observation.images." + name] for name in cameras]
        dep = [d["values"] for d in depths]
        k = np.stack([d["K"][:] for d in depths]).astype(np.float64)
        pose = np.stack([d["camera_to_world_m"][:] for d in depths], axis=1)
        n = len(ep["timestamp"])
        cloud = s["pointcloud_fused:workspace"]
        values = cloud["values"]
        src = cloud["source_pixel"]
        if (
            n != report["frames"]
            or n == 0
            or values.shape != (n, 2048, 6)
            or src.shape != (n, 2048)
            or any(
                d.attrs["depth_kind"] != "optical_axis_z"
                or d.attrs["units"] != "mm"
                or d.attrs["pose"] != "OpenGL_camera_to_world_m"
                for d in depths
            )
        ):
            raise ValueError("Unexpected camera or cloud layout")
        raster = {name: depth_stats(depth) for name, depth in zip(cameras, dep)}
        worst = 0.0
        for i in range(n):
            err = verify_pixels(
                src[i], values[i], np.stack([a[i] for a in rgb]), np.stack([d[i] for d in dep]), k, pose[i]
            )
            worst = max(worst, err)
    return dict(sha256=sha, frames=n, points=n * 2048, max_axis_error_m=worst, cameras=raster)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--scope",
        choices=("whole-arm", "other", "all"),
        default="whole-arm",
        help="Include fixture, kinematic, tool and flow records with other or all",
    )
    args = parser.parse_args()
    if args.output.suffix != ".json" or any(
        args.output.resolve().is_relative_to(p.resolve()) for p in args.folders
    ):
        parser.error("Save the JSON result outside the source runs")
    result = {}
    for folder in args.folders:
        for path in sorted((folder / "progress").glob("*.json")):
            record = read(path)
            whole = record.get("stage") == "pilot_readback"
            if not whole and record.get("stage") not in {
                "fixture_readback",
                "kinematic_readback",
                "process_readback",
                "tool_readback",
            }:
                continue
            if (args.scope == "whole-arm" and not whole) or (args.scope == "other" and whole):
                continue
            code = record["code"]
            for name, report in record["episodes"].items():
                if Path(name).name != name or Path(code).name != code:
                    raise ValueError("Invalid episode")
                h = folder / "shards" / f"{code}-{name}.h5"
                name_in_report = (
                    (folder.name + "/" + h.name) if record.get("pad_pilot") or args.scope == "all" else h.name
                )
                if (
                    name_in_report in result
                    or report != read(h.with_suffix(".json"))
                    or any(q["sha256"] == report["sha256"] for q in result.values())
                ):
                    raise ValueError("Duplicate or mismatched episode")
                result[name_in_report] = check(h, report)
                print(h.name, result[name_in_report]["max_axis_error_m"], flush=True)
    if not result:
        raise ValueError("No completed pilot shards in this scope")
    publish(
        args.output,
        dict(
            shards=result,
            frames=sum(r["frames"] for r in result.values()),
            points=sum(r["points"] for r in result.values()),
            max_axis_error_m=max(r["max_axis_error_m"] for r in result.values()),
        ),
    )


if __name__ == "__main__":
    main()
