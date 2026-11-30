"""Inspect the calibrated RGBD/point-cloud/force channels of an HDF5 episode."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from hardware.sensors.pointcloud import transform_points


def inspect(dataset, output, *, episode=0, source="scene", row=None, depth_max_m=4.):
    with h5py.File(dataset, "r") as handle:
        manifest = json.loads(handle.attrs["manifest"])
        group = handle[f"episode_{episode:04d}"]
        state, timestamps = group["observation.state"][()], group["timestamp"][()]
        sensors = group["observation.sensors"]
        samples = {name: {key: sensors[f"{name}:{source}"][key][()] for key in ("values", "pose", "timing")}
                   for name in ("camera", "depth", "pointcloud")}
        meta = json.loads(group.attrs["meta"])
    fps = float(manifest["fps"])
    if len(timestamps) < 2 or not np.allclose(np.diff(timestamps), 1/fps, atol=1e-6):
        raise ValueError("fixed-rate video requires uniformly spaced decision timestamps")
    simulation_origin = float(samples["camera"]["timing"][0, 2] - timestamps[0])
    for name, sample in samples.items():
        if not np.allclose(sample["timing"][:, 2] - simulation_origin, timestamps, rtol=0, atol=1e-6):
            raise ValueError(f"{name} decision times disagree with the episode clock")
    camera_acquired = samples["camera"]["timing"][:, 0] - simulation_origin
    force_block = next(block for block in manifest["state"]["blocks"] if block["name"] == "force.contact")
    valid_block = next(block for block in manifest["state"]["blocks"] if block["name"] == "force.valid")
    force = state[:, force_block["offset"]:force_block["offset"]+force_block["width"]].reshape(len(state), -1, 3)
    force_valid = state[:, valid_block["offset"]].astype(bool)
    body_order = next(g for g in manifest["source"]["spec"]["observations"]["groups"]
                      if g["name"] == "force")["metadata"]["body_order"]
    if len(body_order) != force.shape[1]:
        raise ValueError("force body names and recorded shape disagree")
    selected = len(timestamps)//2 if row is None else row
    if not 0 <= selected < len(timestamps):
        raise ValueError("row is outside the selected episode")
    points = samples["pointcloud"]["values"][selected]
    valid = points[..., 3] > 0
    cloud = transform_points(points[..., :3], samples["pointcloud"]["pose"][selected])[valid]
    rgb = samples["camera"]["values"][selected]
    colors = rgb[valid]
    depth = samples["depth"]["values"][selected]
    output.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(12, 8), layout="constrained")
    axis = figure.add_subplot(221)
    axis.imshow(rgb); axis.set_title("Raw RGB"); axis.axis("off")
    axis = figure.add_subplot(222)
    raster = axis.imshow(np.ma.masked_where(depth[..., 1] <= 0, depth[..., 0]), vmin=0, vmax=depth_max_m)
    figure.colorbar(raster, ax=axis, label="Ray distance (m)")
    axis.set_title("Depth and validity mask"); axis.axis("off")
    axis = figure.add_subplot(223, projection="3d")
    axis.scatter(*cloud.T, c=colors/255., s=1.)
    axis.set(xlabel="world x (m)", ylabel="world y (m)", zlabel="world z (m)", title="Visible depth points")
    axis = figure.add_subplot(224)
    for index, name in enumerate(body_order):
        axis.plot(timestamps, np.where(force_valid, np.linalg.norm(force[:, index], axis=1), np.nan), label=name)
    axis.axvline(timestamps[selected], color="gray", linestyle="--")
    axis.set(xlabel="episode time (s)", ylabel="Contact resultant magnitude (N)")
    axis.legend(fontsize=8); axis.grid(alpha=.2)
    age = samples["camera"]["timing"][:, 2] - samples["camera"]["timing"][:, 0]
    figure.suptitle(f"Seed {meta['seed']} | row {selected} | camera age {age[selected]:.3f} s")
    figure.savefig(output/"observations.png", dpi=140)
    plt.close(figure)
    with (output/"visible-world.ply").open("w") as target:
        target.write("ply\nformat ascii 1.0\ncomment world coordinates in metres\n")
        target.write(f"element vertex {len(cloud)}\nproperty float x\nproperty float y\nproperty float z\n")
        target.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for point, color in zip(cloud, colors):
            target.write(" ".join(map(str, [*point.tolist(), *color.tolist()]))+"\n")
    header = ["episode_time_s", "simulation_decision_time_s", *(f"{body}_{axis}_N" for body in body_order for axis in "xyz"), "valid"]
    np.savetxt(output/"force.csv", np.column_stack([timestamps, samples["camera"]["timing"][:, 2], force.reshape(len(state), -1), force_valid]),
               delimiter=",", header=",".join(header), comments="")
    with imageio.get_writer(output/"observations.mp4", fps=fps, codec="libx264", macro_block_size=1) as writer:
        for index in range(len(timestamps)):
            raw = samples["camera"]["values"][index]
            d = samples["depth"]["values"][index]
            shade = np.where(d[..., 1] > 0, np.clip(d[..., 0]/depth_max_m, 0, 1), 0)
            mapped = (plt.get_cmap("viridis")(shade)[..., :3]*255).astype(np.uint8)
            mapped[d[..., 1] <= 0] = 0
            frame = Image.new("RGB", (640, 384), (24, 24, 24))
            frame.paste(Image.fromarray(raw).resize((320, 320)), (0, 32))
            frame.paste(Image.fromarray(mapped).resize((320, 320)), (320, 32))
            draw = ImageDraw.Draw(frame)
            draw.text((8, 8), f"RGB | t={timestamps[index]:.3f} acquired={camera_acquired[index]:.3f} (episode s)", fill="white")
            draw.text((328, 8), f"Ray depth 0..{depth_max_m:g} m | age {age[index]:.3f}s", fill="white")
            magnitudes = np.linalg.norm(force[index], axis=1)
            draw.text((8, 361), f"Force (N): {magnitudes.round(2).tolist()} | valid={bool(force_valid[index])} | 1x", fill="white")
            writer.append_data(np.asarray(frame))
    result = {"episode": episode, "seed": meta["seed"], "success": meta["success"], "rows": len(timestamps),
              "fps": fps, "video_duration_s": len(timestamps)/fps, "source": source, "selected_row": selected,
              "point_frame": "world", "point_units": "m", "visible_points": len(cloud),
              "force_body_order": body_order, "force_units": "N", "max_camera_age_s": float(age.max()),
              "force_valid_rows": int(force_valid.sum()), "display_time": "episode_relative_seconds",
              "episode_origin_simulation_s": simulation_origin}
    (output/"inspection.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("dataset", type=Path, help="exported HDF5 dataset")
    parser.add_argument("--output", type=Path, default=Path("runs/phase-one/observations"), help="artifact directory")
    parser.add_argument("--episode", type=int, default=0, help="episode index")
    parser.add_argument("--source", default="scene", help="camera sensor name")
    parser.add_argument("--row", type=int, default=None, help="static frame row; default is episode midpoint")
    parser.add_argument("--depth-max-m", type=float, default=4., help="fixed depth display range")
    args = parser.parse_args(argv)
    print(json.dumps(inspect(args.dataset, args.output, episode=args.episode, source=args.source,
                             row=args.row, depth_max_m=args.depth_max_m)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
