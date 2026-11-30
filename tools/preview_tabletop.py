"""Render calibrated RGBD previews of the curated tabletop collection."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import warp as wp
import newton
from newton.sensors import SensorTiledCamera
from PIL import Image

from deps.tabletop import tabletop_stage, collection_metadata, MODELS, MATERIALS, LIGHT_DIRECTIONS
from hardware.sensors.camera import camera_orientation
from hardware.sensors.lens import LensModel
from hardware.sensors.rays import camera_rays
from hardware.sensors.pointcloud import depth_to_pointcloud


def render(seed, width=800, height=600, device="cuda:0"):
    stage = tabletop_stage(seed)
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()
        builder.add_usd(str(stage), hide_collision_shapes=True, load_static_visual_shapes=True)
        model = builder.finalize(device=device)
    state = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    model.bvh_refit_shapes(state)
    sensor = SensorTiledCamera(model, default_render_config=SensorTiledCamera.RenderConfig(
        enable_textures=True, enable_shadows=True))
    sensor.utils.create_default_light(direction=wp.vec3(*LIGHT_DIRECTIONS[seed % 2]))
    lens = LensModel.from_focal_px(width * .85, width=width, height=height)
    eye = np.array([.5, -1.15, 1.65])
    forward = np.array([.5, .9, .03]) - eye
    quat = camera_orientation(SimpleNamespace(name="preview", forward=forward, up=(0., 0., 1.)))
    pose = np.array([*eye, *quat], np.float32)
    transform = wp.array(pose.reshape(1, 1, 7), dtype=wp.transform, device=device)
    color = sensor.utils.create_color_image_output(width, height)
    depth = sensor.utils.create_depth_image_output(width, height)
    shape = sensor.utils.create_shape_index_image_output(width, height)
    sensor.update(state, transform, camera_rays(lens, device=device),
                  color_image=color, depth_image=depth, shape_index_image=shape)
    packed = color.numpy()[0, 0]
    rgb = np.stack([(packed >> (8 * channel)) & 255 for channel in range(3)], -1).astype(np.uint8)
    distance = depth.numpy()[0, 0]
    xyz, valid = depth_to_pointcloud(distance, lens, camera_to_world=pose, max_range=20.)
    indices = shape.numpy()[0, 0]
    counts = {}
    for name in (*MODELS, *MATERIALS):
        matching = [i for i, label in enumerate(model.shape_label) if ("/" + name + "/") in label
                    or label.endswith("/" + name)]
        counts[name] = int(np.isin(indices, matching).sum())
    if any(count < 20 for count in counts.values()):
        raise ValueError(f"missing/occluded asset pixels: {counts}")
    if not np.isfinite(distance[valid]).all() or float(rgb.std()) < 10:
        raise ValueError("invalid depth or blank preview")
    return rgb, distance, xyz, valid, {**collection_metadata(), "seed": seed,
            "pixels": counts, "valid_depth_fraction": float(valid.mean()),
            "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "depth_sha256": hashlib.sha256(distance.tobytes()).hexdigest(),
            "camera_to_world_xyzw": pose.tolist(), "lens": lens.to_dict(),
            "renderer": "Newton Warp; diffuse textures, not full PBR shading"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--seed", type=int, action="append", default=None, help="run seed; repeat; omitted uses 0,1,2")
    parser.add_argument("--width", type=int, default=800, help="image width in pixels")
    parser.add_argument("--height", type=int, default=600, help="image height in pixels")
    parser.add_argument("--device", default="cuda:0", help="Newton device")
    parser.add_argument("--output", type=Path, default=Path("runs/phase-one/tabletop"), help="output directory")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seed if args.seed is not None else (0, 1, 2):
        rgb, depth, xyz, valid, summary = render(seed, args.width, args.height, args.device)
        prefix = args.output / f"seed-{seed}"
        Image.fromarray(rgb).save(str(prefix) + "-rgb.png")
        np.savez_compressed(str(prefix) + "-rgbd.npz", rgb=rgb, depth_m=depth,
                            xyz_world_m=xyz, valid=valid)
        # Fixed metre range shared across previews.
        image = np.where(valid, np.clip((4. - depth) / 4., 0, 1) * 255, 0).astype(np.uint8)
        Image.fromarray(image).save(str(prefix) + "-depth.png")
        Path(str(prefix) + ".json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
