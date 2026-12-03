"""Geometry and visual artefacts exported by multimodal collection."""

from __future__ import annotations

from typing import Any

from scripts.collect_setup import CollectionSetup
from scripts.collect_wave import CollectionSession
from scripts.video_export import write_mp4


def export_geometry(
    setup: CollectionSetup,
    session: CollectionSession,
) -> dict[str, Any]:
    """Exports point clouds, voxels, and their studio renders."""
    if session.best_3d_snap is None:
        return {}
    from sensetwin.sensors.geometry.geometry_3d import (
        FusedPointCloud,
        farthest_point_sample,
        voxelize_pointcloud,
    )

    views, dense, primary, step = session.best_3d_snap
    fine = voxelize_pointcloud(
        dense,
        voxel_size_m=float(setup.args.voxel_fine_mm) * 1e-3,
    )
    selected = farthest_point_sample(
        dense.xyz,
        int(setup.args.fps_points),
        seed=int(setup.args.seed),
    )
    fps_cloud = FusedPointCloud(
        xyz=dense.xyz[selected],
        rgb=dense.rgb[selected],
        source_ids=dense.source_ids[selected],
        source_names=dense.source_names,
        bounds=dense.bounds,
    )
    _save_geometry_files(setup, views, dense, fps_cloud, primary, fine)
    _render_geometry(setup, views, dense, primary, fine, step)
    _write_geometry_video(setup, session, step)
    return _geometry_stats(views, dense, fps_cloud, primary, fine, step)


def export_tactile(
    setup: CollectionSetup,
    session: CollectionSession,
) -> dict[str, Any]:
    """Renders the strongest tactile grasp snapshot."""
    snapshot = session.best_tactile_snap
    if snapshot is None:
        return {}
    from sensetwin.sensors.tactile.tactile_viz import (
        render_gelsight_panel,
    )

    label, width, height = _tactile_layout(setup.args.robot)
    render_gelsight_panel(
        snapshot["left_rgb"],
        snapshot["left_depth_mm"],
        snapshot["right_rgb"],
        snapshot["right_depth_mm"],
        left_area_mm2=snapshot["left_metrics"]["area_mm2"],
        right_area_mm2=snapshot["right_metrics"]["area_mm2"],
        force_n=snapshot["force_n"],
        sensor_label=label,
        tile_w=width,
        tile_h=height,
        out_path=setup.paths.visuals / "tactile_grasp_panel.png",
    )
    return {
        "peak_step": int(snapshot["step"]),
        "force_n": round(float(snapshot["force_n"]), 3),
        "left": snapshot["left_metrics"],
        "right": snapshot["right_metrics"],
    }


def _tactile_layout(robot: str) -> tuple[str, int, int]:
    if "xense" in robot.lower():
        return "XenseWS", 160, 280
    return "GelSight", 240, 180


def _save_geometry_files(
    setup: CollectionSetup,
    views: Any,
    dense: Any,
    fps_cloud: Any,
    primary: Any,
    fine: Any,
) -> None:
    from sensetwin.sensors.geometry.geometry_3d import (
        fuse_multiview_pointcloud,
        save_pointcloud_npz,
        save_pointcloud_ply,
    )

    root = setup.paths.geometry
    save_pointcloud_ply(dense, root / "fused_pointcloud.ply")
    save_pointcloud_npz(dense, root / "fused_pointcloud.npz")
    save_pointcloud_ply(fps_cloud, root / "fused_pointcloud_fps.ply")
    save_pointcloud_npz(fps_cloud, root / "fused_pointcloud_fps.npz")
    _save_voxels(setup, primary, fine)
    for view in views:
        cloud = fuse_multiview_pointcloud(
            [view],
            bounds=dense.bounds,
            voxel_leaf_m=0.004,
        )
        save_pointcloud_ply(cloud, root / f"{view.name}_pointcloud.ply")


def _save_voxels(
    setup: CollectionSetup,
    primary: Any,
    fine: Any,
) -> None:
    from sensetwin.sensors.geometry.geometry_3d import (
        save_voxel_grid_npz,
        save_voxel_grid_ply,
    )

    root = setup.paths.geometry
    size = int(setup.args.voxel_size_mm)
    fine_size = int(setup.args.voxel_fine_mm)
    save_voxel_grid_ply(
        primary,
        root / f"voxels_{size}mm.ply",
        as_cubes=True,
    )
    save_voxel_grid_npz(
        primary,
        root / f"voxels_{size}mm.npz",
        include_dense=True,
    )
    save_voxel_grid_ply(
        fine,
        root / f"voxels_{fine_size}mm.ply",
        as_cubes=True,
    )
    save_voxel_grid_npz(
        fine,
        root / f"voxels_{fine_size}mm.npz",
        include_dense=False,
    )


def _render_geometry(
    setup: CollectionSetup,
    views: Any,
    dense: Any,
    primary: Any,
    fine: Any,
    step: int,
) -> None:
    from PIL import Image
    from sensetwin.sensors.geometry.geometry_3d import (
        render_multiview_3d_panel,
        render_pointcloud_studio,
        render_realsense_3d_showcase,
        render_voxel_grid_studio,
    )

    visuals = setup.paths.visuals
    size = int(setup.args.voxel_size_mm)
    fine_size = int(setup.args.voxel_fine_mm)
    images = {
        "pc_white_studio.png": render_pointcloud_studio(
            dense,
            width=960,
            height=720,
        ),
        f"voxel_blue_{size}mm.png": render_voxel_grid_studio(
            primary,
            width=960,
            height=720,
            style="blue_height",
        ),
        f"voxel_rgb_{fine_size}mm.png": render_voxel_grid_studio(
            fine,
            width=960,
            height=720,
            style="rgb",
        ),
        "multiview_3d_panel.png": render_multiview_3d_panel(
            views,
            dense,
            primary,
            tile_w=560,
            tile_h=420,
        ),
        "realsense_3d_showcase.png": render_realsense_3d_showcase(
            views,
            dense,
            primary,
            tile_w=480,
            tile_h=360,
            step_label=f"step {step:03d}",
        ),
    }
    for name, image in images.items():
        Image.fromarray(image).save(visuals / name)


def _write_geometry_video(
    setup: CollectionSetup,
    session: CollectionSession,
    step: int,
) -> None:
    frames = session.ep0_3d_frames
    if not frames:
        return
    video_fps = max(
        5.0,
        setup.fps / max(1, int(setup.args.video_3d_stride)),
    )
    output = setup.paths.visuals / "rollout_3d_pc_voxel.mp4"
    write_mp4(frames, output, fps=video_fps)
    print(
        "[sensetwin.collect] Exported 3D PointCloud+Voxel "
        f"rollout video ({len(frames)} frames @ {video_fps:.1f} fps, "
        f"step {step}) -> {output}",
        flush=True,
    )


def _geometry_stats(
    views: Any,
    dense: Any,
    fps_cloud: Any,
    primary: Any,
    fine: Any,
    step: int,
) -> dict[str, Any]:
    return {
        "keyframe_step": int(step),
        "views": [view.name for view in views],
        "dense_points": int(dense.num_points),
        "fps_points": int(fps_cloud.num_points),
        "voxels_primary": int(primary.num_occupied),
        "voxels_primary_shape": list(primary.grid_shape),
        "voxels_fine": int(fine.num_occupied),
        "voxels_fine_shape": list(fine.grid_shape),
    }
