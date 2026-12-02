#!/usr/bin/env python3
"""One-command Lab-Real2Sim Full-Multimodal Collector & Exporter for SenseTwin.

Runs ANY registered OSL manipulation task on the unified `Lab-Real2Sim` scene with:
  - Parallel GPU batching (`--num-envs 8` collects 8 episodes simultaneously!)
  - Native `EpisodeRecorder` (`policy` + `privileged` observation blocks, resolved `joint_pos_target` actions,
    and exact `spec_hash` provenance so exported HDF5/Zarr datasets plug straight into `scripts/train.py`!)
  - Multi-view calibrated RealSense RGB-D (`scene` + optional `scene_side` D455 + `wrist` D405)
  - Dense Multi-View Fused 3D Point Cloud (`.ply`, `.npz`, HDF5/Zarr FPS `(T, N, 6)`, white-studio render)
  - 3D Volumetric Voxel Grid (sparse & dense, `.ply` true-cube mesh, `.npz`, blue-height & RGB studio renders)
  - Dual-finger GPU-Taxim Optical Tactile (GelSight Mini 640x480 L/R & XenseWS OG000846/OG001512 400x700,
    coupled with 2-Way 85 kPa Newton VBD soft-body elastomer pads, depth [m/mm], and marker shear flow)
  - 6D Newton Contact Force
  - Online Causal 64-bin Log-Mel Audio + Optional Official WorldSonus step=256000 48 kHz Dubbing

Examples (run from repository root):
    # High-throughput multimodal training dataset collection (16 successful demos on Lab-Real2Sim):
    PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=. .venv/bin/python scripts/collect.py \
      --task OSL-CubePlate-Franka-Warp-v0 --robot franka_robotiq_gelsight \
      --renderer newton_warp --width 160 --height 120 --no-second-scene \
      --num-envs 8 --episodes 16 --max-steps 300 --only-success --fps-points 1024 \
      --out outputs/lab_cubeplate_16demos

    # Photorealistic single-episode showcase + WorldSonus 48 kHz dubbing:
    PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=. .venv/bin/python scripts/collect.py \
      --task OSL-CubePlate-Franka-Warp-v0 --robot franka_robotiq_gelsight \
      --renderer ovrtx --width 400 --height 300 --episodes 1 --max-steps 280 --dub-audio \
      --out outputs/lab_showcase
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_TOOLS_DIR = str(Path(__file__).resolve().parent)
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [p for p in sys.path if p != _TOOLS_DIR]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.collect_wave import CollectionSession


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run any SenseTwin task on Lab-Real2Sim with full multimodal sensing & export."
    )
    p.add_argument("--list-tasks", action="store_true", help="List all registered SenseTwin task IDs and exit.")
    p.add_argument("--task", type=str, default="SenseTwin-PegInsert-v0", help="Registered SenseTwin task ID.")
    p.add_argument(
        "--robot",
        type=str,
        default="franka_robotiq_gelsight",
        help="Robot profile (franka_panda, franka_robotiq, franka_robotiq_gelsight, franka_robotiq_xense, aloha_vx300s_gelsight).",
    )
    p.add_argument("--scenery", type=str, default="lab-real2sim", help="Scenery name (default: lab-real2sim).")
    p.add_argument("--out", type=Path, default=Path("outputs/lab_real2sim_run"), help="Output directory.")
    p.add_argument("--num-envs", type=int, default=1, help="Parallel GPU environments per wave (e.g. 4 or 8).")
    p.add_argument("--episodes", type=int, default=1, help="Target number of recorded episodes to export.")
    p.add_argument("--max-steps", type=int, default=None, help="Maximum control steps per episode wave (auto-selected per task when omitted).")
    p.add_argument("--only-success", action="store_true", help="Keep only succeeded episodes (exits non-zero if target count is unmet).")
    p.add_argument("--seed", type=int, default=42, help="Base random seed.")
    from sensetwin.envs.controllers import CONTROLLERS
    p.add_argument("--controller", type=str, default="auto", choices=("auto", *CONTROLLERS), help="Action controller ('auto' selects each task's dedicated expert).")
    from sensetwin.sensors.presets import add_lab_sensor_args

    add_lab_sensor_args(p, default_width=400, default_height=300, include_toggles=True)
    p.add_argument("--dub-audio", action="store_true", help="Run official WorldSonus step=256000 48 kHz dubbing on ep 0.")
    p.add_argument("--audio-material", type=str, default="plastic_hard_2", help="Clatter/WorldSonus material key.")
    p.add_argument("--audio-mechanism", type=str, default="impact", help="Clatter/WorldSonus mechanism (impact/scrape/pour).")
    p.add_argument(
        "--audio-prompt",
        type=str,
        default="A robotic arm grasps a plastic cube and places it onto a plate on a matte laboratory workbench.",
        help="Text conditioning prompt for WorldSonus 48 kHz neural audio.",
    )
    p.add_argument("--fps-points", type=int, default=1024, help="Fixed point count N for FPS point cloud export (DP3).")
    p.add_argument("--voxel-size-mm", type=float, default=10.0, help="Primary 3D voxel size in mm (default 10mm).")
    p.add_argument("--voxel-fine-mm", type=float, default=8.0, help="Fine 3D voxel size in mm (default 8mm).")
    p.add_argument("--export-dense-voxel-h5", action="store_true", help="Also embed dense (T,Vx,Vy,Vz,4) voxels in HDF5/Zarr.")
    p.add_argument("--export-per-view-pc", action="store_true", help="Also export per-view `pointcloud:<view>` streams into HDF5/Zarr.")
    p.add_argument("--skip-depth-h5", action="store_true", help="Omit raw per-pixel depth maps from HDF5/Zarr (keeps RGB+PC+Tactile+Audio compact).")
    p.add_argument("--save-3d-video", action="store_true", help="Render synchronized 2x3 RGB + PointCloud + Voxel rollout MP4 for episode 0.")
    p.add_argument("--video-3d-stride", type=int, default=2, help="Step stride for 3D rollout video rendering (default 2 -> 15 fps).")
    p.add_argument(
        "--hdf5-compression",
        type=str,
        default="lzf",
        choices=("lzf", "none"),
        help="Lossless HDF5 RGB image compression ('lzf' shrinks high-res 640x480 exports 2-5x with fast per-frame seeking).",
    )
    p.add_argument("--no-zarr", action="store_true", help="Skip duplicate uncompressed Zarr export (saves disk/RAM on high-res runs).")
    return p



_SINGLE_ENV_SONIC_TASKS: frozenset[str] = frozenset({
    "SenseTwin-Sonic-Tap-v0",
    "SenseTwin-Sonic-Collide-v0",
    "SenseTwin-Sonic-Wipe-v0",
    "SenseTwin-Sonic-SheetRub-v0",
    "SenseTwin-Sonic-SheetFold-v0",
    "SenseTwin-Sonic-SheetCrumple-v0",
    "SenseTwin-Sonic-SheetDrag-v0",
    "SenseTwin-Sonic-SoftCompress-v0",
    "SenseTwin-Sonic-SoftStretch-v0",
    "SenseTwin-Sonic-SoftTwist-v0",
    "SenseTwin-Sonic-Latch-v0",
    "SenseTwin-Sonic-Peel-v0",
    "SenseTwin-Sonic-Tear-v0",
    "SenseTwin-Sonic-Pour-v0",
    "SenseTwin-Sonic-Fill-v0",
    "SenseTwin-Sonic-Stir-v0",
    "SenseTwin-Sonic-Slosh-v0",
    "SenseTwin-Sonic-Shake-v0",
    "SenseTwin-Sonic-GranularPour-v0",
})

_TASK_EXPERT_DEFAULTS: dict[str, tuple[str, int]] = {
    "SenseTwin-PegInsert-v0": ("peg_scripted", 1350),
    "SenseTwin-DrawerCycle-v0": ("drawer_scripted", 450),
    "SenseTwin-HingeDoor-v0": ("audio_hinge", 450),
    "SenseTwin-PushBlock-v0": ("push_scripted", 360),
    "SenseTwin-SpringButton-v0": ("button_scripted", 360),
    "SenseTwin-ThreadCycle-v0": ("thread_scripted", 600),
    "SenseTwin-Bulb-v0": ("bulb_scripted", 600),
    "SenseTwin-EggCarton-v0": ("eggs_scripted", 600),
    "SenseTwin-SliceFruit-v0": ("fruit_scripted", 450),
    "SenseTwin-IkeaTable-v0": ("ikea_scripted", 600),
    "SenseTwin-HangMug-v0": ("daily_manipulation", 600),
    "SenseTwin-ObstaclePickPlace-v0": ("daily_manipulation", 600),
    "SenseTwin-ClothFold-v0": ("daily_cloth", 600),
    "SenseTwin-Sonic-Collide-v0": ("audio_collide", 300),
}


def _resolve_controller_and_horizon(task_id: str, requested_ctrl: str, requested_steps: int | None) -> tuple[str, int]:
    from sensetwin.envs.registry import family_of, resolve_task_id
    canon = resolve_task_id(task_id)
    fam = family_of(canon)
    if canon in _TASK_EXPERT_DEFAULTS:
        def_ctrl, def_steps = _TASK_EXPERT_DEFAULTS[canon]
    elif fam in ("audio_physical", "audio_motion", "audio_soft", "audio_contents"):
        def_ctrl, def_steps = fam, 360
    else:
        def_ctrl, def_steps = "scripted", 360
    ctrl = def_ctrl if requested_ctrl == "auto" else requested_ctrl
    steps = def_steps if requested_steps is None else int(requested_steps)
    return ctrl, steps


def _write_mp4_from_frames(frames: list[np.ndarray], out_mp4: Path, fps: float = 30.0) -> None:
    if not frames:
        return
    h, w, _ = frames[0].shape
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            (__import__("shutil").which("ffmpeg") or __import__("imageio_ffmpeg").get_ffmpeg_exe()),
            "-nostdin", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}",
            "-i", "pipe:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    try:
        for fr in frames:
            proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    finally:
        proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed writing {out_mp4} with exit code {rc}")


def run_multimodal_lab(args: argparse.Namespace) -> dict[str, Any]:
    from sensetwin.envs.controllers import build_controller
    from sensetwin.learning.export import ActionRepresentation, ActionSpace, build_dataset, write_dataset
    from sensetwin.learning.export.sensors import SensorSeries
    from sensetwin.robots.profiles import robot_profile
    from sensetwin.sensors.audio.audio_sensor import audio_entity_name, render_audio_diagnostic
    from sensetwin.sensors.tactile.tactile_viz import render_gelsight_panel
    from sensetwin.sensors.geometry.geometry_3d import DEFAULT_WORKSPACE_BOUNDS, FusedPointCloud, farthest_point_sample, fuse_multiview_pointcloud, render_multiview_3d_panel, render_pointcloud_studio, render_realsense_3d_showcase, render_voxel_grid_studio, save_pointcloud_npz, save_pointcloud_ply, save_voxel_grid_npz, save_voxel_grid_ply, voxelize_pointcloud
    from sensetwin.sensors.presets import lab_real2sim_entries
    from sensetwin.sensors.tactile.tactile import tactile_entity_name
    from sensetwin.runtime.record import EpisodeRecorder
    from sensetwin.runtime.trial_reset import reset_trials
    from sensetwin.runtime.trials import TrialPlan
    from sensetwin.envs.pointcloud_capture import capture_pointclouds
    from sensetwin.envs.registry import load_cfg, load_env, register_all
    from sensetwin.envs.sensed import (
        jaw_forces_6d,
        read_sensed,
        sensed_specs,
        simulation_time,
    )

    register_all()
    t_start = time.monotonic()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    geom_dir = out_dir / "geometry_3d"
    vis_dir = out_dir / "visuals"
    aud_dir = out_dir / "audio"
    ds_dir = out_dir / "dataset"
    for d in (geom_dir, vis_dir, aud_dir, ds_dir):
        d.mkdir(parents=True, exist_ok=True)

    num_envs = max(1, int(args.num_envs))
    target_eps = max(1, int(args.episodes))

    from sensetwin.envs.registry import resolve_task_id
    canon_task = resolve_task_id(str(args.task))
    if canon_task in _SINGLE_ENV_SONIC_TASKS and num_envs != 1:
        raise ValueError(
            f"{canon_task} uses a single-instance deformable/fluid/acoustic stage and requires `--num-envs 1` (got {num_envs}). "
            f"Pass `--num-envs 1 --episodes {target_eps}`."
        )
    resolved_ctrl, resolved_max_steps = _resolve_controller_and_horizon(canon_task, str(args.controller), args.max_steps)
    args.controller = resolved_ctrl
    args.max_steps = resolved_max_steps

    # 1. Build unified Lab-Real2Sim multimodal task config
    cfg = load_cfg(canon_task)()
    cfg.scene.num_envs = num_envs
    cfg.sim.render_interval = cfg.decimation
    cfg.scenery = "" if (str(args.renderer) == "newton_warp" and str(args.scenery) == "lab-real2sim") else str(args.scenery)
    cfg.robot = str(args.robot)
    cfg.sensors.renderer = str(args.renderer)
    cfg.sensors.modalities = ("rgb",)
    cfg.sensors.record_samples = True
    cfg.sensors.force_observe = True
    cfg.sensors.depth_profile = str(args.depth_profile)
    cfg.sensors.pad_coupling = "coupled"
    cfg.sensors.entries = lab_real2sim_entries(
        robot=str(args.robot),
        renderer=str(args.renderer),
        width=int(args.width),
        height=int(args.height),
        include_wrist=not args.no_wrist,
        include_second_scene=not args.no_second_scene,
        include_tactile=not args.no_tactile,
        include_audio=not args.no_audio,
        tactile_renderer="vbts",
        tactile_width=int(args.tactile_width),
        tactile_height=int(args.tactile_height),
        audio_material=str(args.audio_material),
        audio_mechanism=str(args.audio_mechanism),
        audio_prompt=str(args.audio_prompt),
    )

    print(
        f"[sensetwin.collect] Building {args.task} (num_envs={num_envs}) | scenery={cfg.scenery} | robot={cfg.robot} | "
        f"renderer={cfg.sensors.renderer} {args.width}x{args.height} | cameras={list(cfg.sensors.views)} | "
        f"tactile={list(cfg.sensors.tactile_observe)} | audio={list(cfg.sensors.audio_observe)}",
        flush=True,
    )
    env = load_env(args.task)(cfg=cfg)
    fps = float(round(1.0 / (float(cfg.sim.dt) * float(cfg.decimation)), 3))
    export_mods = ("rgb", "depth", "pointcloud") if getattr(args, "export_per_view_pc", False) else ("rgb", "depth")
    specs = sensed_specs(env, modalities=export_mods)
    spec_hash = env.spec.spec_hash()
    print(f"[sensetwin.collect] spec_hash={spec_hash} | sensed streams ({len(specs)}): {sorted(specs.keys())}", flush=True)

    # Bind native OSL EpisodeRecorder (exact policy + privileged observation blocks + resolved joint targets!)
    prof = robot_profile(str(args.robot))
    state_groups = tuple(
        g.name for g in env.spec.observations.groups if str(getattr(g.kind, "value", g.kind)) == "state"
    )
    try:
        ep_recorder = EpisodeRecorder(
            env,
            fps=fps,
            task=str(args.task),
            robot_name=str(args.robot),
            record_ee=False,
            tool_bodies=prof.finger_bodies,
            orientation_body=prof.hand_body,
            observe_groups=state_groups,
            record_scene=False,
        )
    except Exception:
        ep_recorder = EpisodeRecorder(
            env,
            fps=fps,
            task=str(args.task),
            robot_name=str(args.robot),
            record_ee=False,
            observe_groups=state_groups,
            record_scene=False,
        )

    controller = build_controller(args.controller, int(args.seed))

    session = CollectionSession(
        args=args,
        env=env,
        cfg=cfg,
        specs=specs,
        ep_recorder=ep_recorder,
        controller=controller,
        trial_plan=TrialPlan(
            int(args.seed),
            trials=max(3, (target_eps + num_envs - 1) // num_envs + 2)
            * num_envs,
            successes=target_eps if args.only_success else None,
        ),
        num_envs=num_envs,
        target_eps=target_eps,
        started_at=t_start,
    )
    trial_plan = session.trial_plan
    max_waves = max(
        3,
        (target_eps + num_envs - 1) // num_envs + 2,
    )
    wave_idx = 0
    while (
        len(session.collected_episodes) < target_eps
        and not trial_plan.done
        and wave_idx < max_waves
    ):
        pairs = trial_plan.assign(
            num_envs=num_envs,
            running={},
            barrier=True,
        )
        if not pairs:
            break
        reset_trials(
            env,
            pairs,
            seed_of=trial_plan.seed_of,
            exporter=ep_recorder,
        )
        for stale in env.drain_episodes():
            ep_recorder.discard(int(stale["env_id"]))
        controller.reset()
        if not args.no_audio and "mic" in cfg.sensors.audio_observe:
            env.scene[audio_entity_name("mic")].reset_traces()
        session.wave(pairs, wave_idx).run()
        if (
            wave_idx == 0
            and not session.ep0_driver_saved
            and not args.no_audio
            and "mic" in cfg.sensors.audio_observe
        ):
            aud_sensor = env.scene[audio_entity_name("mic")]
            aud_sensor.save_contact_driver(
                aud_dir / "contact_driver.npz",
                env=0,
                task_id=str(args.task),
                duration_s=max(len(session.ep0_scene_frames) / fps, 0.2),
            )
            session.ep0_driver_saved = True
        wave_idx += 1

    collected_episodes = session.collected_episodes
    ep_video_records = session.ep_video_records
    ep_sensed_records = session.ep_sensed_records
    episode_outcomes = session.episode_outcomes
    attempted_episodes = session.attempted_episodes
    best_tactile_snap = session.best_tactile_snap
    best_3d_snap = session.best_3d_snap
    ep0_scene_frames = session.ep0_scene_frames
    ep0_3d_frames = session.ep0_3d_frames
    ep0_force_trace = session.ep0_force_trace
    ep0_time_trace = session.ep0_time_trace
    ep0_mel_cols = session.ep0_mel_cols
    ep0_success = session.ep0_success
    if not collected_episodes:
        env.close()
        raise RuntimeError("No episodes were collected! Increase --max-steps or drop --only-success.")

    # 2. Export Unified Multimodal HDF5 & Zarr v3 Datasets (100% ready for scripts/train.py!)
    base_ds = build_dataset(
        collected_episodes,
        ep_recorder.robot,
        ActionSpace.JOINT,
        ActionRepresentation.ABSOLUTE,
        chunk_size=20,
        source={
            "task_id": str(args.task),
            "spec_hash": str(spec_hash),
            "scenery": str(args.scenery),
            "robot": str(args.robot),
            "renderer": str(args.renderer),
            "groups": list(state_groups),
        },
    )
    enriched_rows = tuple(
        dc_replace(row, video=ep_video_records[i], sensed=ep_sensed_records[i])
        for i, row in enumerate(base_ds.rows)
    )
    full_ds = dc_replace(base_ds, rows=enriched_rows)
    from sensetwin.learning.export.writers.hdf5 import HDF5Writer

    ds_dir.mkdir(parents=True, exist_ok=True)
    img_comp = None if str(args.hdf5_compression).lower() == "none" else str(args.hdf5_compression)
    h5_path = HDF5Writer().write(full_ds, ds_dir, image_compression=img_comp)
    print(f"[sensetwin.collect] Exported HDF5 ({len(collected_episodes)} eps, comp={img_comp}) -> {h5_path} ({h5_path.stat().st_size / (1024*1024):.2f} MB)", flush=True)
    if args.no_zarr:
        zarr_path = ""
    else:
        zarr_path = write_dataset(full_ds, ds_dir / "zarr", "zarr")
        print(f"[sensetwin.collect] Exported Zarr ({len(collected_episodes)} eps) -> {zarr_path}", flush=True)

    # 3. Export Standalone 3D Point Clouds & Voxel Grids (.ply + .npz) + White-Studio Visuals
    geom_stats: dict[str, Any] = {}
    if best_3d_snap is not None:
        views_3d, pc_dense, vg_primary, snap_step = best_3d_snap
        vg_fine = voxelize_pointcloud(pc_dense, voxel_size_m=float(args.voxel_fine_mm) * 1e-3)
        sel_fps = farthest_point_sample(pc_dense.xyz, int(args.fps_points), seed=int(args.seed))
        pc_fps = FusedPointCloud(
            xyz=pc_dense.xyz[sel_fps],
            rgb=pc_dense.rgb[sel_fps],
            source_ids=pc_dense.source_ids[sel_fps],
            source_names=pc_dense.source_names,
            bounds=pc_dense.bounds,
        )
        save_pointcloud_ply(pc_dense, geom_dir / "fused_pointcloud.ply")
        save_pointcloud_npz(pc_dense, geom_dir / "fused_pointcloud.npz")
        save_pointcloud_ply(pc_fps, geom_dir / "fused_pointcloud_fps.ply")
        save_pointcloud_npz(pc_fps, geom_dir / "fused_pointcloud_fps.npz")
        save_voxel_grid_ply(vg_primary, geom_dir / f"voxels_{int(args.voxel_size_mm)}mm.ply", as_cubes=True)
        save_voxel_grid_npz(vg_primary, geom_dir / f"voxels_{int(args.voxel_size_mm)}mm.npz", include_dense=True)
        save_voxel_grid_ply(vg_fine, geom_dir / f"voxels_{int(args.voxel_fine_mm)}mm.ply", as_cubes=True)
        save_voxel_grid_npz(vg_fine, geom_dir / f"voxels_{int(args.voxel_fine_mm)}mm.npz", include_dense=False)

        Image.fromarray(render_pointcloud_studio(pc_dense, width=960, height=720)).save(vis_dir / "pc_white_studio.png")
        Image.fromarray(
            render_voxel_grid_studio(vg_primary, width=960, height=720, style="blue_height")
        ).save(vis_dir / f"voxel_blue_{int(args.voxel_size_mm)}mm.png")
        Image.fromarray(
            render_voxel_grid_studio(vg_fine, width=960, height=720, style="rgb")
        ).save(vis_dir / f"voxel_rgb_{int(args.voxel_fine_mm)}mm.png")
        for v_cam in views_3d:
            pc_cam = fuse_multiview_pointcloud([v_cam], bounds=pc_dense.bounds, voxel_leaf_m=0.004)
            save_pointcloud_ply(pc_cam, geom_dir / f"{v_cam.name}_pointcloud.ply")
        Image.fromarray(
            render_multiview_3d_panel(views_3d, pc_dense, vg_primary, tile_w=560, tile_h=420)
        ).save(vis_dir / "multiview_3d_panel.png")
        Image.fromarray(
            render_realsense_3d_showcase(views_3d, pc_dense, vg_primary, tile_w=480, tile_h=360, step_label=f"step {snap_step:03d}")
        ).save(vis_dir / "realsense_3d_showcase.png")
        if ep0_3d_frames:
            vid_3d_fps = max(5.0, fps / max(1, int(args.video_3d_stride)))
            _write_mp4_from_frames(ep0_3d_frames, vis_dir / "rollout_3d_pc_voxel.mp4", fps=vid_3d_fps)
            print(f"[sensetwin.collect] Exported 3D PointCloud+Voxel rollout video ({len(ep0_3d_frames)} frames @ {vid_3d_fps:.1f} fps) -> {vis_dir / 'rollout_3d_pc_voxel.mp4'}", flush=True)
        geom_stats = {
            "keyframe_step": int(snap_step),
            "views": [v.name for v in views_3d],
            "dense_points": int(pc_dense.num_points),
            "fps_points": int(pc_fps.num_points),
            "voxels_primary": int(vg_primary.num_occupied),
            "voxels_primary_shape": list(vg_primary.grid_shape),
            "voxels_fine": int(vg_fine.num_occupied),
            "voxels_fine_shape": list(vg_fine.grid_shape),
        }

    # 4. Render GelSight Mini Tactile 4-Panel
    tactile_stats: dict[str, Any] = {}
    if best_tactile_snap is not None:
        render_gelsight_panel(
            best_tactile_snap["left_rgb"],
            best_tactile_snap["left_depth_mm"],
            best_tactile_snap["right_rgb"],
            best_tactile_snap["right_depth_mm"],
            left_area_mm2=best_tactile_snap["left_metrics"]["area_mm2"],
            right_area_mm2=best_tactile_snap["right_metrics"]["area_mm2"],
            force_n=best_tactile_snap["force_n"],
            sensor_label=('XenseWS' if 'xense' in args.robot.lower() else 'GelSight'),
                tile_w=(160 if 'xense' in args.robot.lower() else 240),
                tile_h=(280 if 'xense' in args.robot.lower() else 180),
                out_path=vis_dir / "tactile_grasp_panel.png",
        )
        tactile_stats = {
            "peak_step": int(best_tactile_snap["step"]),
            "force_n": round(float(best_tactile_snap["force_n"]), 3),
            "left": best_tactile_snap["left_metrics"],
            "right": best_tactile_snap["right_metrics"],
        }

    # 5. Encode Episode 0 Video & Release Simulator VRAM BEFORE WorldSonus Dubbing
    silent_mp4 = out_dir / "video_silent.mp4"
    _write_mp4_from_frames(ep0_scene_frames, silent_mp4, fps=fps)
    env.close()

    audio_stats: dict[str, Any] = {}
    driver_npz = aud_dir / "contact_driver.npz"
    if driver_npz.is_file():
        audio_stats["contact_driver"] = str(driver_npz)
        wav_mono_for_plot = None
        if args.dub_audio:
            from scripts.dub_audio import dub_episode

            print("[sensetwin.collect] Running official WorldSonus step=256000 48 kHz dubbing...", flush=True)
            ws_rep = dub_episode(
                silent_mp4, driver_npz, aud_dir, out_mp4=out_dir / "video_dubbed.mp4", task_id=str(args.task)
            )
            audio_stats["worldsonus"] = ws_rep
            try:
                from scipy.io import wavfile

                _, w_arr = wavfile.read(ws_rep["wav_path"])
                w_f = w_arr.astype(np.float32)
                wav_mono_for_plot = w_f.mean(axis=1) if w_f.ndim == 2 else w_f
            except Exception:
                wav_mono_for_plot = None
        if ep0_mel_cols:
            mel_hist = np.stack(ep0_mel_cols, axis=1)
            render_audio_diagnostic(
                np.asarray(ep0_time_trace, dtype=np.float32),
                np.asarray(ep0_force_trace, dtype=np.float32),
                mel_hist,
                wav_mono=wav_mono_for_plot,
                title=f"{args.task} | Contact Force + Audio / WorldSonus 48 kHz",
                out_path=vis_dir / "audio_contact_diagnostic.png",
            )

    n_succ = sum(1 for ep in collected_episodes if ep.success)
    is_partial = len(collected_episodes) < target_eps
    summary = {
        "status": "partial" if is_partial else "complete",
        "partial": bool(is_partial),
        "task": str(args.task),
        "spec_hash": str(spec_hash),
        "scenery": str(args.scenery),
        "robot": str(args.robot),
        "renderer": str(args.renderer),
        "depth_profile": str(args.depth_profile),
        "episodes_requested": int(target_eps),
        "episodes_attempted": int(attempted_episodes),
        "episodes_collected": len(collected_episodes),
        "episodes_succeeded": n_succ,
        "seed_policy": "start_seed + trial_index",
        "trials": trial_plan.summary(),
        "episode_outcomes": episode_outcomes,
        "total_frames": int(sum(ep.length for ep in collected_episodes)),
        "episode_0_steps": len(ep0_scene_frames),
        "episode_0_success": bool(ep0_success),
        "fps": fps,
        "sensed_keys": sorted(ep_sensed_records[0].keys()) if ep_sensed_records else [],
        "hdf5_path": str(h5_path),
        "zarr_path": str(zarr_path),
        "video_silent": str(silent_mp4),
        "geometry_3d": geom_stats,
        "tactile": tactile_stats,
        "audio": audio_stats,
        "elapsed_s": round(time.monotonic() - t_start, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tag = "PARTIAL" if is_partial else "DONE"
    print(
        f"[sensetwin.collect] {tag} in {summary['elapsed_s']}s | collected={len(collected_episodes)}/{target_eps} "
        f"(attempted={attempted_episodes}, succeeded={n_succ}, frames={summary['total_frames']}) -> {out_dir / 'summary.json'}",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.list_tasks:
        from sensetwin.envs.registry import task_ids

        for tid in task_ids():
            suffix = "  [max_num_envs=1]" if tid in _SINGLE_ENV_SONIC_TASKS else ""
            print(f"{tid}{suffix}")
        return 0
    try:
        summary = run_multimodal_lab(args)
    except ValueError as exc:
        print(f"[sensetwin.collect] ERROR: {exc}", file=sys.stderr)
        return 2
    if args.only_success and summary.get("episodes_collected", 0) < int(args.episodes):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
