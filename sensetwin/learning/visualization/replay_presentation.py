"""Native-resolution presentation of recorded poses; never a replacement dataset."""
from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from sensetwin.learning.recording.schema import RecordingError
from sensetwin.learning.visualization.replay_render_reader import declared_views, frame_views, pose_bodies
from sensetwin.learning.visualization.replay_render_scene import _draw_frames, _sensors, _write_poses
from sensetwin.learning.visualization.gallery import outcome_of, trial_stem, write_gallery


def presentation_cameras(cfg, long_edge):
    """Keep each lens and placement, increasing only its pixel grid at the same aspect."""
    if long_edge < 2 or long_edge % 2:
        raise ValueError("--render-long-edge must be a positive even pixel count of at least 2")
    mounts = {mount.name: mount for mount in cfg.sensors.resolved_mounts()}
    dimensions = {}
    entries = []
    for entry in cfg.sensors.entries:
        if entry.kind != "camera":
            entries.append(entry)
            continue
        mount = mounts[entry.name]
        ratio = long_edge / max(mount.width, mount.height)
        width, height = round(mount.width * ratio), round(mount.height * ratio)
        if width < 2 or height < 2 or width % 2 or height % 2:
            raise ValueError(f"{entry.name}: aspect-preserving H.264 output needs even dimensions; got {width}x{height}")
        if width * mount.height != height * mount.width:
            raise ValueError(f"{entry.name}: requested long edge does not preserve the source aspect ratio exactly")
        dimensions[entry.name] = {"source": [mount.width, mount.height], "render": [width, height]}
        entries.append(replace(entry, width=width, height=height, role="record"))
    cfg.sensors.entries = tuple(entries)
    cfg.sensors.record_samples = False
    return dimensions


def episode_rows(recording, rows):
    """Select complete, recorded episodes without inventing a result for a truncated preview."""
    selected = []
    for episode, event in enumerate(recording.events):
        end = int(np.searchsorted(recording.steps, event.step)) + 1
        start = end - int(event.length)
        if start < 0 or end > recording.rows or recording.steps[end - 1] != event.step:
            raise RecordingError("episode closing does not fit the recorded step timeline")
        if end > rows:
            continue
        outcome = outcome_of(success=event.success, terminated=event.extra.get("terminated", False))
        seed = event.extra.get("seed")
        selected.append((start, end, event, {
            "stem": trial_stem(seed, episode=episode, outcome=outcome),
            "outcome": outcome, "seed": seed, "episode": episode, "env": event.env_id,
            "trial": event.extra.get("trial"), "steps": event.length,
            "success": event.success, "files": {}, "bytes": {},
        }))
    return selected


def presentation_source_views(recording, cfg, task_class):
    """Validate the collected contract before adding presentation-only cameras."""
    source_spec = task_class(cfg).spec
    state_only = bool(recording.identity.get("cameras", {}).get("state_only", False))
    if state_only:
        expected = recording.identity.get("geometry_hash")
        if not expected or expected != source_spec.geometry_hash():
            raise RecordingError("state-only presentation requires the original task geometry hash")
        views = list(declared_views(recording))
        available = {entry.name for entry in cfg.sensors.entries if entry.kind == "camera"}
        if not views or set(views) - available:
            raise RecordingError("state-only presentation requires every declared camera view in the source sheet")
        return views
    expected = recording.identity.get("spec_hash")
    if not expected or expected != source_spec.spec_hash():
        raise RecordingError("presentation requires the original task/sensor config and matching source spec_hash")
    views = list(frame_views(recording))
    if not views:
        raise RecordingError("presentation requires recorded frames or an explicit state-only camera declaration")
    return views


def select_presentation_views(cfg, available, requested=None):
    """Select only presentation cameras, after validating the original source."""
    if requested is None:
        return list(available)
    views = list(requested)
    if not views or len(set(views)) != len(views):
        raise ValueError("presentation view selection must be nonempty and unique")
    missing = set(views) - set(available)
    if missing:
        raise ValueError(f"unknown presentation views {sorted(missing)}; available: {list(available)}")
    cfg.sensors.entries = tuple(entry for entry in cfg.sensors.entries
                                if entry.kind != "camera" or entry.name in views)
    return views


def render_presentation(recording, cfg, env_type, *, out, rows, long_edge, crf, warmup_frames,
                        presentation_config=None, presentation_views=None):
    """Render the source trajectory into MP4s with its own frame rate and episode outcomes."""
    from isaaclab_newton.physics.newton_manager import NewtonManager

    if not 0 <= crf <= 51:
        raise ValueError("--crf must be in [0, 51]")
    # Validate the unchanged source sheet before explicitly changing the observation grid.
    expected = recording.identity.get("spec_hash")
    views = presentation_source_views(recording, cfg, env_type.task_class)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"presentation output must be empty: {out}")
    from sensetwin.learning.visualization.replay_presentation_config import add_presentation_cameras, apply_presentation_shadows, read_presentation_config
    profile = read_presentation_config(presentation_config) if presentation_config else None
    source_views = views.copy()
    if profile:
        add_presentation_cameras(cfg, profile)
        views += [camera.name for camera in profile.cameras]
    views = select_presentation_views(cfg, views, presentation_views)
    dimensions = presentation_cameras(cfg, long_edge)
    if profile:
        for camera in profile.cameras:
            if camera.name in dimensions:
                dimensions[camera.name]["source"] = None
    missing = set(views) - set(dimensions)
    if missing:
        raise RecordingError(f"source camera views are missing: {sorted(missing)}")
    rows = min(rows, recording.rows)
    if rows < 1:
        raise ValueError("presentation needs at least one recorded row")
    episodes = episode_rows(recording, rows)
    preview = rows < recording.rows and not episodes
    if not episodes and not preview:
        raise RecordingError("recording holds no complete episode to present")
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    env = env_type(cfg)
    rendered = 0
    try:
        apply_presentation_shadows(env, views, bool(profile and profile.shadows))
        sensors = _sensors(env, views)
        types = {view: ("rgb",) for view in views}
        bodies = pose_bodies(recording)
        segments = episodes if not preview else [(0, rows, None, {
            "stem": "preview", "env": 0, "files": {}, "bytes": {},
        })]
        for start, end, event, entry in segments:
            writers = {}
            try:
                for view in views:
                    name = f"{entry['stem']}-{view}.mp4"
                    entry["files"][view] = name
                    writers[view] = imageio.get_writer(
                        str(out / name), fps=float(recording.fps), codec="libx264", quality=None,
                        macro_block_size=1, ffmpeg_params=["-crf", str(crf), "-preset", "medium"],
                    )
                for row in range(start, end):
                    _write_poses(env, recording, row, bodies)
                    NewtonManager.forward()
                    if row == start:
                        for _ in range(warmup_frames):
                            _draw_frames(env, sensors, types)
                    frames = _draw_frames(env, sensors, types)
                    for view, batch in frames.items():
                        rgb = batch["rgb"][int(entry["env"])]
                        if hasattr(rgb, "cpu"):
                            rgb = rgb.cpu().numpy()
                        rgb = np.asarray(rgb, dtype=np.uint8)
                        width, height = dimensions[view]["render"]
                        if rgb.shape != (height, width, 3):
                            raise RecordingError(f"renderer returned {rgb.shape}, expected {(height, width, 3)}")
                        writers[view].append_data(rgb)
                        if row == start:
                            Image.fromarray(rgb).save(out / f"{entry['stem']}-{view}.png")
                    rendered += 1
                    if rendered % 100 == 0:
                        print(f"[presentation] rendered {rendered} rows in {time.perf_counter()-started:.1f}s", flush=True)
            finally:
                for writer in writers.values():
                    writer.close()
            entry["fps"] = float(recording.fps)
            entry["posters"] = {view: f"{entry['stem']}-{view}.png" for view in views}
            entry["view_labels"] = {view: ("Close-up" if view == "closeup" else view) for view in views}
            entry["bytes"] = {view: (out / name).stat().st_size for view, name in entry["files"].items()}
        if not preview:
            write_gallery(out, [entry for _, _, _, entry in episodes],
                          title=f"Native {long_edge}px replay — {recording.schema.task}",
                          note="Re-rendered recorded poses at native resolution, 1x playback. Model inputs and outcomes are unchanged. These MP4s are presentation, not new sensor data.",
                          source=str(recording.path))
        with Path(recording.path).open("rb") as stream:
            source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = {
            "source": str(recording.path), "source_spec_hash": expected,
            "source_geometry_hash": recording.identity.get("geometry_hash"),
            "source_camera_mode": ("declared" if recording.identity.get("cameras", {}).get("state_only") else "recorded"),
            "source_sha256": source_hash,
            "source_views": source_views,
            "requested_presentation_views": list(presentation_views) if presentation_views is not None else None,
            "rendered_views": views,
            "presentation_config": asdict(profile) if profile else None,
            "camera_entries": [asdict(entry) for entry in cfg.sensors.entries if entry.kind == "camera"],
            "dimensions": dimensions, "fps": float(recording.fps), "rendered_rows": rendered,
            "wall_s": time.perf_counter() - started, "preview": preview,
            "codec": "libx264", "crf": crf, "warmup_frames": warmup_frames,
            "physics": "recorded poses and forward kinematics; no simulation steps during replay",
            "sensor_data": "original recording unchanged; presentation frames are not model observations",
            "renderer": {view: cfg.sensors.backend_of(view).name for view in views},
            "cameras": {mount.name: mount.lens.to_dict() for mount in cfg.sensors.resolved_mounts()},
        }
        (out / "presentation.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"[presentation] {rendered} rows -> {out}", flush=True)
        return manifest
    finally:
        env.close()
