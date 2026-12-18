"""Frame, point-cloud and tactile capture for Bench previews."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sensetwin.envs.sensed import capture_multiview_3d


def capture_visuals(
    env: Any,
    state: Any,
    sensed: dict[str, dict[str, Any]],
    output: Path,
    step: int,
    *,
    pair: float,
    pads: dict[str, float],
    tactile: dict[str, Any] | None = None,
) -> None:
    """Captures keyframes and periodic 3D/tactile snapshots.

    The montage writer is fed by the observer frame, not here: this function
    keeps the preview's keyframe and diagnostic artifacts, whose pictures are
    the scene's own renders.
    """
    frame = sensed["camera:scene"]["values"][0].astype(
        np.uint8,
        copy=False,
    )
    _capture_keyframes(env, state, sensed, frame, output, step)
    if not _tactile_due(env, step):
        return
    snapshot = tactile if tactile is not None else env.tactile_read(
        0,
        force_n=max(pads.values(), default=pair),
        pad_forces=pads or None,
    )
    _capture_tactile(env, state, snapshot, output)


def _capture_keyframes(
    env: Any,
    state: Any,
    sensed: dict[str, dict[str, Any]],
    frame: np.ndarray,
    output: Path,
    step: int,
) -> None:
    if step == 0 and getattr(state, "ready_frames", None) is None:
        Image.fromarray(frame).save(output / "keyframe_start.png")
    if step == state.total_steps // 2:
        Image.fromarray(frame).save(output / "keyframe_mid.png")
    pc_step = getattr(env.task, "pc_capture_step", None)
    if step == (state.total_steps // 2 if pc_step is None else pc_step):
        _, cloud, _ = capture_multiview_3d(env, sensed=sensed)
        state.pointcloud_count = int(cloud.num_points)
        np.savez_compressed(
            output / "pointcloud_3d.npz",
            points_xyz=cloud.xyz,
            points_rgb=cloud.rgb,
        )
    elif step == state.total_steps - 2:
        Image.fromarray(frame).save(output / "keyframe_end.png")


def _tactile_due(env: Any, step: int) -> bool:
    return env.visual_tactile is not None and step % 3 == 0


def _capture_tactile(
    env: Any,
    state: Any,
    snapshot: dict[str, Any],
    output: Path,
) -> None:
    all_pads = list(snapshot["pads"].values())
    peak = max(
        pad.diagnostics.metrics["peak_mm"] for pad in all_pads
    )
    area = sum(
        pad.diagnostics.metrics["area_mm2"] for pad in all_pads
    )
    active = sum(
        pad.diagnostics.metrics["peak_mm"] > 0.08
        for pad in all_pads
    )
    score = peak * 10.0 + active * 3.5 + area * 0.02
    state.tactile_forces.append(
        max(
            (
                pad.diagnostics.metrics["force_n"]
                for pad in all_pads
            ),
            default=0.0,
        )
    )
    state.indents.append(peak)
    state.areas.append(area)
    if score <= state.best_score:
        return
    state.best_score = score
    state.best_tactile = snapshot
    env.visual_tactile.render_tactile_panel(
        snapshot,
        output / "keyframe_tactile.png",
        title=env.task.task_id,
    )


def entity_positions(env: Any) -> dict[str, np.ndarray]:
    """Returns each dynamic Bench entity's world position."""
    positions = {}
    for name in env.scene.benchmark_entity_names:
        entity = env.scene[name]
        if hasattr(entity, "data") and hasattr(
            entity.data,
            "root_link_pose_w",
        ):
            positions[name] = (
                entity.data.root_link_pose_w.torch[0, :3]
                .detach()
                .cpu()
                .numpy()
                .copy()
            )
    return positions


def object_speed(
    env: Any,
    previous: dict[str, np.ndarray],
) -> float:
    """Returns peak entity speed for the current control interval."""
    speed = float(env.context(0).custom_speed)
    for name, old in previous.items():
        current = (
            env.scene[name]
            .data.root_link_pose_w.torch[0, :3]
            .detach()
            .cpu()
            .numpy()
        )
        speed = max(
            speed,
            float(np.linalg.norm(current - old) * 30.0),
        )
        previous[name] = current.copy()
    return speed


def force_peaks(
    env: Any,
) -> tuple[dict[str, float], dict[str, float]]:
    """Returns per-pair and per-pad force peaks."""
    contacts = env.contact_forces()
    pair = {
        name: float(values[0].item())
        for name, values in contacts["pair"].items()
    }
    pads = {
        name: float(values[0].item())
        for name, values in contacts["pad"].items()
    }
    return pair, pads


def activity(ctx: Any, force: float, speed: float, slip: float = 0.0) -> float:
    """Returns measured activity, allowing scripted amplification."""
    del force, speed
    measured = float(slip)
    if measured <= 0.0:
        return 0.0
    return min(1.0, max(0.0, measured, float(ctx.custom_activity)))
