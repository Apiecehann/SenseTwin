"""Capture the Bench preview's observer montage.

The observer frames come from the observer RenderProducts, not from the
scene's camera buffers. The tactile tiles come from the live tactile sensor;
they come from the pad's own frame. This module is the
bridge between the preview loop and the two render producers, and it owns the
montage writer.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from PIL import Image

from .harness_profile import stage, write_frame
from sensetwin.envs.sensed import read_sensed
from sensetwin.envs.sim2real_bench.harness_montage import (
    MontageLayout,
    compose_montage,
    montage_layout,
)
from sensetwin.envs.sim2real_bench.observer_product import (
    ObserverProducts,
    attach_observer_products,
)
from sensetwin.sensors.vision.stage_reload import stage_renderer

__all__ = [
    "ALOHA_PADS",
    "FRANKA_PADS",
    "observer_layout",
    "pad_names",
    "read_preview",
    "read_tactile",
    "save_initial",
    "view_order",
    "write_montage",
    "write_views",
]

FRANKA_PADS: tuple[str, ...] = ("left", "right")
"""The two pads a Franka Robotiq Bench task carries [-]."""

ALOHA_PADS: tuple[str, ...] = (
    "screen_left_l",
    "screen_left_r",
    "screen_right_l",
    "screen_right_r",
)
"""The four pads a bimanual ALOHA Bench task carries [-]."""


def observer_layout(
    env: Any,
    width: int,
    height: int,
) -> MontageLayout:
    """Returns the montage layout for a built environment.

    Args:
        env: The built Bench environment.
        width: One camera tile's width [px].
        height: One camera tile's height [px].

    Returns:
        The layout. It carries every camera view the environment built and
        every pad the task's tactile sensor carries.
    """
    return montage_layout(
        tuple(str(view) for view in env.cfg.sensors.views),
        pad_names(env),
        int(width),
        int(height),
    )


def pad_names(env: Any) -> tuple[str, ...]:
    """Returns the tactile pad names the environment can present [-]."""
    if getattr(env, "visual_tactile", None) is None:
        return ()
    if getattr(env.task, "robot_mode", "") == "aloha_bimanual":
        return ALOHA_PADS
    return FRANKA_PADS


def read_preview(
    env: Any,
    observer: ObserverProducts,
    specs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read diagnostics and observer colours from the same camera batch."""
    renderer = stage_renderer(env, tuple(env.cfg.sensors.views))
    if renderer is None:
        raise RuntimeError(
            "the observer preview needs the OVRTX renderer; these camera "
            "views do not render with it"
        )

    def attach() -> Mapping[str, str]:
        # Camera preparation may export the stage during the sensor read.
        epoch = renderer.export_epoch
        if getattr(renderer, "_sensetwin_observer_epoch", None) != epoch:
            attach_observer_products(renderer, observer)
            renderer._sensetwin_observer_epoch = epoch
        return observer.paths

    with renderer.preview_capture(attach, env.cfg.benchmark_render) as frames:
        sensed = read_sensed(env, specs)
    return sensed, frames


def read_tactile(
    env: Any,
    pair: float,
    pads: Mapping[str, float],
) -> dict[str, Any] | None:
    """Returns the live tactile snapshot the montage presents, or ``None``.

    Args:
        env: The built Bench environment.
        pair: The pair force to hand a task without per-pad forces.
        pads: Per-pad forces, keyed by pad name.

    Returns:
        The tactile read, or ``None`` when the environment has no optical pad.
    """
    if getattr(env, "visual_tactile", None) is None:
        return None
    return env.tactile_read(
        0,
        force_n=max(pads.values(), default=pair),
        pad_forces=dict(pads) or None,
    )


def write_montage(
    state: Any,
    observer: Mapping[str, Any],
    tactile: Mapping[str, Any] | None,
    layout: MontageLayout,
) -> None:
    """Composes and writes one observer frame to the preview's writer.

    Args:
        state: The preview state holding the montage writer.
        observer: One camera frame per view, at the layout's tile size.
        tactile: The tactile snapshot, or ``None`` for a task without pads.
        layout: The montage layout.
    """
    if state.writer is None:
        return
    with stage("montage"):
        frame = compose_montage(
            dict(observer),
            _tactile_frames(tactile),
            layout,
        )
    write_frame(state.writer, frame)


def _tactile_frames(
    snapshot: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Returns each pad's RGB frame from a tactile snapshot."""
    if snapshot is None:
        return None
    pads = snapshot.get("pads") or {
        "left": snapshot["left"],
        "right": snapshot["right"],
    }
    return {
        str(name): pad.frame.rgb
        for name, pad in pads.items()
    }


def view_order(observer):
    if "wrist_left" in observer.paths:
        return ("wrist_left", "scene", "wrist_right")
    return ("scene", "wrist")


def save_initial(frames, order, output):
    Image.fromarray(frames["scene"]).save(output / "keyframe_start.png")
    initial = [frames[view] for view in order]
    strip = Image.fromarray(np.concatenate(initial, axis=1))
    strip.save(output / "keyframe_multiview_start.png")
    if "wrist" in frames:
        wrist = Image.fromarray(frames["wrist"])
        wrist.save(output / "keyframe_wrist_start.png")


def write_views(state, frames):
    if state.writer is None:
        return
    # Keep the settled first pose aligned with the first driver sample.
    if state.ready_frames is not None:
        frames, state.ready_frames = state.ready_frames, frames
    _write_strip(state, frames)


def _write_strip(state, frames):
    images = []
    for view, stream in state.view_writers.items():
        image = frames[view][..., :3]
        write_frame(stream, image)
        images.append(image)
    with stage("camera_strip"):
        strip = np.concatenate(images, axis=1)
    write_frame(state.camera_strip, strip)
