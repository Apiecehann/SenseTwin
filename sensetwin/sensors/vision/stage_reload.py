"""Rebuilding a camera on the USD stage its renderer last exported.

A scene that snapshots the stage into its own runtime — the library RTX backend
does — does not see a USD edit. An authored mesh, a repainted material, a moved
light and a new map all reach a frame only after the stage is exported again.
This module is the camera half of that rebuild: which renderer a run's cameras
read, and how those cameras are re-created on the new scene.

The renderer half belongs to :mod:`sensetwin.sim.backends.ovrtx_renderer`, which
owns the export count and the machine-wide transition window a rebuild shares
with a creation. A caller states one thing — :func:`refresh_stage_views` — after
the edit, and everything that reads the stage follows.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

from sensetwin.sensors.vision.camera import camera_entity_name
from sensetwin.sensors.vision.renderers import RENDERER_OVRTX


def stage_renderer(env: Any, views: Sequence[str]) -> Any | None:
    """Returns the OVRTX renderer these views read, or ``None`` when none does.

    The one lookup a caller that authors geometry into a stage needs: a run
    whose views the Warp tracer draws has no exported stage to author into,
    and a visual that would otherwise draw nothing is skipped.

    Args:
        env: The live environment.
        views: The camera views the caller is about to use [-].

    Returns:
        The renderer instance, or ``None`` when no view renders with ``ovrtx``.
    """
    for view in views:
        camera = env.scene[camera_entity_name(view)]
        renderer = _renderer_of(env, camera)
        if renderer is not None:
            return renderer
    return None


def refresh_stage_views(env: Any) -> None:
    """Re-exports every loaded scene and re-creates the cameras that read it.

    A no-op for a run with no loaded RTX scene: scenery installed before the
    first camera frame, a tracer-only run, and a reset whose draw wrote
    nothing are all this case. When a scene is loaded, every camera that
    read it is invalidated, the scene is closed and rebuilt from the current
    USD, and the cameras are created again — including one discarded frame
    each, so a recorder that reads immediately after does not capture a
    scene that is still streaming.

    Args:
        env: The live environment.
    """
    context = env.scene.sim.render_context
    for renderer in _loaded_renderers(env):
        with renderer.reload_scope():
            _rebuild(env, context, renderer)


def _loaded_renderers(env: Any) -> list[Any]:
    """Returns each loaded OVRTX renderer once, in camera order [-].

    Only the renderers this tier adapts answer ``is_loaded``; a tracer is not
    rebuilt because it draws from its own arrays and never read the stage.
    """
    found: list[Any] = []
    seen: set[int] = set()
    for camera in _cameras(env):
        renderer = _renderer_of(env, camera)
        if renderer is None or id(renderer) in seen:
            continue
        if not getattr(renderer, "is_loaded", False):
            continue
        seen.add(id(renderer))
        found.append(renderer)
    return found


def _cameras(env: Any) -> Iterator[Any]:
    """Yields the scene's camera sensors in scene order."""
    for sensor in env.scene.sensors.values():
        cfg = getattr(sensor, "cfg", None)
        if getattr(cfg, "renderer_cfg", None) is not None:
            yield sensor


def _renderer_of(env: Any, camera: Any) -> Any | None:
    """Returns the renderer a camera reads, or ``None`` for another backend."""
    cfg = camera.cfg.renderer_cfg
    if getattr(cfg, "renderer_type", None) != RENDERER_OVRTX:
        return None
    return env.scene.sim.render_context.get_renderer(cfg)


def _rebuild(env: Any, context: Any, renderer: Any) -> None:
    """Rebuild one renderer's scene and the cameras that were reading it."""
    ready = [
        camera
        for camera in _cameras(env)
        if _renderer_of(env, camera) is renderer and camera.is_initialized
    ]
    for camera in ready:
        camera._invalidate_initialize_callback(None)
    renderer.close()
    context.reset_stage_prepare_flag()
    for camera in ready:
        camera._initialize_callback(None)
    for camera in ready:
        _warm(camera)


def _warm(camera: Any) -> None:
    """Render and discard one frame, past the scene's first-frame load."""
    camera.update(0.0)
    _ = camera.data
