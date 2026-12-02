"""The framework's lazy seam to simulation and rendering backends."""

from __future__ import annotations

from typing import Any

from sensetwin.sim.backends._upstream import (
    UpstreamSymbol,
    available_symbols,
    resolve_symbol,
    resolve_upstream,
    warp_mdp,
)

__all__ = [
    "ColouredCuboidCfg",
    "ColouredCylinderCfg",
    "UpstreamSymbol",
    "author_display_color",
    "available_symbols",
    "camera_opengl_from_world",
    "camera_world_from_opengl",
    "install_ovrtx_backend",
    "resolve_symbol",
    "resolve_upstream",
    "spawn_coloured_cuboid",
    "spawn_coloured_cylinder",
    "warp_mdp",
]

_FRAMES = ("camera_opengl_from_world", "camera_world_from_opengl")
_VISUAL = (
    "ColouredCuboidCfg",
    "ColouredCylinderCfg",
    "author_display_color",
    "linear_to_srgb",
    "spawn_coloured_cuboid",
    "spawn_coloured_cylinder",
    "srgb_to_linear",
)
_RENDERERS = ("install_ovrtx_backend",)


def __getattr__(name: str) -> Any:
    """Resolves a known backend symbol lazily."""
    if name in _FRAMES:
        from sensetwin.sim.backends import frames

        return _cache(name, frames)
    if name in _VISUAL:
        from sensetwin.sim.backends import visual

        return _cache(name, visual)
    if name in _RENDERERS:
        from sensetwin.sim.backends import ovrtx_renderer

        return _cache(name, ovrtx_renderer)
    from sensetwin.sim.backends import _upstream

    try:
        return _cache(name, _upstream)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


def _cache(name: str, module: Any) -> Any:
    value = getattr(module, name)
    globals()[name] = value
    return value
