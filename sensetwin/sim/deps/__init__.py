"""Module 01 — Dependencies: the framework's single seam to the third-party stack.

Design: ``docs/01-dependencies``. The finished module owns the runtime profile, the fact probe, the nine
``OSL-VER-*`` checks and ``boot()``. **This package is not that yet.** Today it holds :mod:`deps._upstream` — a lazy
symbol table that resolves the ``isaaclab*`` / ``newton`` / ``warp`` symbols the framework uses on first attribute
access — plus :mod:`deps.frames` (the camera frame conventions), :mod:`deps.visual` (painting a procedural body),
:mod:`deps.models` (a URDF/MJCF becoming USD through a converter rather than an app) and :mod:`deps.ovrtx_renderer`
(the RTX backend as one context for every camera), and nothing is imported at import time.

What matters structurally is that the seam already lives *here* and nowhere else: the dependency-direction rule
("no file outside ``deps/`` imports the stack") is checkable today, and when Module 01 is implemented, ``_upstream``
is deleted while this public surface stays — so no call site changes.
"""

from __future__ import annotations

from typing import Any

from sensetwin.sim.deps._upstream import UpstreamSymbol, available_symbols, resolve_symbol, resolve_upstream, warp_mdp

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

_FRAMES: tuple[str, ...] = ("camera_opengl_from_world", "camera_world_from_opengl")
"""Camera frame conversions, resolved from :mod:`deps.frames` on first use.

Lazy for the same reason the symbol table is: ``deps.frames`` imports numpy, and ``import deps`` is meant to cost
nothing — the module that needs a convention pays for it.
"""

_VISUAL: tuple[str, ...] = (
    "ColouredCuboidCfg",
    "ColouredCylinderCfg",
    "author_display_color",
    "linear_to_srgb",
    "spawn_coloured_cuboid",
    "spawn_coloured_cylinder",
    "srgb_to_linear",
)
"""The paint helpers, resolved from :mod:`deps.visual` on first use.

Lazy for a sharper reason than cost: ``deps.visual`` defines a ``configclass`` *subclass of an upstream spawner config*,
which needs that class at import time, and ``import deps`` resolves nothing.
"""

_RENDERERS: tuple[str, ...] = ("install_ovrtx_backend",)
"""The renderer seam, resolved from :mod:`deps.ovrtx_renderer` on first use.

Lazy for a reason the others do not have: that module imports the RTX backend's own implementation, which imports
``ovrtx`` — a wheel a machine may not have. A run that never names the ``ovrtx`` renderer must not need it, so nothing
here reaches it until something asks for this name.
"""


def __getattr__(name: str) -> Any:
    """Resolves a known upstream symbol lazily (PEP 562), so importing :mod:`deps` costs nothing."""
    if name in _FRAMES:
        import sensetwin.sim.deps.frames as frames

        value = getattr(frames, name)
        globals()[name] = value
        return value
    if name in _VISUAL:
        import sensetwin.sim.deps.visual as visual

        value = getattr(visual, name)
        globals()[name] = value
        return value
    if name in _RENDERERS:
        import sensetwin.sim.deps.ovrtx_renderer as ovrtx_renderer

        value = getattr(ovrtx_renderer, name)
        globals()[name] = value
        return value
    import sensetwin.sim.deps._upstream as _upstream

    try:
        value = getattr(_upstream, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    globals()[name] = value
    return value
