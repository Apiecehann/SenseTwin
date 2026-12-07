"""Read the observer RenderProducts from the shared native OVRTX renderer.

The observer channel does not own a renderer. It steps the native renderer the
benchmark environment already built, for the products authored under
``/SenseTwinObserver``, and maps their LDR colour to the host. The scene, object
poses and camera bindings stay where the dataset channel put them.

This is the only read-side code the observer channel adds. It uses the public
``ovrtx`` step and output mapping; it does not change the renderer's product
statement after the stage has been loaded.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

__all__ = ["OBSERVER_DELTA_TIME", "render_observer"]

OBSERVER_DELTA_TIME: float = 1.0 / 30.0
"""Seconds one observer step advances [-]."""

_PRODUCT_ATTEMPTS: int = 4
"""How many steps the first observer frame may take to publish its colour."""


def render_observer(
    renderer: Any,
    products: Mapping[str, str],
    render_cfg: Any,
) -> dict[str, np.ndarray]:
    """Steps the native renderer for the observer products and reads them.

    Args:
        renderer: The environment's OVRTX renderer; it exposes the native
            ``ovrtx.Renderer`` through ``native``.
        products: View name to observer RenderProduct path.
        render_cfg: The benchmark render statement, whose sample count decides
            how many native steps one frame needs.

    Returns:
        One ``(height, width, 3)`` uint8 frame per view.

    Raises:
        RuntimeError: If the renderer has no native renderer, or a product
            publishes no LDR colour after the allowed attempts.
    """
    native = getattr(renderer, "native", None)
    if native is None:
        raise RuntimeError(
            "the observer channel needs an OVRTX renderer; this run has none"
        )
    if render_cfg.reset_per_frame:
        native.reset(time=0.0)
    paths = set(products.values())
    outputs = None
    for _ in range(_PRODUCT_ATTEMPTS):
        for _ in range(int(render_cfg.steps_per_frame())):
            outputs = native.step(
                render_products=paths,
                delta_time=OBSERVER_DELTA_TIME,
            )
        if outputs is not None and _has_colour(outputs, products):
            break
    if outputs is None:
        raise RuntimeError("the observer renderer produced no frame")
    return {
        view: _colour_of(outputs, path)
        for view, path in products.items()
    }


def _has_colour(outputs: Any, products: Mapping[str, str]) -> bool:
    """Whether every product published at least one frame."""
    for path in products.values():
        try:
            frames = outputs[path].frames
        except (KeyError, AttributeError):
            return False
        if not frames or not _colour_key(frames[-1]):
            return False
    return True


def _colour_of(outputs: Any, path: str) -> np.ndarray:
    """Maps one product's last LDR colour to a host uint8 frame."""
    import ovrtx

    frame = outputs[path].frames[-1]
    key = _colour_key(frame)
    if key is None:
        raise RuntimeError(
            f"observer product {path!r} published no LdrColor; its render "
            "vars are " + ", ".join(sorted(frame.render_vars))
        )
    mapped = frame.render_vars[key].map(device=ovrtx.Device.CPU)
    try:
        return np.from_dlpack(mapped).copy()[..., :3]
    finally:
        mapped.unmap()


def _colour_key(frame: Any) -> str | None:
    """Returns the render variable that carries LDR colour, if any."""
    return next(
        (name for name in frame.render_vars if "LdrColor" in name),
        None,
    )
