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

from sensetwin.sim.backends.ovrtx_step import _StepStalled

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
            outputs = _step(renderer, paths)
        missing = [
            f"{path}: {reason}"
            for path in sorted(paths)
            if (reason := _missing_colour(outputs, path)) is not None
        ]
        if not missing:
            break
    else:
        raise RuntimeError(
            f"observer products {missing!r} published no LdrColor after "
            f"{_PRODUCT_ATTEMPTS} attempts"
        )
    return {
        view: _colour_of(outputs, path)
        for view, path in products.items()
    }


def _step(renderer: Any, paths: set[str]) -> Any:
    kwargs = {}
    if getattr(renderer, "_use_ovstage", False):
        ordinal = renderer._current_ordinal
        renderer.backend.stage.advance_write_floor(ordinal=ordinal).wait()
        renderer._current_ordinal += 1
        kwargs["ordinal"] = ordinal
    try:
        return renderer.native.step(
            render_products=paths, delta_time=OBSERVER_DELTA_TIME, **kwargs
        )
    except _StepStalled as error:
        raise RuntimeError(str(error)) from error


def _missing_colour(outputs: Any, path: str) -> str | None:
    """Describe what the last step published for an incomplete product."""
    if outputs is None:
        return "missing product"
    try:
        frames = outputs[path].frames
    except KeyError:
        return "missing product"
    except AttributeError:
        return "no frames"
    if not frames:
        return "no frames"
    if _colour_key(frames[-1]) is None:
        return f"render vars {sorted(frames[-1].render_vars)}"
    return None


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
