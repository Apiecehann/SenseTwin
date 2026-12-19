"""Copy LDR colours from shared or standalone observer submissions."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sensetwin.sim.backends.ovrtx_step import _JointStep, _StepStalled

__all__ = ["OBSERVER_DELTA_TIME", "render_observer"]

OBSERVER_DELTA_TIME: float = 1.0 / 30.0
"""Seconds one observer step advances [-]."""

_PRODUCT_ATTEMPTS: int = 4
"""How many steps the first observer frame may take to publish its colour."""


@dataclass
class _Preview:
    """Serve a scoped request once, binding to the current scene export."""

    attach: Callable[[], Mapping[str, str]]
    render_cfg: Any
    frames: dict[str, np.ndarray] = field(default_factory=dict)

    @contextmanager
    def batch(self, renderer: Any) -> Iterator[None]:
        """Attach before publication and finish after sensor readback."""
        products = self.attach()
        native = renderer.native
        joint = _JointStep(set(products.values()), OBSERVER_DELTA_TIME)
        native.joint = joint
        try:
            yield
        finally:
            native.joint = None
        if joint.outputs is None:
            raise RuntimeError("preview requires a synchronous sensor step")
        self.frames.update(
            _finish(renderer, products, self.render_cfg, joint.outputs)
        )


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
    return _finish(renderer, products, render_cfg)


def _finish(
    renderer: Any,
    products: Mapping[str, str],
    render_cfg: Any,
    outputs: Any = None,
) -> dict[str, np.ndarray]:
    paths = set(products.values())
    steps = int(render_cfg.steps_per_frame())
    remaining = steps - int(outputs is not None)
    for _ in range(_PRODUCT_ATTEMPTS):
        outputs = _iterate(renderer, paths, remaining, outputs)
        missing = _unpublished(outputs, paths)
        if not missing:
            return {
                view: _colour_of(outputs, path)
                for view, path in products.items()
            }
        remaining = steps
    raise RuntimeError(
        f"observer products {missing!r} published no LdrColor after "
        f"{_PRODUCT_ATTEMPTS} attempts"
    )


def _iterate(
    renderer: Any, paths: set[str], steps: int, outputs: Any
) -> Any:
    for _ in range(steps):
        outputs = _step(renderer, paths)
    return outputs


def _unpublished(outputs: Any, paths: set[str]) -> list[str]:
    return [
        f"{path}: {reason}"
        for path in sorted(paths)
        if (reason := _missing_colour(outputs, path)) is not None
    ]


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
    try:
        product = outputs[path]
    except (KeyError, TypeError):
        return "missing product"
    return _missing_frame(getattr(product, "frames", None))


def _missing_frame(frames: Any) -> str | None:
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
