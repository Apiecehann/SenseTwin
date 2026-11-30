"""How a weight becomes a picture: the scale it is drawn on, the frame darkened by it, and the figure that shows both.

A weight is in the units of the score's change per pixel, which is not a picture, so how it is scaled is a decision
the caller makes and this module applies; the numbers a person reads off a weight are here too, because a picture's
darkness is worth a number beside it. The three scales themselves are described in the tool's own module docstring
(`tools/saliency_from_recording`), which is what ``NORMALISATIONS`` says to read.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from visualization.software import side_by_side


PANEL_PARTS: tuple[str, ...] = ("input", "weight", "x weight")
"""The three panels of a figure, left to right [-]: what the model saw, what it weighed, and what is left of it."""

NORMALISATIONS: tuple[str, ...] = ("percentile", "mean", "max")
"""How a weight becomes a multiplier in ``[0, 1]`` [-]. See the module docstring; ``percentile`` is the default."""

BACKGROUND: tuple[int, int, int] = (28, 30, 34)
"""The label strips' colour [-], the dark grey `visualization.software` frames its own drawings on."""

LABEL_HEIGHT: int = 16
"""Height of a panel's label strip [px]."""

QUARTER: float = 0.25
"""Where "how much of the frame did it ignore" is cut [-]: the fraction of pixels below a quarter of the peak weight."""


def scale_weight(weight: Any, *, normalise: str = "percentile", percentile: float = 99.0) -> np.ndarray:
    """Returns a weight as a multiplier in ``[0, 1]``, on the scale the caller asked for.

    Args:
        weight: ``(height, width)``, non-negative.
        normalise: One of :data:`NORMALISATIONS`.
        percentile: Which percentile sets the scale when ``normalise`` is ``percentile``.

    Returns:
        The same shape, in ``[0, 1]``. An all-zero weight — a camera nothing in the answer depended on — is all zeros
        rather than a division by zero, which is what a frame multiplied by it should look like: dark.

    Raises:
        ValueError: If ``normalise`` is not one of :data:`NORMALISATIONS`, or the percentile is outside ``(0, 100]``.
    """
    if normalise not in NORMALISATIONS:
        raise ValueError(f"a normalisation is one of {list(NORMALISATIONS)}; got {normalise!r}")
    if not 0.0 < float(percentile) <= 100.0:
        raise ValueError(f"a percentile is in (0, 100]; got {percentile}")
    values = np.asarray(weight, dtype=np.float32)
    if normalise == "max":
        scale = float(values.max())
    elif normalise == "mean":
        scale = float(values.mean())
    else:
        scale = float(np.percentile(values, float(percentile)))
    if scale <= 0.0:
        return np.zeros_like(values)
    return np.clip(values / scale, 0.0, 1.0)


def darken(pixels: np.ndarray, weight: np.ndarray, *, floor: float = 0.0, gamma: float = 1.0) -> np.ndarray:
    """Returns a frame with its ignored pixels darkened by the weight.

    Args:
        pixels: ``(height, width, 3)`` uint8 — one camera's frame.
        weight: ``(height, width)`` in ``[0, 1]``.
        floor: What the least-weighted pixel is multiplied by [-], in ``[0, 1]``: ``0`` is black and ``1`` leaves the
            frame alone whatever the weight says.
        gamma: Exponent applied to the weight before the multiplier is built [-]; below one lifts the mid-tones and above
            one pushes them down.

    Returns:
        The same shape and dtype, with every pixel scaled by ``floor + (1 - floor) * weight ** gamma``.

    Raises:
        ValueError: If the floor is outside ``[0, 1]``, the gamma is not positive, or the two arrays disagree in shape.
    """
    if not 0.0 <= float(floor) <= 1.0:
        raise ValueError(f"a floor is in [0, 1]; got {floor}")
    if float(gamma) <= 0.0:
        raise ValueError(f"a gamma is positive; got {gamma}")
    frame = np.asarray(pixels)
    scaled = np.asarray(weight, dtype=np.float32)
    if frame.shape[:2] != scaled.shape:
        raise ValueError(
            f"a frame is {frame.shape[:2]} and its weight is {scaled.shape}; a weight is of the pixels it was computed "
            f"from, so the two have to be the same grid"
        )
    multiplier = float(floor) + (1.0 - float(floor)) * np.power(np.clip(scaled, 0.0, 1.0), float(gamma))
    return np.clip(np.rint(frame.astype(np.float32) * multiplier[:, :, None]), 0.0, 255.0).astype(np.uint8)


def figure(pixels: np.ndarray, weight: np.ndarray, *, view: str, floor: float, gamma: float) -> Image.Image:
    """Returns the three-panel figure of one frame: what it saw, what it weighed, and what is left of it.

    Args:
        pixels: ``(height, width, 3)`` uint8.
        weight: ``(height, width)`` in ``[0, 1]``.
        view: The camera's name, drawn on each panel.
        floor: Passed to :func:`darken` [-].
        gamma: Passed to :func:`darken` [-].

    Returns:
        A PIL image, the three panels side by side at their own height plus a label strip above each.
    """
    grey = np.rint(np.clip(weight, 0.0, 1.0) * 255.0).astype(np.uint8)
    panels = []
    for part, array in (
        (PANEL_PARTS[0], np.asarray(pixels)),
        (PANEL_PARTS[1], np.repeat(grey[:, :, None], 3, axis=2)),
        (PANEL_PARTS[2], darken(pixels, weight, floor=floor, gamma=gamma)),
    ):
        image = Image.fromarray(array, mode="RGB")
        composed = Image.new("RGB", (image.width, image.height + LABEL_HEIGHT), BACKGROUND)
        ImageDraw.Draw(composed).rectangle([0, 0, image.width, LABEL_HEIGHT], fill=BACKGROUND)
        ImageDraw.Draw(composed).text((4, 3), f"{view} · {part}", fill=(235, 235, 235))
        composed.paste(image, (0, LABEL_HEIGHT))
        panels.append(composed)
    return side_by_side(panels, gap=6)


def _weight_numbers(weight: np.ndarray) -> dict[str, float]:
    """Returns the numbers a person reads off a weight map, rather than the pixels of it."""
    values = np.asarray(weight, dtype=np.float64)
    scale = float(values.max()) or 1.0
    return {
        "max": float(values.max()),
        "mean": float(values.mean()),
        "p99": float(np.percentile(values, 99.0)),
        "ignored_fraction": float((values < QUARTER * scale).mean()),
    }
