"""The picture half of the tool: the three panels, the darkening, and the scale a weight is drawn on.

A weight on a pixel is only readable beside the frame it is of, so these cases are `figure`, `darken` and
`scale_weight`: the frame, the weight as grey and the frame times the weight; the two ends of the multiplier; and the
three scales ``--normalise`` names, with the out-of-range setting each function refuses. The join the tool exists for
— a recording, the checkpoint it names and the rows attributed through it — is
`tests/tools/test_saliency_from_recording.py`'s; the scene both files build on is `_saliency_from_recording_scene.py`.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rerun")

torch = pytest.importorskip("torch")

from tools.saliency_from_recording import (  # noqa: E402
    LABEL_HEIGHT,
    darken,
    figure,
    scale_weight,
)

from _saliency_from_recording_scene import HEIGHT, WIDTH, _frame


# ------------------------------------------------------------------ the picture


def test_the_figure_is_the_frame_the_weight_and_the_frame_times_the_weight() -> None:
    """Three panels, and the third one is the second one applied to the first — which is the whole point of the tool."""
    pixels = _frame(0)[0]
    weight = np.linspace(0.0, 1.0, HEIGHT * WIDTH, dtype=np.float32).reshape(HEIGHT, WIDTH)
    composite = np.asarray(figure(pixels, weight, view="wrist", floor=0.0, gamma=1.0))
    assert composite.shape == (HEIGHT + LABEL_HEIGHT, 3 * WIDTH + 2 * 6, 3)
    panels = [composite[LABEL_HEIGHT:, start : start + WIDTH] for start in (0, WIDTH + 6, 2 * (WIDTH + 6))]
    assert np.array_equal(panels[0], pixels), "the first panel is the frame as it was recorded"
    grey = np.repeat(np.rint(weight * 255.0).astype(np.uint8)[:, :, None], 3, axis=2)
    assert np.array_equal(panels[1], grey), "the second is the weight itself, in grey"
    assert np.array_equal(panels[2], darken(pixels, weight)), "and the third is the first times the second"


def test_the_darkened_panel_is_the_frame_multiplied_by_the_weight() -> None:
    """Read off the picture rather than from the arrays: the third panel is the first scaled by the grey one."""
    pixels = _frame(1)[0]
    weight = np.random.default_rng(0).random((HEIGHT, WIDTH)).astype(np.float32)
    composite = np.asarray(figure(pixels, weight, view="scene", floor=0.0, gamma=1.0)).astype(np.float64)
    frame = composite[LABEL_HEIGHT:, 2 * (WIDTH + 6) : 3 * WIDTH + 12]
    grey = composite[LABEL_HEIGHT:, WIDTH + 6 : 2 * WIDTH + 6, :1] / 255.0
    assert np.abs(frame - pixels * grey).max() <= 1.0, (
        "the two quantisations — the grey panel's and the product's — differ by at most one level"
    )
    assert frame.mean() < pixels.mean(), "and a weight below one darkens the frame"


def test_a_weight_that_is_flat_leaves_the_frame_alone_and_a_weight_of_nothing_darkens_it_all() -> None:
    """The two end points of the multiplier, which is what makes the middle of it readable."""
    pixels = _frame(2)[0]
    white = np.ones((HEIGHT, WIDTH), dtype=np.float32)
    black = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    assert np.array_equal(darken(pixels, white), pixels)
    assert np.array_equal(darken(pixels, black), np.zeros_like(pixels))
    halved = darken(pixels, black, floor=0.5).astype(np.float64)
    assert np.abs(halved - pixels / 2.0).max() <= 0.5, "a floor of a half halves every pixel, to the nearest level"
    assert float(scale_weight(black).sum()) == 0.0, "an all-zero weight is not a division by zero"


def test_the_scale_a_weight_is_drawn_on_is_the_one_the_caller_asked_for() -> None:
    """``max``, ``mean`` and ``percentile`` are three answers to "what is one, here", and they are all of them flags.

    The weight is the case the percentile exists for: one pixel twenty times brighter than the other ninety-nine, which
    ``max`` lets set the scale for the whole frame and the 99th percentile does not.
    """
    weight = np.concatenate([np.full(99, 0.1, dtype=np.float32), np.array([2.0], dtype=np.float32)]).reshape(10, 10)
    scaled = scale_weight(weight, normalise="max")
    assert float(scaled.max()) == pytest.approx(1.0)
    assert float(scaled[0, 0]) == pytest.approx(0.05)
    assert float(scale_weight(weight, normalise="mean").max()) == pytest.approx(1.0)
    assert float(scale_weight(weight, normalise="percentile", percentile=99.0)[0, 0]) > 0.8
    assert float(scale_weight(weight, normalise="percentile", percentile=98.0)[0, 0]) == pytest.approx(1.0), (
        "a percentile below the outlier leaves the flat part at full brightness"
    )
    assert float(scale_weight(weight, normalise="percentile", percentile=50.0).max()) == pytest.approx(1.0)


def test_a_display_setting_this_tool_does_not_know_is_refused() -> None:
    """A scale nobody asked for is a picture nobody can read, so each name is checked where it is used."""
    weight = np.ones((4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="normalisation is one of"):
        scale_weight(weight, normalise="sqrt")
    with pytest.raises(ValueError, match="percentile is in"):
        scale_weight(weight, normalise="percentile", percentile=0.0)
    with pytest.raises(ValueError, match="floor is in"):
        darken(np.zeros((4, 4, 3), dtype=np.uint8), weight, floor=1.5)
    with pytest.raises(ValueError, match="gamma is positive"):
        darken(np.zeros((4, 4, 3), dtype=np.uint8), weight, gamma=0.0)
    with pytest.raises(ValueError, match="same grid"):
        darken(np.zeros((4, 4, 3), dtype=np.uint8), np.ones((2, 2), dtype=np.float32))
