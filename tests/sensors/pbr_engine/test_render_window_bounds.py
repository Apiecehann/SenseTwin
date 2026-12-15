"""Render windows skip empty cores and clip the final partial core."""
from dataclasses import dataclass

import numpy as np

from sensetwin.learning.visualization.render_driver import _bounded_window
from sensetwin.sensors.audio.pbr_engine.render.statistical_session import (
    _add_core,
)


def test_render_window_bounds_skip_empty_and_clip_last():
    @dataclass
    class Window:
        start_sample: int
        stop_sample: int

    window = Window(100, 130)
    assert _bounded_window(window, 100) is None
    assert _bounded_window(window, 130) is window
    assert _bounded_window(window, 120).stop_sample == 120


def test_statistical_core_adds_full_sink_slice_to_trimmed_audio():
    audio = np.zeros((2, 30))
    sink = np.zeros((200, 2))
    sink[100:130] = 1.0
    _add_core(audio, sink, 100, 130)
    np.testing.assert_array_equal(audio, np.ones((2, 30)))
