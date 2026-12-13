"""Shared host retarded-window contracts for friction gain backends."""
from __future__ import annotations

import numpy as np

from test_forced_device import _case
from sensetwin.sensors.audio.pbr_engine.render.friction_windows import (
    bank_window_span, local_drive, prepare_bank_window, prepare_host_window,
    window_for_span,
)


def test_host_window_separates_output_from_propagation_history():
    case = _case()
    bounds = bank_window_span(
        case.bank, case.drive, case.offset, case.n, listener=case.listener)
    window = prepare_host_window(
        case.bank, case.drive, case.offset, case.n, listener=case.listener)

    assert bounds == (window.start, window.stop, window.margin)
    assert case.offset + 8 <= window.start < case.offset + 96
    assert window.stop == case.offset + 96 + 288
    assert window.margin > 0
    assert window.first < window.start
    assert window.trim == window.start - window.first
    poses = window.bank.radiation_source.poses[0]
    assert len(poses) == window.stop - window.first
    assert window.listener_context().positions.shape == (
        window.stop - window.first, 3)


def test_prepared_bank_window_has_no_listener_margin():
    case = _case()
    window = prepare_bank_window(
        case.bank, case.drive, case.offset, case.n)

    assert window.margin == 0
    assert window.first == window.start
    assert window.trim == 0
    assert window.listener is None
    assert len(window.bank.radiation_source.poses[0]) == window.count


def test_host_window_uses_source_offset_and_trim():
    case = _case()
    window = window_for_span(
        case.bank, 96, 160, 24, case.offset, case.listener)
    expected = case.bank.radiation_source.poses[0][window.first - case.offset]

    np.testing.assert_array_equal(
        window.bank.radiation_source.poses[0][0], expected)
    drive = window.drive(case.drive)
    np.testing.assert_array_equal(drive, local_drive(
        case.drive, case.offset, window.start, window.stop))
    real = np.arange(window.count + window.trim)[None, :]
    imag = -real
    trimmed = window.trim_gains(real, imag)
    np.testing.assert_array_equal(trimmed[0], real[:, window.trim:])
    np.testing.assert_array_equal(trimmed[1], imag[:, window.trim:])


def test_host_window_span_clip_preserves_history():
    case = _case()
    window = prepare_host_window(
        case.bank, case.drive, case.offset, case.n,
        listener=case.listener, span=(80, 144))

    assert (window.start, window.stop) == (80, 144)
    assert window.first < window.start
    assert window.listener_context().start_sample == window.first
