"""Native continuous windows preserve the complete modal RT60 tail."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

import test_friction_parallel as parallel_tests
import test_friction_render as render_tests
from test_friction_render import (
    N, _listener, _observation, _prepare, _renderer, _source, native_lib,
)
from sensetwin.sensors.audio.pbr_engine.render import friction
from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener


def _prepared(native_lib, local=False):
    source = replace(
        _source(local=local), start_s=0.02, end_s=0.06,
        sample_times_s=(0.02, 0.04))
    renderer = _renderer(native_lib)
    return renderer, _prepare(renderer, _observation((source,)))


def _full_drive(item, drive):
    tail = N - item.start - drive.shape[1]
    return np.pad(drive, ((0, 0), (item.start, tail)))


def test_reference_native_prefix_skip_preserves_decay_tail(native_lib):
    renderer, prepared = _prepared(native_lib)
    item = prepared.sources[0]
    plan = item.banks[0]
    expected = friction._render_bank(
        renderer, plan.bank, _full_drive(item, plan.drive), n=N)
    actual = friction._render_bank(
        renderer, plan.bank, plan.drive, n=N, drive_start=item.start)
    np.testing.assert_array_equal(actual, expected)
    assert not np.any(expected[:960])
    assert np.any(expected[2880:])


def test_static_listener_window_preserves_decay_tail(native_lib):
    renderer, prepared = _prepared(native_lib)
    item = prepared.sources[0]
    plan = item.banks[0]
    token = active_listener.set(_listener())
    try:
        expected = friction._render_bank(
            renderer, plan.bank, _full_drive(item, plan.drive), n=N)
        actual = friction._render_bank(
            renderer, plan.bank, plan.drive, n=N, drive_start=item.start)
    finally:
        active_listener.reset(token)
    np.testing.assert_array_equal(actual, expected)
    assert np.any(actual[2880:])


def test_moving_listener_prefix_skip_retains_full_tail(native_lib,
                                                       monkeypatch):
    monkeypatch.setattr(
        render_tests, "_radiation", parallel_tests._aperture_radiation)
    renderer, prepared = _prepared(native_lib, local=True)
    item = prepared.sources[0]
    plan = item.banks[0]
    positions = np.column_stack((
        2.0 + 0.01 * np.arange(N) / N,
        np.zeros(N), np.zeros(N)))
    listener = replace(_listener(), positions=positions, moving=True)
    token = active_listener.set(listener)
    try:
        expected = friction._render_bank(
            renderer, plan.bank, _full_drive(item, plan.drive), n=N)
        actual = friction._render_bank(
            renderer, plan.bank, plan.drive, n=N, drive_start=item.start)
    finally:
        active_listener.reset(token)
    np.testing.assert_array_equal(actual, expected)
    assert np.any(actual[2880:])
