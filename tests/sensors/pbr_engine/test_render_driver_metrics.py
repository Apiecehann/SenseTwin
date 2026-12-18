"""Measured-source active-window classification and session aggregation."""
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.learning.visualization.render_driver import _render_one
from sensetwin.learning.visualization.render_driver_metrics import (
    active_friction,
)
from sensetwin.sensors.audio.pbr_engine.render.metrics import MetricsReducer
from fixtures import observation
from tests.sensors.pbr_engine.test_statistical_friction import _chunk, _row


def _window(*chunks):
    return SimpleNamespace(friction_chunks=chunks)


def _applied_window(start, count, *chunks):
    return SimpleNamespace(
        start_sample=start, stop_sample=start + count,
        pre_roll_start_sample=0, observation=observation("wood"), events=(),
        friction_chunks=chunks,
    )


def _session(samples):
    return SimpleNamespace(
        friction_mode="statistical", statistical_friction=False,
        render_window=lambda *_args, **_kwargs: samples.pop(0).copy(),
        metrics=MetricsReducer(), renderer=SimpleNamespace(_energy_cursor={}),
        _energy_cursor={}, state_checksum="state", position=0, event_count=0,
        friction_chunk_count=0, contact_event_count=0, push_onset_count=0,
        modal_state={},
    )


def test_empty_chunks_or_rows_are_not_active_friction():
    empty = SimpleNamespace(rows=())
    assert not active_friction(_window())
    assert not active_friction(_window(empty))


def test_zero_power_row_is_not_active_friction():
    row = _row(power=0.0, force=0.01)
    assert not active_friction(_window(_chunk((row,))))


@pytest.mark.parametrize("kind", ["rolling", "spin"])
def test_angular_work_without_slip_is_active(kind):
    row = _row(speed=0., force=0., power=1.e-4)
    setattr(row, kind + "_power_w", row.power_w)
    setattr(row, kind + "_speed_rad_s", 2.)
    assert active_friction(_window(_chunk((row,))))
    setattr(row, kind + "_power_w", 0.)
    row.power_w = 0.
    assert not active_friction(_window(_chunk((row,))))


def test_positive_load_slip_power_and_force_are_active_friction():
    row = _row(start=0.5, end=1.0, load=2.0, speed=0.2, force=0.02)
    assert active_friction(_window(_chunk((row,))))


@pytest.mark.parametrize("power,speed", (
    (1.e-12, 0.2),
    (1.e-13, 0.2),
    (1.e-11, 1.e-6),
    (1.e-11, 1.e-9),
))
def test_power_or_slip_at_or_below_noise_floor_is_not_active(
        power, speed):
    row = _row(power=power, speed=speed)
    assert not active_friction(_window(_chunk((row,))))


def test_power_and_slip_just_above_noise_floors_are_active():
    row = _row(power=2.e-12, speed=2.e-6)
    assert active_friction(_window(_chunk((row,))))


def test_noise_rows_do_not_mask_active_rows_across_chunks():
    quiet_power = _row(power=1.e-13)
    quiet_slip = _row(start=0.5, end=1.0, power=1.e-11, speed=1.e-9)
    active = _row(start=1.0, end=1.5, power=2.e-12, speed=2.e-6)
    first = _chunk((quiet_power,), start=0, stop=24000)
    second = _chunk(
        (quiet_slip, active), start=24000, stop=72000, index=1)
    assert active_friction(_window(first, second))


def test_sustained_positive_power_is_active_across_chunk_rows():
    rows = (_row(start=0.0, end=0.5), _row(start=0.5, end=1.0))
    silent = _row(start=1.0, end=1.5, power=0.0, force=0.0)
    first = _chunk(rows, start=0, stop=48000)
    second = _chunk((silent,), start=48000, stop=72000, index=1)
    assert active_friction(_window(first, second))


def test_session_counts_only_measured_active_windows_and_their_silence():
    silent = _row(power=0.0, force=0.01)
    active = _row()
    windows = (
        _applied_window(0, 4, _chunk((silent,))),
        _applied_window(4, 4, _chunk((active,))),
        _applied_window(8, 4, _chunk((active,))),
        _applied_window(12, 4),
    )
    audio = (
        np.ones((1, 4), dtype=np.float32),
        np.array([[0.0, 1.0, 0.0, 1.0]], dtype=np.float32),
        np.ones((1, 4), dtype=np.float32),
        np.ones((1, 4), dtype=np.float32),
    )
    session = _session(list(audio))
    writer = SimpleNamespace(write_window=lambda *_args: None)
    for window in windows:
        _render_one(session, writer, window)
    report = session.metrics.as_dict()
    assert report["active_friction_window_count"] == 2
    assert report["active_friction_contiguous_runs"] == 1
    assert report["friction_silence_ratio"] == pytest.approx(2.0 / 8.0)
    assert session.metrics.active_samples == 8
