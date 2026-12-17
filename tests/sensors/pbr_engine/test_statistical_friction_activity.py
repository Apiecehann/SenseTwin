"""Measured activity has no threshold floor, name gate or held release."""
import numpy as np

from sensetwin.sensors.audio.pbr_engine.render import (
    statistical_friction_activity as activity,
)
from tests.sensors.pbr_engine.test_statistical_friction import _chunk, _row


def test_any_positive_measured_work_is_active_without_name_gating():
    row = _row(load=1.e-12, speed=1.e-12, power=1.e-24)
    tracks = activity.row_tracks(_chunk((row,)), 0, 24000, 48000)
    assert np.all(activity.activity_mask(tracks))


def test_zero_power_force_is_not_synthetic_excitation():
    row = _row(power=0.0, force=0.01)
    tracks = activity.row_tracks(_chunk((row,)), 0, 24000, 48000)
    assert not np.any(activity.activity_mask(tracks))


def test_row_metrics_do_not_hold_release_or_inflate_allowance():
    rows = (_row(end=0.5), _row(start=0.5, end=0.6, power=0.0, force=0.0))
    metrics = activity.row_activity_metrics(rows)
    assert metrics["active_samples"] == 24000
    assert metrics["captured_work_j"] == 0.001 * 0.5
    assert metrics["allowance_work_j"] == 0.001 * 0.5


def test_half_open_rows_do_not_double_count_shared_boundary():
    rows = (_row(end=0.5), _row(start=0.5, end=1.0))
    chunk = _chunk(rows, stop=48000)
    tracks = activity.row_tracks(chunk, 0, 48000, 48000)
    np.testing.assert_allclose(tracks["P"], 0.001)
    np.testing.assert_allclose(tracks["N"], 1.0)
