"""Regression checks for listener interpolation and slide filtering."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from sensetwin.sensors.audio.pbr_engine.render import windows
from sensetwin.sensors.audio.pbr_engine.render.slide import mixin


def test_identity_track_skips_slerp_and_owns_samples(monkeypatch):
    slerp = Mock(wraps=windows.slerp)
    monkeypatch.setattr(windows, "slerp", slerp)
    values = np.tile([0, 0, 0, 1], (3, 1))
    samples = np.linspace(0., 1., 33)
    result = windows.interpolate_quaternions(samples, [0., .5, 1.], values)
    slerp.assert_not_called()
    np.testing.assert_array_equal(result, np.tile(values[0], (33, 1)))
    assert result.dtype == np.float64
    result[0, 3] = 0.
    assert result[1, 3] == values[0, 3] == 1.


def test_identity_endpoints_preserve_intermediate_rotation():
    values = np.tile([0., 0., 0., 1.], (3, 1))
    values[1] = [0., 0., 1., 0.]
    times = np.array([0., .5, 1.])
    result = windows.interpolate_quaternions(times, times, values)
    np.testing.assert_allclose(result, values, atol=1.e-15)


def test_listener_filters_modal_signal_once(monkeypatch):
    filt = Mock(wraps=mixin.sosfilt)
    monkeypatch.setattr(mixin, "sosfilt", filt)
    monkeypatch.setattr(mixin, "current_listener", lambda: object())
    monkeypatch.setattr(mixin, "listener_anchor", lambda *args: None)
    monkeypatch.setattr(mixin, "project_source", lambda x, *args: x)
    obs = SimpleNamespace(mechanism_kind="solid_block_slide_impact")
    bank = SimpleNamespace(
        frequency_hz=np.array([600.]), rt60_s=np.array([.2]),
        radiation_magnitude=np.array([1.]))
    plan = SimpleNamespace(
        slider=None, strip=None, grain_depth=0., receiver=bank,
        cutoff_hz=3000., pressure_corner_hz=100., baffle_radius_m=.1,
        structural_share=.5, pressure_per_sqrt_w=1.)
    renderer = mixin.SlideMixin()
    renderer.lib = SimpleNamespace(eval_scrape_grain_envelope=lambda *a: 1.)
    drive = np.ones(480)
    result = renderer._principled_slide(obs, plan, drive, drive, 42)
    # One calibration impulse, one noise track and one modal track.
    assert filt.call_count == 3
    assert np.isfinite(result).all()
    assert np.any(result)
