"""Regression checks for listener interpolation and slide filtering."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from sensetwin.sensors.audio.pbr_engine.render import (
    friction, listener_geometry, prepared, spatial, windows,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    ListenerContext, active_listener,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid import (
    prepared as rigid,
)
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


def _receiver(n):
    return ListenerContext(None, np.zeros((n, 3)), None, False)


def test_fixed_distance_matches_general_solver_on_absolute_span():
    listener = _receiver(1000)
    span = (35, 900)
    for point in ((0., 0., 0.), (.13, .75, -1.23)):
        track = np.broadcast_to(point, (1000, 3))
        solve = listener_geometry.retarded_geometry
        expected = solve(track, listener, 1000, span)
        actual = solve(point, listener, 1000, span)
        np.testing.assert_array_equal(actual, expected)


def test_static_window_keeps_parent_receiver_sampling():
    positions = np.zeros((20, 3))
    positions[0, 0] = .001
    listener = ListenerContext(None, positions, np.zeros((20, 4)), True)
    child = listener.window(1, 20)
    assert listener_geometry.fixed_distance((1., 0., 0.), child, 19) is None


def test_sparse_credit_adds_only_overlapping_windows(monkeypatch):
    data = np.ones(4), np.zeros((4, 3))
    sources = [(1, *data), (3, *data)]
    obs = SimpleNamespace(n_samples=9, friction_sources=sources)
    monkeypatch.setattr(friction, "_sparse_credit", lambda item, n: item)
    expected = np.array([0., 1., 1., 2., 2., 1., 1., 0., 0.])
    np.testing.assert_array_equal(
        friction.friction_credit(obs),
        expected * friction.FULL_FIELD_POWER_SCALE)


def test_distance_scale_keeps_smallest_factor_across_sources():
    token = active_listener.set(_receiver(10))
    anchors = spatial._registered_sources.set(())
    try:
        for x in (2., 4., 1.):
            spatial.register_source_position((x, 0., 0.))
        actual = spatial.listener_distance_scale(10)
    finally:
        spatial._registered_sources.reset(anchors)
        active_listener.reset(token)
    np.testing.assert_array_equal(actual, np.full(10, .0625))


def test_metered_slide_skips_only_ineligible_preparation(monkeypatch):
    compile_plan = Mock()
    monkeypatch.setattr(rigid, "prepare_rigid_source", compile_plan)
    obs = SimpleNamespace(mechanism_kind="solid_block_slide_impact",
                          n_samples=3, power_w_48k=np.array([0., .1, 0.]))
    assert prepared._prepare_non_friction(None, obs) is None
    compile_plan.assert_not_called()
    obs.mechanism_kind = "planar_guided_slide"
    prepared._prepare_non_friction(None, obs)
    compile_plan.assert_called_once_with(None, obs)
