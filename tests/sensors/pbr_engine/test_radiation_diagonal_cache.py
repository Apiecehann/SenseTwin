"""Cache, budget and lifetime regressions for diagonal radiation plans."""
from __future__ import annotations

import numpy as np

from test_radiation_diagonal import _FREQUENCIES, _expected, _plate, _track
from sensetwin.sensors.audio.pbr_engine.physics import radiation_diagonal
from sensetwin.sensors.audio.pbr_engine.physics.listener import (
    BodyRadiationGroup, BodyRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_diagonal import (
    _ProjectionCache, _plan_bytes,
)


def test_prepared_surfaces_are_cached_readonly_per_body(monkeypatch):
    receivers, moving = _track()
    aperture = _plate()
    group = BodyRadiationGroup(aperture, (0, 1, 2), _FREQUENCIES,
                               (0.4, 0.7, 0.9))
    source = BodyRadiationSource((group,), 3)
    calls = []
    original = radiation_diagonal._surfaces

    def counted(aperture, frequencies):
        calls.append(id(aperture))
        return original(aperture, frequencies)

    monkeypatch.setattr(radiation_diagonal, "_surfaces", counted)
    source.gain_track(receivers, moving, 1000.0)
    source.gain_track(receivers, moving, 1000.0)
    assert calls == [id(aperture)]
    plan = next(iter(source._diagonal_projection._plans.values()))
    for surface in plan.surfaces:
        arrays = (surface.points, surface.weights, surface.modes)
        assert all(not array.flags.writeable for array in arrays)
    other = source.with_scale(2.0)
    other.gain_track(receivers, moving, 1000.0)
    assert calls == [id(aperture), id(aperture)]


def test_fixed_bank_hits_and_dynamic_frequencies_are_not_retained(monkeypatch):
    aperture = _plate()
    group = BodyRadiationGroup(aperture, (0, 1, 2), _FREQUENCIES,
                               (0.4, 0.7, 0.9))
    cache = _ProjectionCache((group,))
    calls = []
    original = radiation_diagonal._prepare

    def counted(aperture, frequencies):
        calls.append(tuple(frequencies))
        return original(aperture, frequencies)

    monkeypatch.setattr(radiation_diagonal, "_prepare", counted)
    receivers, moving = _track(2)
    fixed = cache.project(
        aperture, list(_FREQUENCIES), receivers, moving, 1000.)
    dynamic = cache.project(
        aperture, [181., 721., 1.], receivers, moving, 1000.)
    again = cache.project(
        aperture, np.array(_FREQUENCIES), receivers, moving, 1000.)
    np.testing.assert_array_equal(fixed, again)
    assert dynamic.shape == fixed.shape
    assert len(calls) == 1
    assert len(cache._plans) == 1


def test_plan_count_budget_evicts_without_changing_results():
    apertures = [_plate(), _plate()]
    groups = [BodyRadiationGroup(aperture, (0, 1, 2), _FREQUENCIES,
                                 (0.4, 0.7, 0.9)) for aperture in apertures]
    cache = _ProjectionCache(groups, max_entries=1)
    receivers, moving = _track(2)
    first = cache.project(apertures[0], _FREQUENCIES, receivers, moving, 1000.)
    assert len(cache._plans) == 1
    assert cache._key(apertures[0], _FREQUENCIES) in cache._plans
    assert cache._key(apertures[1], _FREQUENCIES) not in cache._plans
    expected = _expected(apertures[0], _FREQUENCIES, receivers, moving, 1000.)
    np.testing.assert_allclose(first, expected, rtol=2.e-13, atol=1.e-14)


def test_plan_byte_budget_evicts_and_oversized_plan_is_temporary(monkeypatch):
    aperture = _plate()
    group = BodyRadiationGroup(aperture, (0, 1, 2), _FREQUENCIES,
                               (0.4, 0.7, 0.9))
    prepared = radiation_diagonal._prepare(aperture, _FREQUENCIES)
    budget = _plan_bytes(prepared) + 8 * len(_FREQUENCIES)
    calls = []
    original = radiation_diagonal._prepare

    def counted(aperture, frequencies):
        calls.append(tuple(frequencies))
        return original(aperture, frequencies)

    monkeypatch.setattr(radiation_diagonal, "_prepare", counted)
    bounded = _ProjectionCache((group,), max_bytes=budget)
    assert len(bounded._plans) == 1
    assert bounded._bytes == budget
    receivers, moving = _track(2)
    bounded.project(aperture, _FREQUENCIES, receivers, moving, 1000.)
    assert len(calls) == 1
    bounded.clear()
    bounded.clear()
    assert bounded._bytes == 0 and not bounded._plans
    other = _plate()
    other_group = BodyRadiationGroup(other, (0, 1, 2), _FREQUENCIES,
                                     (0.4, 0.7, 0.9))
    evicting = _ProjectionCache((group, other_group), max_bytes=budget)
    assert evicting._key(aperture, _FREQUENCIES) not in evicting._plans
    assert evicting._key(other, _FREQUENCIES) in evicting._plans
    before = len(calls)
    temporary = _ProjectionCache((group,), max_bytes=1)
    for _ in range(2):
        actual = temporary.project(
            aperture, _FREQUENCIES, receivers, moving, 1000.)
        np.testing.assert_allclose(actual, _expected(
            aperture, _FREQUENCIES, receivers, moving, 1000.),
            rtol=2.e-13, atol=1.e-14)
    assert len(calls) == before + 3 and not temporary._plans


def test_body_cache_clear_releases_lifetime_and_rebuilds(monkeypatch):
    aperture = _plate()
    group = BodyRadiationGroup(aperture, (0, 1, 2), _FREQUENCIES,
                               (0.4, 0.7, 0.9))
    source = BodyRadiationSource((group,), 3)
    calls = []
    original = radiation_diagonal._surfaces

    def counted(aperture, frequencies):
        calls.append(id(aperture))
        return original(aperture, frequencies)

    monkeypatch.setattr(radiation_diagonal, "_surfaces", counted)
    receivers, moving = _track(2)
    first = source.gain_track(receivers, moving, 1000.)
    source.clear_cache()
    source.clear_cache()
    assert "_diagonal_projection" not in source.__dict__
    np.testing.assert_array_equal(
        first, source.gain_track(receivers, moving, 1000.))
    assert calls == [id(aperture), id(aperture)]
