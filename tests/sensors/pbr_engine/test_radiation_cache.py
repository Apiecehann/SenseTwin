"""Fixed component radiation fields are reusable and read-only."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import radiation_cache
from sensetwin.sensors.audio.pbr_engine.physics.radiation import SurfaceAperture
from sensetwin.sensors.audio.pbr_engine.physics.radiation_cache import (
    ComponentRadiationCache,
)


def _aperture():
    return SurfaceAperture(
        np.asarray([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]), np.ones(2),
        [(180.0, 1.0), (360.0, 1.0)],
        lambda index, points: np.full(len(points), index + 1.0),
    )


def test_component_projection_is_cached_and_readonly(monkeypatch):
    calls = []
    original = radiation_cache.project_aperture

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(radiation_cache, "project_aperture", counted)
    cache = ComponentRadiationCache()
    aperture = _aperture()
    frequencies = np.asarray([180.0, 360.0])
    receiver = np.asarray([0.3, -0.2, 0.8])
    first = cache.project(aperture, frequencies, receiver, component="part")
    second = cache.project(aperture, frequencies.copy(), receiver.copy(),
                           component="part")
    assert len(calls) == 1
    assert first is second
    assert not first.flags.writeable
    assert cache.stats == {"hits": 1, "misses": 1, "entries": 1}
    with pytest.raises(ValueError):
        first[0, 0] = 1.0


def test_frequency_receiver_and_component_changes_miss_cache(monkeypatch):
    calls = []
    original = radiation_cache.project_aperture

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(radiation_cache, "project_aperture", counted)
    cache = ComponentRadiationCache()
    aperture = _aperture()
    frequencies = np.asarray([180.0, 360.0])
    receiver = np.asarray([0.3, -0.2, 0.8])
    cache.project(aperture, frequencies, receiver, component="part")
    cache.project(aperture, frequencies[:1], receiver, component="part")
    cache.project(aperture, frequencies, receiver + 0.1, component="part")
    cache.project(aperture, frequencies, receiver, component="other")
    assert len(calls) == 4
    assert cache.stats == {"hits": 0, "misses": 4, "entries": 4}


def test_lru_retention_is_bounded_and_preserves_exact_keys(monkeypatch):
    calls = []
    original = radiation_cache.project_aperture

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(radiation_cache, "project_aperture", counted)
    cache = ComponentRadiationCache(max_entries=2)
    aperture = _aperture()
    frequencies = np.asarray([180.0, 360.0])
    receivers = np.asarray([[0.3, -0.2, 0.8], [0.4, -0.2, 0.8],
                            [0.5, -0.2, 0.8]])
    first = cache.project(aperture, frequencies, receivers[0], component="part")
    cache.project(aperture, frequencies, receivers[1], component="part")
    assert cache.project(
        aperture, frequencies, receivers[0], component="part") is first
    cache.project(aperture, frequencies, receivers[2], component="part")
    assert cache.stats == {"hits": 1, "misses": 3, "entries": 2}
    assert cache.project(
        aperture, frequencies, receivers[0], component="part") is first
    evicted = cache.project(
        aperture, frequencies, receivers[1], component="part")
    assert len(calls) == 4
    assert cache.stats == {"hits": 2, "misses": 4, "entries": 2}
    np.testing.assert_array_equal(
        evicted, original(aperture, frequencies, receivers[1]))


@pytest.mark.parametrize("limit", [0, -1, 1.5])
def test_cache_requires_a_positive_entry_limit(limit):
    with pytest.raises(ValueError, match="positive integer"):
        ComponentRadiationCache(max_entries=limit)


def test_missing_component_key_uses_aperture_identity(monkeypatch):
    calls = []
    original = radiation_cache.project_aperture

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(radiation_cache, "project_aperture", counted)
    cache = ComponentRadiationCache()
    frequencies = np.asarray([180.0, 360.0])
    receiver = np.asarray([0.3, -0.2, 0.8])
    cache.project(_aperture(), frequencies, receiver)
    cache.project(_aperture(), frequencies, receiver)
    assert len(calls) == 2
