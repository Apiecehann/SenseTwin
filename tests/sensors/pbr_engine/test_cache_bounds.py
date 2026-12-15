"""Shared entry/byte cache limits and retained-byte metrics."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.cache import ByteLRU
from sensetwin.sensors.audio.pbr_engine.core.microphone import MicrophoneSpec
from sensetwin.sensors.audio.pbr_engine.physics.graph.component_cache import (
    ComponentBuildCache,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_cache import (
    ComponentRadiationCache,
)
from sensetwin.sensors.audio.pbr_engine.render import listener_cache
from sensetwin.sensors.audio.pbr_engine.render.manifest import (
    _derived_cache_metrics,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    ListenerContext, ListenerTrack,
)


def test_byte_lru_enforces_both_limits_and_reports_actual_bytes():
    cache = ByteLRU(max_entries=2, max_bytes=1000)
    first = np.ones(10, dtype=np.float64)
    assert cache.put("first", first)
    assert cache.put("second", first.copy())
    assert len(cache) == 2
    assert cache.byte_stats["bytes"] == 160
    assert cache.byte_stats["byte_limit"] == 1000
    assert cache.get("first") is first
    assert cache.put("third", first.copy())
    assert "first" in cache and "second" not in cache
    assert cache.byte_stats["bytes"] <= 1000

    byte_limited = ByteLRU(max_entries=8, max_bytes=80)
    assert byte_limited.put("first", first)
    assert byte_limited.put("second", first.copy())
    assert len(byte_limited) == 1
    assert byte_limited.byte_stats["bytes"] == 80


def test_oversize_values_are_returned_without_retention():
    cache = ByteLRU(max_entries=2, max_bytes=8)
    assert not cache.put("large", np.ones(2, dtype=np.float64))
    assert len(cache) == 0
    assert cache.byte_stats["bytes"] == 0


def test_listener_cache_uses_shared_byte_budget(monkeypatch):
    class SmallLRU(ByteLRU):
        def __init__(self, **kwargs):
            super().__init__(**{**kwargs, "max_bytes": 400})

    monkeypatch.setattr(listener_cache, "ByteLRU", SmallLRU)
    renderer = SimpleNamespace()
    spec = MicrophoneSpec("mic")
    frames = (object(),)
    obs = SimpleNamespace(microphones=(spec,), microphone_frames=frames,
                          n_samples=4, duration_s=4 / 48000)

    def build(*_args, **_kwargs):
        context = ListenerContext(
            spec, np.ones((4, 3)), np.ones((4, 4)), False)
        return ListenerTrack((context,))

    monkeypatch.setattr(listener_cache.listener_api, "build_listener_track",
                        build)
    for index in range(4):
        current = SimpleNamespace(**vars(obs))
        current.microphone_frames = (frames[0], index)
        listener_cache.listener_track(renderer, current, None)
    cache = renderer._derived_cache
    assert len(cache) <= 8
    assert cache.byte_stats["bytes"] <= 400


def test_component_build_cache_exposes_byte_metrics():
    cache = ComponentBuildCache(max_bytes=1)
    assert cache.byte_stats["byte_limit"] == 1
    assert cache.byte_stats["bytes"] == 0


def test_oversize_component_is_not_retained():
    from test_graph_component_cache import _spec

    cache = ComponentBuildCache(max_bytes=1)
    component = cache.component(_spec().elements[0], frozenset())
    assert component.M.shape
    assert cache.stats["entries"] == 0
    assert cache.byte_stats["bytes"] == 0


def test_oversize_radiation_projection_is_not_retained(monkeypatch):
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.physics.radiation_cache."
        "project_aperture", lambda *_args: np.ones((2, 2), dtype=complex))
    cache = ComponentRadiationCache(max_bytes=1)
    cache.project(object(), np.ones(2), np.ones(3))
    assert cache.stats["entries"] == 0
    assert cache.byte_stats["bytes"] == 0


def test_render_cache_metrics_include_derived_listener_bytes():
    cache = ByteLRU(max_entries=2, max_bytes=1000)
    cache.put("listener", np.ones(10, dtype=np.float64))
    renderer = SimpleNamespace(_derived_cache=cache)
    metrics = _derived_cache_metrics(
        renderer, {"pair_plans": 1, "facet_plans": 0, "bytes_used": 40})
    assert metrics["cache_entries"] == 2
    assert metrics["cache_bytes"] == 120
    assert metrics["cache_budget_count"] == 2
    assert metrics["cache_total_limit_bytes"] == 64 * 1024 * 1024 + 1000
