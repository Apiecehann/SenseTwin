"""Bounded cross-window reuse of deterministic capture derivation."""
from __future__ import annotations

from sensetwin.sensors.audio.automatic_contact_derive_cache import (
    DerivationCache,
)
from sensetwin.sensors.audio.automatic_contact_timeline import (
    derive_automatic_contact_timeline,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    batch, contact, objects, policy, registry,
)
from tests.sensors.audio.test_automatic_contact_acoustics import (
    capture, summary,
)
from tests.sensors.audio.test_automatic_contact_apply import member


def test_mapping_cache_reuses_overlapping_captures(monkeypatch):
    from sensetwin.sensors.audio import automatic_contact_acoustics as acoustics

    calls = []
    original = acoustics.map_summary_batch

    def counted(*args, **kwargs):
        calls.append(args[0].sample_index)
        return original(*args, **kwargs)

    monkeypatch.setattr(acoustics, "map_summary_batch", counted)
    captures = tuple(capture(index, summary()) for index in range(3))
    cache = DerivationCache()
    for _ in range(2):
        result = acoustics.derive_independent_automatic_contact_acoustics(
            (member("A"), member("B")), captures, registry(), policy(),
            motion_initialized=True, return_strikes=True,
            mapping_cache=cache)
    assert calls == [0, 1, 2]
    assert len(result.strikes) == 1


def test_timeline_cache_reuses_capture_evidence(monkeypatch):
    from sensetwin.sensors.audio import automatic_contact_timeline as timeline

    calls = []
    original = timeline.capture_evidence

    def counted(*args, **kwargs):
        calls.append(args[0].sample_index)
        return original(*args, **kwargs)

    monkeypatch.setattr(timeline, "capture_evidence", counted)
    captures = tuple(batch(index, (contact(),)) for index in range(3))
    cache = DerivationCache()
    first = derive_automatic_contact_timeline(
        objects(), captures, registry(), (), policy(), evidence_cache=cache)
    second = derive_automatic_contact_timeline(
        objects(), captures, registry(), (), policy(), evidence_cache=cache)
    assert calls == [0, 1, 2]
    assert first.spans == second.spans
    assert first.preload_windows == second.preload_windows


def test_derivation_cache_evicts_oldest_entry():
    cache = DerivationCache(max_entries=1)
    cache.put("first", 1)
    cache.put("second", 2)
    assert cache.get("first") is None
    assert cache.get("second") == 2
