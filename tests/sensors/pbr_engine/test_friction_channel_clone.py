"""Channel clones share compiled friction state but never mutable caches."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from test_friction_render import _cross_plan, _observation, _renderer, _source
from test_native_parity import native_lib
from sensetwin.sensors.audio.pbr_engine.physics import radiation_cache
from sensetwin.sensors.audio.pbr_engine.physics.posed_radiation import (
    PosedRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.render import friction_prepared


def _prepared(native_lib, monkeypatch):
    renderer = _renderer(native_lib)
    obs = replace(_observation((_source(),)), group_auto_measured=True)
    monkeypatch.setattr(
        friction_prepared, "_plans",
        lambda _obs: ((0.0, obs.duration_s, _cross_plan()),))
    return renderer, obs, friction_prepared.prepare_friction_source(
        renderer, obs)


def test_channel_clone_isolates_caches_and_posed_sources(
        native_lib, monkeypatch):
    _renderer, _obs, prepared = _prepared(native_lib, monkeypatch)
    clone = prepared.clone_for_channel()
    assert clone.cache is not prepared.cache
    assert clone.meta == prepared.meta
    assert clone.impacts is prepared.impacts
    assert len(clone.sources) == len(prepared.sources)
    for original, isolated in zip(prepared.sources, clone.sources):
        assert isolated is not original
        assert isolated.source is original.source
        assert isolated.position is original.position
        assert isolated.power_w is original.power_w
        assert len(isolated.banks) == len(original.banks)
        for old_bank, new_bank in zip(original.banks, isolated.banks):
            assert new_bank is not old_bank
            assert new_bank.bank is not old_bank.bank
            assert new_bank.drive is old_bank.drive
            assert new_bank.identity is old_bank.identity
            for name in ("frequency_hz", "rt60_s", "mass_kg",
                         "radiation_gain", "per_event_pickup_gains"):
                assert getattr(new_bank.bank, name) is getattr(
                    old_bank.bank, name)
            old_source = old_bank.bank.radiation_source
            new_source = new_bank.bank.radiation_source
            assert isinstance(new_source, PosedRadiationSource)
            assert new_source is not old_source
            assert new_source.base is old_source.base
            for old_pose, new_pose in zip(
                    old_source.poses, new_source.poses):
                assert new_pose is old_pose
            assert new_source.cache is clone.cache
            assert new_source._constant_gains == {}
            assert new_source._constant_gains is not (
                old_source._constant_gains)


def test_clone_cache_updates_do_not_touch_original(native_lib, monkeypatch):
    _renderer, _obs, prepared = _prepared(native_lib, monkeypatch)
    clone = prepared.clone_for_channel()
    source = clone.sources[0].banks[0].bank.radiation_source
    monkeypatch.setattr(
        radiation_cache, "project_aperture",
        lambda *_args: np.ones((1, 1), dtype=complex))
    aperture = object()
    clone.cache.project(aperture, source.base.frequencies, (0.0, 0.0, 1.0))
    assert clone.cache.stats["misses"] == 1
    assert prepared.cache.stats == {"hits": 0, "misses": 0, "entries": 0}


def test_clone_reference_audio_matches_original(native_lib, monkeypatch):
    renderer, _obs, prepared = _prepared(native_lib, monkeypatch)
    expected, _ = prepared.render_raw(renderer, False)
    actual, _ = prepared.clone_for_channel().render_raw(renderer, False)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=1.0e-14)
