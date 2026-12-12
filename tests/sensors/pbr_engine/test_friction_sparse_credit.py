"""Sparse friction credit avoids full-clip source resampling."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from test_friction_render import (
    N, _listener, _observation, _source,
)
from sensetwin.sensors.audio.pbr_engine.core import friction_tracks
from sensetwin.sensors.audio.pbr_engine.core.friction_tracks import (
    resample_friction_source,
)
from sensetwin.sensors.audio.pbr_engine.render import friction
from sensetwin.sensors.audio.pbr_engine.render.friction_geometry import (
    contact_position,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener


def test_sparse_credit_matches_full_resampling(monkeypatch):
    source = replace(
        _source(local=True), start_s=0.02, end_s=0.06,
        sample_times_s=(0.02, 0.04))
    obs = _observation((source,))
    token = active_listener.set(_listener())
    try:
        sampled = resample_friction_source(source, N)
        expected = friction._source_credit(
            sampled, contact_position(sampled), N)

        def forbidden(*args, **kwargs):
            raise AssertionError("credit must not resample a full clip")

        monkeypatch.setattr(
            friction_tracks, "resample_friction_source", forbidden)
        actual = friction.friction_credit(obs)
    finally:
        active_listener.reset(token)
    np.testing.assert_array_equal(actual, expected)
    assert not np.any(actual[:960])
    assert not np.any(actual[2880:])
