"""Relative polar response for delayed point arrivals and feature replay."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio import strict_session as strict
from sensetwin.sensors.audio.acquisition import Acquisition
from sensetwin.sensors.audio.audio_entry import measurement_model
from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.core.polar import FirstOrder
from sensetwin.sensors.audio.pbr_engine.physics.point_flight import (
    DirectionalSum, Emission, _Nodes, receive,
)
from sensetwin.sensors.audio.pbr_engine.render.point_motion import _orientation
from tests.sensors.audio.test_strict_session import (
    Observer, OnlinePBR, SHAPES, Sensor, _archive, _captures, _control,
    _equal, _solver, replay_features,
)


def _receive(points, gains, rotation, fraction=.5):
    radius = 8 * C_AIR / SR
    pose = np.zeros((9, 7))
    pose[:, -1] = 1
    nodes = _Nodes(np.array(points) * radius, np.array([gains]), pose)
    packet = Emission(0, np.ones((1, 8), complex), np.array([1.]),
                      np.zeros(1), (nodes,))
    rotations = _orientation(((0, 0, 0, 1), rotation), None, 8)
    target = DirectionalSum(
        FirstOrder(fraction), rotations[:-1, 3:], np.zeros(8))
    raw = np.zeros(8)
    receive(packet, 8, np.zeros((9, 3)), raw, target)
    return raw * radius, target.pressure * radius


@pytest.mark.parametrize("x,y,gain", [(1, 0, 1), (-1, 0, 0), (0, 1, .5)])
def test_cardioid(x, y, gain):
    raw, measured = _receive([(x, y, 0)], [1], (0, 0, 0, 1))
    np.testing.assert_allclose(raw, 1)
    np.testing.assert_allclose(measured, gain)


def test_opposed_arrivals_with_receive_rotation():
    raw, measured = _receive(
        [(1, 0, 0), (-1, 0, 0)], [1, -1], (0, 0, 1, 0))
    np.testing.assert_array_equal(raw, 0)
    np.testing.assert_allclose(
        measured, np.cos(np.arange(8) * np.pi / 8), atol=1e-14)


def _live(renderer):
    observer = Observer()
    a, b = Sensor(), Sensor()
    a.cfg = SimpleNamespace(
        n_mels=24, n_frames=5, microphone_overrides=dict(
            polar_pressure=.5, response_fir=[.5], noise_rms_pa=0))
    first, second = observer.mics
    observer.mics = replace(first, model=measurement_model(a.cfg)), second
    return OnlinePBR(observer, (a, b), 0, renderer)


def test_unresolved_rejected(monkeypatch):
    with pytest.raises(ValueError, match="arrival directions"):
        _live(SimpleNamespace(exposes_pressure_pa=True))
    monkeypatch.setattr(strict, "render_measured_interval", _solver)
    client = _live(strict.StrictRenderer(None))
    with pytest.raises(ValueError, match="arrival directions"):
        client.advance(_control(_captures(1)[0]))


def _weighted_solver(*args, **kwargs):
    steps = _solver(*args, **kwargs)
    for item in steps:
        item.verified.weighted = {(0, "left"): np.ones(80)}
    return steps


def test_directional_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(strict, "render_measured_interval", _weighted_solver)
    renderer = strict.StrictRenderer(None)
    client = _live(renderer)
    rows = [_control(row) for row in _captures(3)]
    results = []
    for row in rows:
        raw = client.advance(row)
        results.append((raw, tuple(s._data.mel_patch for s in client.sensors)))
    assert raw[0, 0] > 1
    expected = Acquisition(client.models).process(np.ones_like(raw))
    np.testing.assert_array_equal(client.digital.codes[0], expected.codes[0])
    paths = _archive(tmp_path, rows, client.observer)
    _equal(results, replay_features(*paths, SHAPES, renderer=renderer))
