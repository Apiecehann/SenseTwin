"""Rigid driven readouts retain moving-source retarded history."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.radiation import SurfaceAperture
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    active_listener, build_listener_track, listener_gain_track,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid import mixin, readout


N = 48_000
START = 1_056
TAIL = 960


def _pose(x):
    return MicrophonePose((x, 0.0, 0.0))


def _listener(moving):
    spec = MicrophoneSpec("mic", _pose(1.0))
    end = _pose(3.0 if moving else 1.0)
    frames = (MicrophoneFrame(0.0, (_pose(1.0),)),
              MicrophoneFrame(1.0, (end,)))
    return build_listener_track((spec,), frames, N, 1.0).contexts[0]


@dataclass
class _MovingSource:
    poses: tuple
    base: object

    def __post_init__(self):
        aperture = SurfaceAperture(
            np.zeros((1, 3)), np.ones(1), ((100.0, 1.0),),
            lambda *_args: np.ones(1))
        self.base = SimpleNamespace(apertures=(aperture,), anchors=(None,))

    def gain(self, receiver):
        return self.gain_track(np.asarray(receiver)[None, :],
                               lambda times: np.asarray(receiver), SR)[:, 0]

    def gain_track(self, receivers, receiver_at, sample_rate):
        local = np.arange(len(receivers)) / sample_rate - 0.002
        pose = self.poses[0]
        source = np.interp(
            local * sample_rate, np.arange(len(pose)), pose[:, 0])
        receiver = receiver_at(local)[:, 0]
        value = receiver + source
        return np.stack((value + 0.2j, 2.0 * value - 0.1j))


def _source():
    poses = np.zeros((N, 7))
    poses[:, 0] = np.linspace(0.0, 1.0, N)
    poses[:, 6] = 1.0
    return _MovingSource((poses,), None)


def _bank():
    bank = ModalBank(
        np.array([300.0, 700.0]), np.array([0.02, 0.01]),
        np.array([0.1, 0.2]), np.array([1.0 + 0.5j, -0.3 + 0.2j]),
        np.array([[0.7, -0.2]]), ("a", "b"), np.array([0.01, 0.02]))
    object.__setattr__(bank, "radiation_source", _source())
    return bank


def _assert_parity(bank, listener):
    token = active_listener.set(listener)
    try:
        expected = listener_gain_track(bank, N)[:, START:START + TAIL]
        actual = mixin._listener_readout(bank, START, START + TAIL)
    finally:
        active_listener.reset(token)
    assert actual.shape == (2, TAIL)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-13, atol=1.0e-14)


def test_static_listener_reads_moving_source_track(monkeypatch):
    def forbidden(_bank):
        raise AssertionError("moving source must not use a fixed gain")

    monkeypatch.setattr(readout, "listener_gain", forbidden)
    _assert_parity(_bank(), _listener(False))


def test_retarded_readout_includes_pre_window_history(monkeypatch):
    bank, listener = _bank(), _listener(True)
    calls = []
    original = readout.listener_gain_track

    def counted(*args, **kwargs):
        context = kwargs["context"]
        calls.append((args[1], context.start_sample,
                      len(args[0].radiation_source.poses[0])))
        return original(*args, **kwargs)

    monkeypatch.setattr(readout, "listener_gain_track", counted)
    _assert_parity(bank, listener)
    count, first, poses = calls[0]
    assert 0 < first < START
    assert count == START + TAIL - first < N
    assert poses == count
