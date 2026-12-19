"""Failed control intervals must be safe to repeat on the live solver."""

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio import online_pbr
from tests.sensors.audio.test_automatic_contact_substep_friction import (
    _captures,
)
from tests.sensors.audio.test_contact_resolution import Blocks, _serial
from tests.sensors.audio.test_replay_intervals import _control


class Mic:
    cfg = SimpleNamespace(n_mels=24, n_frames=5)

    def __init__(self):
        self._data = SimpleNamespace(mel_patch=None)

    def publish_pressure_features(self, patch):
        self._data.mel_patch = patch[None].copy()


def _live():
    return online_pbr.OnlinePBR(Blocks(), (Mic(), Mic()), 0, _serial())


def _fail_after(monkeypatch, owner, name):
    original = getattr(owner, name)

    def fail(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("injected")

    monkeypatch.setattr(owner, name, fail)


def _snapshot(client):
    session = client.session
    clock = client.intervals
    source = clock.transformer
    return (
        client.index, client.events, client.chunks, client._pressure.tobytes(),
        id(client.previous), id(client.mic), clock.index, clock.elapsed,
        clock.start, clock.origin, source.first, source.metrics.copy(),
        source._activity_state.copy(), repr(source._points.previous),
        repr(source.detector.diagnostics), repr(source.detector.states),
        repr(source.tracks), repr(source._pending_records),
        session.position, session.window_count, session.checksum(),
        session.renderer._stream_energy.copy(),
        session.renderer._stream_batch_count, repr(session.metadata),
        tuple(mel.history.tobytes() for mel in client.features),
        tuple(mel.patch.tobytes() for mel in client.features),
        tuple(mic._data.mel_patch.tobytes() for mic in client.sensors),
    )


def _compare(client, reference, row):
    np.testing.assert_array_equal(
        client.advance(row), reference.advance(row), strict=True)
    assert client.session.checksum() == reference.session.checksum()
    assert client.events == reference.events
    assert client.chunks == reference.chunks
    for actual, expected in zip(client.sensors, reference.sensors):
        np.testing.assert_array_equal(
            actual._data.mel_patch, expected._data.mel_patch, strict=True)


@pytest.mark.parametrize("phase", [
    "_observation", "render_stream_window", "feature_patches",
    "publish_pressure_features",
])
def test_retry_after_failure(monkeypatch, phase):
    first, second, third = map(_control, _captures(3))
    client = _live()
    reference = _live()
    _compare(client, reference, first)
    assert client.session.modal_state
    before = _snapshot(client)
    targets = (
        online_pbr.StreamingApplyTransformer, type(client.session.renderer),
        online_pbr, client.sensors[-1],
    )
    with monkeypatch.context() as patch:
        target = next(obj for obj in targets if hasattr(obj, phase))
        _fail_after(patch, target, phase)
        with pytest.raises(RuntimeError, match="injected"):
            client.advance(second)
    assert _snapshot(client) == before
    _compare(client, reference, second)
    _compare(client, reference, third)
