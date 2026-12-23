"""Verify contact work and pressure on the complete live and replay scene."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from sensetwin.learning.visualization.replay_intervals import replay_features
from sensetwin.sensors.audio.online_pbr import OnlinePBR, contact_renderer
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose,
)
from tests.sensors.audio.test_automatic_contact_substep_friction import (
    _captures,
)
from tests.sensors.audio.test_online_pbr import Observer
from tests.sensors.audio.test_replay_intervals import (
    SHAPES, _archive, _control, _equal,
)


class Blocks(Observer):
    def microphone_frame(self, t):
        return MicrophoneFrame(t, (
            MicrophonePose((0.1, 0.2, 0.3)),
            MicrophonePose((0.2, 0.3, 0.1))))

    def objects(self):
        return tuple(_block(obj) for obj in super().objects())


def _block(obj):
    element, = obj.spec.elements
    port, = element.ports
    width = 0.1 if obj.id == "A" else 0.12
    port = replace(port, position=(0.0001, 0.0, 0.0001))
    block = replace(
        element, rigid_body=True, vector_traction=True, ports=(port,),
        dims_m=(width, 0.09, 0.08), max_modes=2)
    return replace(obj, spec=replace(obj.spec, elements=(block,)))


def _serial():
    renderer = contact_renderer()
    renderer.channel_dispatch = "serial"
    return renderer


def _live(rows, renderer):
    patches = []
    sensor = SimpleNamespace(
        cfg=SimpleNamespace(n_mels=24, n_frames=5),
        publish_pressure_features=patches.append)
    client = OnlinePBR(Blocks(), (sensor, sensor), 0, renderer)
    results = [(client.advance(row), tuple(patches[-2:])) for row in rows]
    energy = renderer._stream_energy
    assert energy["input_work_j"] > 0
    assert abs(energy["energy_balance_residual_j"]) < 1e-12
    return results


def test_replay_matches_live_on_full_basis(tmp_path):
    rows = [_control(row) for row in _captures(2)]
    archive = _archive(tmp_path, rows, Blocks())
    direct = _live(rows, _serial())
    replay = list(replay_features(*archive, SHAPES, renderer=_serial()))
    assert len(replay) == len(rows)
    _equal(direct, replay)


def test_contact_renderer_rejects_truncation():
    with pytest.raises(TypeError, match="mode_limit"):
        contact_renderer(mode_limit=1)
