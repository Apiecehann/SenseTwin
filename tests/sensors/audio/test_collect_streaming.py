"""Single-pass collection and atomic coverage checks."""

import wave

import numpy as np
import pytest

from sensetwin.learning.visualization import replay_audio
from sensetwin.learning.visualization.audio_report import WavMetrics
from sensetwin.sensors.audio.automatic_contact_io_reader import (
    AutomaticContactReader,
)
from tests.sensors.audio.test_replay_intervals import (
    Probe, _archive, _captures, _control,
)


def test_single_pass_collection(tmp_path, monkeypatch):
    rows = [_control(row) for row in _captures(3)]
    source, contacts = _archive(tmp_path, rows)
    target = tmp_path / "audio.wav"
    scans = []
    original = AutomaticContactReader.iter_batches

    def batches(reader):
        scans.append(reader)
        yield from original(reader)

    def forbid_read(*args):
        pytest.fail("unexpected WAV readback")

    with monkeypatch.context() as patch:
        patch.setattr(AutomaticContactReader, "iter_batches", batches)
        patch.setattr(wave.Wave_read, "readframes", forbid_read)
        patch.setattr(replay_audio, "_select_renderer",
                      lambda *_: Probe(np.float32))
        result = replay_audio.render_observation_file(
            source, target, automatic_path=contacts)
    assert len(scans) == 1
    assert result["wav"] == replay_audio._wav_metrics(target)


def test_short_stream_rolls_back(tmp_path, monkeypatch):
    source, contacts = _archive(
        tmp_path, [_control(row) for row in _captures(2)])
    target = tmp_path / "audio.wav"
    target.write_bytes(b"previous")
    original = AutomaticContactReader.iter_batches

    def short(reader):
        yield next(original(reader))

    monkeypatch.setattr(AutomaticContactReader, "iter_batches", short)
    with pytest.raises(ValueError, match="incomplete control intervals"):
        replay_audio.finalize_observation_render(
            source, target, automatic=contacts, renderer=Probe(np.float32))
    assert target.read_bytes() == b"previous"
    assert not list(tmp_path.glob("*.partial"))


def test_gate_crosses_windows_and_excludes_partial_block():
    metrics = WavMetrics(2, 48000)
    frames = np.zeros((2401, 2), dtype="<i2")
    frames[:1200, 0] = 16384
    frames[-1, 1] = -32767
    for block in np.split(frames, [40, 600, 1210, 1500]):
        metrics.add(block)
    result = metrics.report()
    assert result["peak"] == 32767 / 32768
    assert result["gated"]["window_count"] == 1
    assert result["gated"]["rms"] == pytest.approx(0.5 / np.sqrt(2))
    assert result["gated"]["fraction"] == pytest.approx(1200 / 2401)
