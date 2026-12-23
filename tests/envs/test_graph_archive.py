"""Check fresh-process replay, format gates and failed publications."""

from dataclasses import replace
import json
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import (
    aud05_capture, audio_publication, audio_replay, strict_audio,
    strict_recording,
)
from tests.envs.test_a05_strings import calibration, context, set_pose, tuning
from tests.envs.test_benchmark_strict_audio import environment
from tests.envs.test_benchmark_audio_archive import ARCHIVE, _record


def _both(folder, frames=1):
    task = strict_audio.configure(
        tuning(), calibration, record_drive=True, microphone_seed=47,
    )
    ctx = context()
    ctx.target_hz, ctx.initial_cents = 440, 20
    env = environment(ctx)
    strict_audio.start(env, ctx, task)
    for frame in range(frames):
        for i in range(8):
            set_pose(ctx, .004, .02)
            ctx.on_contact_substep(ctx, (8 * frame + i + 1) / 240)
            env.sim.step += 1
        strict_audio.publish(env, ctx)
    recording = strict_audio.finish(ctx, frames)
    strict_audio.save(recording, folder / "mic.npz", task)
    return recording


def test_checkpoint_tail(tmp_path):
    from sensetwin.sensors.audio.pbr_engine.render.string_archive import (
        restore,
    )

    ref = _both(tmp_path, 3)
    live, nuts, tips = restore(ref.payload, ref.digest, 4800)
    live.render(0, nuts[:317], tips[:317])
    snapshot = live.checkpoint()
    live.render(317, nuts[317:], tips[317:])
    retry = snapshot.replay(317, nuts[317:], tips[317:])
    assert snapshot.position == 317
    expected = np.vstack(ref.pressure)[317:]
    np.testing.assert_array_equal(retry.pressure_pa, expected)
    np.testing.assert_array_equal(strict_recording.trace(retry),
                                  np.vstack(ref.evidence)[317:])


def test_independent_process(tmp_path, monkeypatch):
    _record(tmp_path, monkeypatch)
    _both(tmp_path, 3)
    script = """
from pathlib import Path
import sys

import numpy as np

from sensetwin.envs.sim2real_bench import (
    audio_preview, audio_replay, aud05_drive, strict_recording,
)
from tests.envs.test_a05_strings import calibration
from tests.envs.test_benchmark_audio_archive import _cpu_drive

folder = Path(sys.argv[1])
audio_preview._PairSession.render_core = _cpu_drive
audio_replay.replay(folder / audio_replay.ARCHIVE, 3)
ref = strict_recording.replay(folder / "mic.npz")
for size in (200, 317, 4800):
    blocks = aud05_drive.offline(
        folder / "mic_drive.npz", calibration, block_size=size,
    )
    data = list(blocks)
    pressure = np.vstack([b.pressure_pa for b in data])
    work = np.vstack([strict_recording.trace(b) for b in data])
    np.testing.assert_array_equal(pressure, np.vstack(ref.pressure))
    np.testing.assert_array_equal(work, np.vstack(ref.evidence))
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path)],
                   check=True, timeout=120)


@pytest.mark.parametrize("field", ["graph", "materials", "seed", "version"])
def test_a04_header(tmp_path, monkeypatch, field):
    _record(tmp_path, monkeypatch)
    with ZipFile(tmp_path / ARCHIVE) as archive:
        header = json.loads(archive.read("manifest.json"))
    del header[field]
    if field == "version":
        header[field] = 2
    path = tmp_path / "bad.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(header))
    with pytest.raises(ValueError, match="recapture"):
        audio_replay.replay(path, 3)


def _modify(path, key, value):
    with np.load(path) as data:
        fields = dict(data)
    if value is None:
        del fields[key]
    else:
        fields[key] = value
    np.savez(path, **fields)


@pytest.mark.parametrize("key,value", [
    ("version", 1), ("scene_digest", "changed"), ("rows", None),
    ("calibration", ""), ("factory", None), ("ticks", None),
])
def test_raw_binding(tmp_path, key, value):
    _both(tmp_path)
    path = tmp_path / "mic_drive.npz"
    _modify(path, key, value)
    with pytest.raises(ValueError, match="recapture"):
        aud05_capture.load(path)


@pytest.mark.parametrize("key,value", [
    ("strict_version", 2), ("evidence", None), ("world", 2),
    ("scene_digest", "changed"), ("microphone_json", None),
])
def test_strict_binding(tmp_path, key, value):
    _both(tmp_path)
    path = tmp_path / "mic.npz"
    _modify(path, key, value)
    with pytest.raises(ValueError, match="recapture"):
        strict_recording.replay(path)


def test_first_difference(tmp_path):
    recording = _both(tmp_path)
    evidence = recording.evidence.copy()
    evidence[0, 77, 4] += 1
    with pytest.raises(ValueError, match="work.*frame 0.*77, 4"):
        replace(recording, evidence=evidence).verify()


def _interrupt(*args):
    raise OSError("injected")


def test_interrupted(tmp_path, monkeypatch):
    recording = _both(tmp_path)
    path = tmp_path / ARCHIVE
    path.write_bytes(b"existing")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    monkeypatch.setattr(audio_publication.os, "link", _interrupt)
    with pytest.raises(OSError, match="injected"):
        _record(tmp_path, monkeypatch)
    with pytest.raises(OSError, match="injected"):
        recording.raw.save(tmp_path / "mic_drive.npz")
    with pytest.raises(OSError, match="injected"):
        recording.save(tmp_path / "new.npz")
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_preserve_existing_capture(tmp_path, monkeypatch):
    recording = _both(tmp_path)
    path = tmp_path / ARCHIVE
    path.write_bytes(b"historical")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(FileExistsError):
        _record(tmp_path, monkeypatch)
    with pytest.raises(FileExistsError):
        recording.raw.save(tmp_path / "mic_drive.npz")
    with pytest.raises(FileExistsError):
        recording.save(tmp_path / "mic.npz")
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_failed_encoder_never_visible(tmp_path, monkeypatch):
    recording = _both(tmp_path)
    path = tmp_path / "interrupted.npz"

    def fail(stream, **fields):
        stream.write(b"partial")
        assert not path.exists()
        raise OSError("disk full")

    before = set(tmp_path.iterdir())
    monkeypatch.setattr(np, "savez_compressed", fail)
    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError, match="disk full"):
        recording.raw.save(path)
    with pytest.raises(OSError, match="disk full"):
        recording.save(path)
    assert set(tmp_path.iterdir()) == before
