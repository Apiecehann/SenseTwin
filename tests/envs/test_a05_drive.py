"""Drive capture is independent of A05 receiver publication and storage."""

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import (
    aud05_capture as raw, aud05_drive as drive, run_one, strict_audio,
)
from sensetwin.envs.sim2real_bench.empirical_a05 import instrument, settled
from tests.envs.test_a05_strings import calibration, context, set_pose, tuning
from tests.envs.test_benchmark_strict_audio import environment


def test_seed42():
    path = Path(__file__).parent / "fixtures" / "seed42.npz"
    with np.load(path, allow_pickle=False) as d:
        preload = d["preload_n"].item()
        shared = settled(preload, sympathetic=True)
        args = d["tip_m"], d["angles_rad"]
        n, t = drive.interpolate(*args, shared)
        single, _ = drive.interpolate(*args, settled(preload))
        assert d["stride"] == raw.STRIDE
        assert d["sample_rate"] == raw.SR
        assert n.shape == (1056000, 2)
        assert sha256(n.tobytes()).hexdigest() == d["shared_sha256"]
        assert sha256(t.tobytes()).hexdigest() == d["tips_sha256"]
        assert np.max(np.abs(single - n[:, :1])) <= 1e-18


def run(task):
    ctx = context()
    ctx.target_hz = 440
    ctx.initial_cents = 20
    env = environment(ctx)
    assert strict_audio.start(env, ctx, task)
    for step in range(1, 9):
        set_pose(ctx, .004, .02 + .02 * (step - 1))
        ctx.on_contact_substep(ctx, step / 240)
        env.sim.step += 1
    strict_audio.publish(env, ctx)
    return strict_audio.finish_attempt(ctx, 1, True, {})


def test_record_only(tmp_path, monkeypatch):
    monkeypatch.setattr(drive, "numeric", None)
    monkeypatch.setattr(strict_audio, "_start_receiver", None)
    monkeypatch.setattr(sys, "argv", ["run", raw.TASK, "--drive-only"])
    task = run_one.resolve(run_one.options())
    result = run(task)
    assert result.patches is None
    path = tmp_path / "strict_audio.npz"
    strict_audio.save(result, path, task)
    assert not path.exists()
    data = raw.load(tmp_path / "strict_audio_drive.npz").data
    assert data["rows"].shape == (9, 8)
    assert data["factory"].item() == raw.identity(instrument)


def test_realtime_default(tmp_path):
    task = strict_audio.configure(tuning(), calibration)
    result = run(task)
    strict_audio.save(result, tmp_path / "strict.npz", task)
    assert result.raw is None
    assert [p.name for p in tmp_path.iterdir()] == ["strict.npz"]


def test_separate_files(tmp_path):
    task = strict_audio.configure(
        tuning(), calibration, record_drive=True, persist=False,
    )
    strict_audio.save(run(task), tmp_path / "audio.npz", task)
    assert [p.name for p in tmp_path.iterdir()] == ["audio_drive.npz"]


def test_offline(tmp_path):
    task = strict_audio.configure(tuning(), calibration, record_drive=True)
    result = run(task)
    strict_audio.save(result, tmp_path / "audio.npz", task)
    path = tmp_path / "audio_drive.npz"
    with pytest.raises(ValueError, match="factory"):
        next(drive.offline(path, instrument))
    replay = drive.offline(path, calibration, block_size=331)
    pressure = np.vstack([b.pressure_pa for b in replay])
    np.testing.assert_array_equal(pressure, result.pressure[0])


@pytest.mark.parametrize("invalid", [0, 201, 400])
def test_clock(invalid):
    ctx = context()
    ctx.target_hz, ctx.initial_cents = 440, 20
    raw.Capture(ctx, None, None)
    with pytest.raises(ValueError, match="physics step"):
        ctx.on_contact_substep(ctx, invalid / raw.SR)


@pytest.mark.parametrize("key", ["ticks", "binding"])
def test_reject_invalid(tmp_path, key):
    result = run(raw.configure(tuning(), only=True))
    data = result.raw.data
    data[key].flat[0] = 1
    path = tmp_path / "drive.npz"
    np.savez(path, **data, digest=raw.checksum(data))
    with pytest.raises(ValueError):
        raw.load(path)


def test_empirical_calibration(tmp_path):
    task = strict_audio.configure(tuning(), instrument, record_drive=True)
    result = run(task)
    path = tmp_path / "strict.npz"
    strict_audio.save(result, path, task)
    drive_path = tmp_path / "strict_drive.npz"
    with np.load(path) as data:
        assert data["drive_sha256"].item() == raw.load(drive_path).digest
    block = next(drive.offline(drive_path, instrument))
    np.testing.assert_array_equal(block.pressure_pa, result.pressure[0])


def test_explicit_replacement(tmp_path):
    result = run(raw.configure(tuning(), only=True))
    path = tmp_path / "drive.npz"
    result.raw.save(path)
    with pytest.raises(ValueError, match="replacement.*recapture"):
        next(drive.offline(path, calibration, replace=True))
