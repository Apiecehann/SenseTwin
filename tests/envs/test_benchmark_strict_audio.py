"""Scripted capture, publication and replay on a CPU instrument."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import collector_record, strict_audio
from sensetwin.envs.sim2real_bench.collector_audio_scene import MIC
from sensetwin.envs.sim2real_bench.collector_hdf5 import EpisodeCapture
from sensetwin.envs.sim2real_bench.strict_recording import replay
from tests.envs.test_a05_strings import calibration, context, set_pose, tuning
from tests.envs.test_benchmark_audio_preview import _Sensor, _read


def environment(ctx):
    sensor = _Sensor()
    sensor.cfg = NS(
        bind="world", pos=MIC, rot=(0, 0, 0, 1), sample_rate=48000,
        n_mels=64, n_frames=16,
    )
    sensor._num_envs = 1
    sensor._data = NS()
    ctx.scene["audio_mic"] = sensor
    sim = NS(step=8)
    sim.get_physics_step_count = lambda: sim.step
    cfg = NS(decimation=8, sensors=NS(audio_observe=("mic",)))
    return NS(cfg=cfg, sim=sim, scene=ctx.scene, num_envs=1)


def test_disabled_and_missing():
    task = tuning()
    assert strict_audio.selected(task, None) is task
    assert not strict_audio.start(None, None, task)
    assert strict_audio.finish(NS(), 0) is None
    with pytest.raises(ValueError, match="module:factory"):
        strict_audio.selected(task, "x")
    selected = strict_audio.configure(task, lambda ctx: None)
    ctx = context()
    env = environment(ctx)
    with pytest.raises(ValueError, match="Instrument"):
        strict_audio.start(env, ctx, selected)
    assert not vars(ctx.scene["audio_mic"]._data)
    env.cfg.sensors.audio_observe = ()
    with pytest.raises(ValueError, match="observed"):
        strict_audio.start(env, ctx, selected)


@pytest.mark.parametrize("ctx, reason", [
    (NS(continuum_water=object()), "entrainment"),
    (NS(scene={"beads_0": object()}), "independent losses"),
    (NS(scene={}), "verified work"),
])
def test_missing_physics(ctx, reason):
    with pytest.raises(ValueError, match=reason):
        strict_audio.start(None, ctx, strict_audio.configure(
            tuning(), calibration,
        ))


def start():
    task = strict_audio.selected(
        tuning(), "tests.envs.test_a05_strings:calibration",
    )
    ctx = context()
    env = environment(ctx)
    assert strict_audio.start(env, ctx, task)
    return env, ctx


def test_gaps():
    env, ctx = start()
    env.sim.step += 8
    with pytest.raises(ValueError, match="missing receiver"):
        strict_audio.publish(env, ctx)
    with pytest.raises(ValueError, match="current"):
        _read(env)
    env.sim.step += 8
    with pytest.raises(ValueError, match="clock"):
        strict_audio.publish(env, ctx)


@pytest.fixture(scope="module")
def recording():
    env, ctx = start()
    np.testing.assert_array_equal(_read(env), -8)
    for step in range(1, 9):
        set_pose(ctx, .004, .02 * step)
        ctx.on_contact_substep(ctx, step / 240)
        env.sim.step += 1
    strict_audio.publish(env, ctx)
    assert len(ctx.calls) == 8
    with pytest.raises(ValueError, match="incomplete"):
        strict_audio.finish(ctx, 2)
    result = strict_audio.finish(ctx, 1)
    np.testing.assert_array_equal(_read(env)[..., 0], result.patches)
    assert result.pressure.any()
    return result


def test_round_trip(recording, tmp_path):
    path = tmp_path / "strict_audio.npz"
    strict_audio.save(recording, path)
    restored = replay(path)
    assert restored.payload == recording.payload
    assert restored.reference == recording.reference
    assert restored.tension_n_rad == recording.tension_n_rad
    np.testing.assert_array_equal(restored.pressure, recording.pressure)
    np.testing.assert_array_equal(restored.patches, recording.patches)


@pytest.mark.parametrize("change", [
    dict(reference="another instrument"),
    dict(tension_n_rad=2.01),
])
def test_changed_calibration(recording, change, tmp_path):
    path = tmp_path / "mismatch.npz"
    with pytest.raises(ValueError, match="shaft calibration mismatch"):
        replace(recording, **change).verify().save(path)
    assert not path.exists()


@pytest.fixture
def model_data(recording):
    with np.load(BytesIO(recording.payload), allow_pickle=False) as model:
        return dict(model)


def repack(recording, data):
    stream = BytesIO()
    np.savez(stream, **data)
    payload = stream.getvalue()
    digest = sha256(payload).hexdigest()
    return replace(recording, payload=payload, digest=digest)


def test_changed_shaft(recording, model_data):
    angles = model_data["shaft.angles_rad"]
    np.testing.assert_array_equal(angles, [.02, *(.02 * np.arange(1, 9))])
    angles[0] += .001
    with pytest.raises(ValueError, match="shaft drive mismatch"):
        repack(recording, model_data).verify()


def test_changed_gain(recording, model_data):
    model_data["shaft.tension_n_rad"] = 3.
    recording = replace(recording, tension_n_rad=3.)
    with pytest.raises(ValueError, match="shaft drive mismatch"):
        repack(recording, model_data).verify()


def test_missing_shaft(recording, model_data):
    del model_data["shaft.angles_rad"]
    with pytest.raises(ValueError, match="invalid string evidence"):
        repack(recording, model_data).verify()


def test_reject_disagreement(recording, tmp_path):
    path = tmp_path / "invalid.npz"
    with pytest.raises(ValueError, match="pressure replay"):
        bad = replace(recording, pressure=recording.pressure + 1)
        bad.verify().save(path)
    assert not path.exists()
    with pytest.raises(ValueError, match="feature replay"):
        replace(recording, patches=recording.patches + 1).verify()
    with pytest.raises(ValueError, match="checksum"):
        replace(recording, digest="invalid").verify()


def test_collect_uses_receiver(recording, tmp_path, monkeypatch):
    written = {}

    def save(*args, **kwargs):
        written.update(kwargs)

    monkeypatch.setattr(collector_record, "write_episode", save)
    monkeypatch.setattr(collector_record, "synthesize_fast_audio_mel", None)
    result = dict(
        recording=recording, capture=EpisodeCapture(), times=[0.],
        events=[(0, 100, "ignored")], impacts=[], friction=[], seed=0,
        metrics={}, spec=None, forces=[0], speeds=[0], activities=[0],
    )
    collector_record.record_success(
        None, tuning(), result, index=0, control_hz=30,
        driver_dir=tmp_path, out_dir=tmp_path, tactile_type="none",
    )
    np.testing.assert_array_equal(written["audio_mel"], recording.patches)
    assert result["capture"].contract["strict_receiver"]
    result.pop("recording")
    task = strict_audio.configure(tuning(), calibration)
    with pytest.raises(ValueError, match="missing strict recording"):
        collector_record.record_success(
            None, task, result, index=0, control_hz=30,
            driver_dir=tmp_path, out_dir=tmp_path, tactile_type="none",
        )


def test_missing_driver_without_writer(tmp_path, recording):
    from sensetwin.envs.sim2real_bench import collector_runtime

    task = strict_audio.configure(tuning(), calibration)
    with pytest.raises(ValueError, match="missing strict recording"):
        collector_runtime._record_successful_attempt(
            None, None, task, {}, index=0, driver_dir=tmp_path,
            out_dir=tmp_path, tactile_type="none",
        )
    with pytest.raises(ValueError, match="incomplete strict recording"):
        collector_record.checked_recording(
            task, dict(recording=recording, times=[]),
        )


def test_hdf5_observed_pose_and_time(recording, tmp_path):
    import h5py
    from sensetwin.envs.sim2real_bench.collector_hdf5_sensors import (
        write_sensors,
    )

    capture = EpisodeCapture(contract=dict(strict_receiver=True))
    capture.pointcloud.append(np.zeros((2, 3)))
    capture.jaw_force.append(np.zeros(6))
    with h5py.File(tmp_path / "evidence.h5", "w") as file:
        write_sensors(file, capture, recording.patches, np.zeros(1))
        mic = file["observation.sensors/audio:mic"]
        np.testing.assert_allclose(mic["pose"][0, :3], MIC)
        np.testing.assert_allclose(mic["timing"][0, :3], 1 / 30)
        values = mic["values"][:]
        np.testing.assert_array_equal(values[..., 0], recording.patches)


def test_strict_options(monkeypatch):
    import sys
    from sensetwin.envs.sim2real_bench import run_one

    args = [
        "run_one", tuning().task_id, "--verify-strict-audio",
        "--no-save-strict-audio",
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        run_one.options()
    assert error.value.code == 2
    args.extend(["--strict-audio", "tests.envs.test_a05_strings:calibration"])
    task = run_one.resolve(run_one.options())
    assert task.verify_strict_audio
    assert not task.persist_strict_audio


def test_nonfinite_pressure_before_publication():
    env, ctx = start()
    pressure = np.full((strict_audio.WIDTH, 1), np.nan)
    ctx.strict_receiver.append(NS(start_sample=0, pressure_pa=pressure))
    env.sim.step += 8
    with pytest.raises(ValueError, match="nonfinite pressure"):
        strict_audio.publish(env, ctx)
    assert not ctx.strict_receiver.observed
