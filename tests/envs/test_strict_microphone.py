"""Strict ADC signal identity, selection and replay boundaries."""

import sys
from dataclasses import replace
from itertools import combinations

import h5py
import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import run_one, strict_audio
from sensetwin.envs.sim2real_bench.collector_hdf5 import EpisodeCapture
from sensetwin.envs.sim2real_bench.collector_hdf5_sensors import (
    write_sensors,
)
from sensetwin.envs.sim2real_bench.strict_recording import OUTPUTS, replay
from sensetwin.sensors.audio.online_pbr import CausalMel
from tests.envs.test_a05_strings import calibration, context, set_pose, tuning
from tests.envs.test_benchmark_strict_audio import environment, recording


def test_full_scale(recording):
    assert recording.microphone.device.model == "empirical_reference"
    adc = recording.adc[0]
    samples = adc / (1 << 23)
    expected = CausalMel(64, 16).push(samples)
    np.testing.assert_array_equal(recording.patches[0], expected)
    raw = CausalMel(64, 16).push(recording.pressure[0, :, 0])
    assert not np.array_equal(raw, expected)


def test_overrides(monkeypatch, tmp_path, recording):
    args = [
        "run_one", tuning().task_id, "--strict-audio",
        "tests.envs.test_a05_strings:calibration",
        "--microphone-overrides", '{"bits":8,"response_fir":[0.5,0.5]}',
        "--microphone-seed", "8", "--verify-strict-audio",
    ]
    monkeypatch.setattr(sys, "argv", args)
    task = run_one.resolve(run_one.options())
    ctx = context()
    env = environment(ctx)
    strict_audio.start(env, ctx, task)
    for step in range(1, 17):
        set_pose(ctx, .004, .02 * step)
        ctx.on_contact_substep(ctx, step / 240)
        env.sim.step += 1
        if step % 8 == 0:
            strict_audio.publish(env, ctx)
    path = tmp_path / "custom.npz"
    strict_audio.finish(ctx, 2).save(path)
    restored = replay(path)
    assert restored.microphone.seed == 8
    assert restored.microphone.device.bits == 8
    np.testing.assert_array_equal(restored.pressure[0], recording.pressure[0])
    assert np.max(abs(restored.adc)) <= 128
    assert not np.array_equal(restored.patches[0], recording.patches[0])


def test_no_arrival_direction():
    with pytest.raises(ValueError, match="arrival evidence"):
        strict_audio.configure(
            tuning(), calibration, microphone_overrides={"polar_pressure": .5},
        )


def test_old_archive(tmp_path):
    path = tmp_path / "old.npz"
    np.savez(path, pressure_pa=[0], observed=[0])
    with pytest.raises(ValueError, match="version 2"):
        replay(path)


def test_compare(recording):
    patches = np.nextafter(recording.patches, np.float32(0))
    replace(recording, patches=patches).verify()
    with pytest.raises(ValueError, match="identity"):
        replace(recording, patches=patches[:, :, 1:]).verify()
    with pytest.raises(ValueError, match="ADC replay"):
        replace(recording, adc=recording.adc + 1).verify()
    with pytest.raises(ValueError, match="identity"):
        mic = replace(recording.microphone, seed=1)
        replace(recording, microphone=mic).verify()


def test_receiver_clock(recording, tmp_path):
    path = tmp_path / "drift.npz"
    recording.save(path)
    with np.load(path) as data:
        changed = dict(data)
    changed["sample_rate"] = 48000.0000001
    np.savez(path, **changed)
    with pytest.raises(ValueError, match="sample rate"):
        replay(path)


@pytest.mark.parametrize("outputs", [
    group for count in range(5)
    for group in combinations(sorted(OUTPUTS), count)
])
def test_selection(recording, outputs, tmp_path):
    task = strict_audio.configure(tuning(), calibration, outputs=outputs)
    path = tmp_path / "selected.npz"
    strict_audio.save(recording, path, task)
    if not outputs:
        assert not path.exists()
        return
    with np.load(path) as data:
        assert data["model"].tobytes() == recording.payload
        assert ("adc_codes" in data) == ("adc" in outputs)
        assert ("pressure_pa" in data) == ("pa" in outputs)
        assert ("observed" in data) == ("features" in outputs)
        assert ("microphone_json" in data) == ("config" in outputs)
    if len(outputs) < 4:
        with pytest.raises(ValueError, match="incomplete"):
            replay(path)


def test_omit_hdf5_features(recording, tmp_path):
    capture = EpisodeCapture(contract=dict(
        strict_receiver=True, strict_features=False,
    ))
    capture.pointcloud.append(np.zeros((2, 3)))
    capture.jaw_force.append(np.zeros(6))
    with h5py.File(tmp_path / "selected.h5", "w") as file:
        write_sensors(file, capture, recording.patches, np.zeros(1))
        assert "audio:mic" not in file["observation.sensors"]
