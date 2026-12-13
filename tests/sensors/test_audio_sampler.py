"""CPU/CUDA parity and boundary tests for online audio device sampling."""
from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sensetwin.sensors.audio.audio_sensor import (  # noqa: E402
    AudioSensor,
    AudioSensorCfg,
)
from sensetwin.sensors.audio.sampler import AudioMelSampler  # noqa: E402
from sensetwin.sim.audio import (  # noqa: E402
    AudioSourceFrame,
    AudioSourceSimulator,
)

_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"
)
_DEVICES = ["cpu", pytest.param("cuda", marks=_CUDA)]


@pytest.fixture
def make_sensor(monkeypatch):
    base = AudioSensor.__mro__[1]
    monkeypatch.setattr(base, "_register_callbacks", lambda self: None)
    monkeypatch.setattr(base, "_initialize_impl", lambda self: None)

    def make(device="cpu", **kwargs):
        cfg = AudioSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            n_mels=8,
            n_frames=4,
            **kwargs,
        )
        sensor = AudioSensor(cfg)
        sensor._num_envs = 2
        sensor._device = device
        sensor._initialize_impl()
        return sensor

    return make


def _frame(spectrum, valid, step_id):
    envs = spectrum.shape[0]
    scalar = dict(dtype=torch.float32, device=spectrum.device)
    return AudioSourceFrame(
        force=torch.zeros(envs, **scalar),
        speed=torch.zeros(envs, **scalar),
        impulse=torch.zeros(envs, **scalar),
        activity=torch.zeros(envs, **scalar),
        energy=torch.zeros(envs, **scalar),
        spectrum=spectrum,
        pose=torch.zeros((envs, 7), **scalar),
        step_id=step_id,
        valid_mask=valid,
        generation=0,
    )


def _forbidden_host_read(*args, **kwargs):
    pytest.fail("device sampler performed a host read")


@pytest.mark.parametrize("device", _DEVICES)
def test_device_sequence_matches_legacy_ingest(device, make_sensor) -> None:
    sensor = make_sensor(device)
    source = AudioSourceSimulator(2, n_mels=8, device=device)
    pose = torch.tensor(
        [[0, 0, 0, 0, 0, 0, 1]] * 2,
        dtype=torch.float32,
        device=device,
    )
    forces = ([1.0, 3.0], [1.2, 2.0], [0.0, 0.0], [4.0, 0.5])
    speeds = ([0.2, 0.4], [0.3, 0.1], [0.0, 0.0], [0.6, 0.2])
    for step_id, (force, speed) in enumerate(zip(forces, speeds)):
        frame = source.update(
            torch.tensor(force, device=device),
            torch.tensor(speed, device=device),
            1 / 30, pose, step_id,
        )
        actual = sensor.ingest_device(frame)
        expected = sensor.ingest(step_id / 30, force, speed)
        torch.testing.assert_close(
            actual[..., 0], torch.as_tensor(expected, device=device),
            rtol=3.0e-5, atol=3.0e-6,
        )


def test_duplicate_step_returns_same_view_without_advancing() -> None:
    sampler = AudioMelSampler(2, 3, 3, "cpu")
    spectrum = torch.tensor([[1.0, 0.1, 0.01], [0.2, 0.4, 0.8]])
    valid = torch.ones(2, dtype=torch.bool)
    first = sampler.sample(_frame(spectrum, valid, 7))
    snapshot = first.clone()
    duplicate = sampler.sample(_frame(spectrum * 0.01, valid, 7))
    assert duplicate is first
    assert sampler.last_step_id == 7
    torch.testing.assert_close(first, snapshot)


def test_source_generation_change_resamples_same_step() -> None:
    sampler = AudioMelSampler(2, 3, 3, "cpu")
    valid = torch.ones(2, dtype=torch.bool)
    first = sampler.sample(_frame(torch.ones(2, 3), valid, 7))
    snapshot = first.clone()
    changed = replace(
        _frame(torch.full((2, 3), 0.01), valid, 7), generation=1
    )
    second = sampler.sample(changed)
    assert second is not first
    assert sampler.last_step_id == 7
    assert sampler._frame_generation == 1
    assert torch.all(second[:, :, -1] < snapshot[:, :, -1])


def test_invalid_environments_do_not_advance_ring() -> None:
    sampler = AudioMelSampler(2, 3, 3, "cpu")
    valid = torch.tensor([True, False])
    first = sampler.sample(_frame(torch.ones(2, 3), valid, 0))
    retained = first[1].clone()
    snapshot = first.clone()
    second = sampler.sample(
        _frame(torch.full((2, 3), 0.01), valid, 1)
    )
    torch.testing.assert_close(second[1], retained)
    torch.testing.assert_close(second[0, :, :-1], snapshot[0, :, 1:])
    assert sampler.last_step_id == 1


def test_output_is_a_view_valid_until_next_sample_or_reset() -> None:
    sampler = AudioMelSampler(2, 3, 3, "cpu")
    valid = torch.ones(2, dtype=torch.bool)
    first = sampler.sample(_frame(torch.ones(2, 3), valid, 0))
    assert first.untyped_storage().data_ptr() == (
        sampler.ring.untyped_storage().data_ptr()
    )
    snapshot = first.clone()
    second = sampler.sample(_frame(torch.zeros(2, 3), valid, 1))
    assert second is not first
    assert not torch.equal(first, snapshot)
    sampler.reset(torch.tensor([True, False]))
    assert sampler.output is not second
    assert torch.count_nonzero(second[0] + 8.0) == 0


def test_partial_reset_preserves_unselected_rows_and_clears_guard() -> None:
    sampler = AudioMelSampler(3, 2, 3, "cpu")
    valid = torch.ones(3, dtype=torch.bool)
    sampler.sample(_frame(torch.ones(3, 2), valid, 4))
    retained = sampler.ring[1].clone()
    sampler.reset(torch.tensor([True, False, True]))
    assert sampler.generation == 1
    assert sampler.last_step_id is None
    assert torch.count_nonzero(sampler.ring[[0, 2]] + 8.0) == 0
    torch.testing.assert_close(sampler.ring[1], retained)
    sampler.sample(_frame(torch.full((3, 2), 0.01), valid, 4))
    assert sampler.last_step_id == 4
    before = sampler.ring.clone()
    sampler.reset(torch.zeros(3, dtype=torch.bool))
    assert sampler.generation == 2
    torch.testing.assert_close(sampler.ring, before)


@pytest.mark.parametrize("device", _DEVICES)
def test_device_path_has_no_host_reads(device, make_sensor, monkeypatch):
    sensor = make_sensor(device)
    frame = _frame(
        torch.ones(2, 8, device=device),
        torch.ones(2, dtype=torch.bool, device=device),
        0,
    )
    with monkeypatch.context() as patch:
        for name in ("cpu", "numpy", "item"):
            patch.setattr(torch.Tensor, name, _forbidden_host_read)
        first = sensor.ingest_device(frame)
        duplicate = sensor.ingest_device(frame)
        view = sensor.frames_mel_device()
        sensor.reset_device(torch.tensor([True, False], device=device))
        sensor.reset_device()
    assert duplicate is first
    assert view is first
    assert sensor._device_sampler.generation == 2


def test_sensor_device_entry_is_lazy_and_defaults_to_full_reset(make_sensor):
    sensor = make_sensor("cpu")
    assert sensor._device_sampler is None
    initial = sensor.frames_mel_device()
    assert initial.shape == (2, 8, 4, 1)
    assert initial.dtype == torch.float32
    assert torch.all(initial == -8.0)
    frame = _frame(torch.ones(2, 8), torch.ones(2, dtype=torch.bool), 0)
    sampled = sensor.ingest_device(frame)
    assert sensor.frames_mel_device() is sampled
    sensor.reset_device()
    assert sensor._device_sampler.generation == 1
    assert torch.all(sensor.frames_mel_device() == -8.0)


def test_bad_frames_do_not_advance_sampler_state() -> None:
    sampler = AudioMelSampler(2, 3, 3, "cpu")
    good = _frame(torch.ones(2, 3), torch.ones(2, dtype=torch.bool), 0)
    sampler.sample(good)
    before = sampler.ring.clone()
    cases = (
        (TypeError, object()),
        (TypeError, replace(
            good, step_id=1, spectrum=torch.ones(2, 3, dtype=torch.float64)
        )),
        (ValueError, replace(good, step_id=1, spectrum=torch.ones(3, 3))),
        (ValueError, replace(good, step_id=1, spectrum=torch.ones(2, 4))),
        (TypeError, replace(good, step_id=1, valid_mask=torch.ones(2))),
        (ValueError, replace(
            good, step_id=1, valid_mask=torch.ones(3, dtype=torch.bool)
        )),
    )
    for error, frame in cases:
        with pytest.raises(error):
            sampler.sample(frame)
        assert sampler.last_step_id == 0
        torch.testing.assert_close(sampler.ring, before)


def test_reset_and_sensor_configuration_mismatches_are_rejected(make_sensor):
    sampler = AudioMelSampler(2, 3, 3, "cpu")
    for mask in (torch.ones(2), torch.ones(3, dtype=torch.bool)):
        with pytest.raises((TypeError, ValueError)):
            sampler.reset(mask)
    sensor = make_sensor("cpu")
    sensor.frames_mel_device()
    sensor.cfg.n_mels = 9
    with pytest.raises(ValueError, match="configuration"):
        sensor.frames_mel_device()
    sensor.cfg.n_mels = 8
    sensor._device = "meta"
    with pytest.raises(ValueError, match="device"):
        sensor.frames_mel_device()


def test_frame_device_must_match_sensor(make_sensor) -> None:
    sensor = make_sensor("cpu")
    frame = _frame(
        torch.ones(2, 8, device="meta"),
        torch.ones(2, dtype=torch.bool, device="meta"),
        0,
    )
    with pytest.raises(ValueError, match="spectrum must be on"):
        sensor.ingest_device(frame)


def test_sampler_source_has_no_host_reads_or_excitation() -> None:
    path = Path("sensetwin/sensors/audio/sampler.py")
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = {
        node.attr for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
    }
    assert not calls.intersection({"cpu", "numpy", "item"})
    assert not any(name in source for name in (
        "material_spectrum", "frame.force", "frame.energy", "frame.impulse",
        "frame.activity",
    ))
