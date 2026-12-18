"""Lifecycle, reuse, reset and host-boundary tests for audio coordination."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from sensetwin.envs.audio_source import audio_source_group  # noqa: E402
from sensetwin.learning.policies.adapter_sensed import (  # noqa: E402
    _SensedMixin,
)
from sensetwin.sensors.audio.audio_sensor import (  # noqa: E402
    AudioSensor,
    AudioSensorCfg,
)
from sensetwin.sim.audio import (  # noqa: E402
    AudioSourceSimulator,
    AudioStepInputs,
    AudioStepRuntime,
)
from sensetwin.sim.audio.host import audio_host_view  # noqa: E402

_DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA unavailable"
        ),
    ),
]


def _sensor(monkeypatch, device, num_envs=2):
    base = AudioSensor.__mro__[1]
    monkeypatch.setattr(base, "_register_callbacks", lambda self: None)
    monkeypatch.setattr(base, "_initialize_impl", lambda self: None)
    cfg = AudioSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot", n_mels=4, n_frames=3
    )
    sensor = AudioSensor(cfg)
    sensor._num_envs = num_envs
    sensor._device = device
    sensor._initialize_impl()
    return sensor


def _runtime(monkeypatch, device="cpu", num_envs=2):
    sensor = _sensor(monkeypatch, device, num_envs)
    source = AudioSourceSimulator(num_envs, n_mels=4, device=device)
    counts = {"provider": 0, "sample": 0}
    pose = torch.zeros((num_envs, 7), dtype=torch.float32, device=device)
    pose[:, 6] = 1.0
    inputs = AudioStepInputs(
        torch.ones(num_envs, device=device),
        torch.full((num_envs,), 0.5, device=device),
        0.02,
        pose,
    )

    def provider(step_id):
        counts["provider"] += 1
        return inputs

    original = sensor.ingest_device

    def sample(frame):
        counts["sample"] += 1
        return original(frame)

    monkeypatch.setattr(sensor, "ingest_device", sample)
    runtime = AudioStepRuntime(
        source, sensor, provider, sensor_name="mic"
    )
    return runtime, counts, inputs


@pytest.mark.parametrize("device", _DEVICES)
def test_duplicate_and_next_step_prepare_exactly_once(monkeypatch, device):
    runtime, counts, _ = _runtime(monkeypatch, device)
    first = runtime.prepare(7)
    view = runtime.view()
    assert runtime.prepare(7) is first
    assert runtime.view() is view
    assert counts == {"provider": 1, "sample": 1}
    second = runtime.prepare(8)
    assert second is first
    assert second.step_id == 8
    assert runtime.prepare(8) is second
    assert counts == {"provider": 2, "sample": 2}


@pytest.mark.parametrize("device", _DEVICES)
def test_diagnostic_view_isolated_from_policy(monkeypatch, device):
    runtime, counts, _ = _runtime(monkeypatch, device)
    runtime.prepare(3)
    group = SimpleNamespace(name="audio", terms=("mic",))
    env = SimpleNamespace(
        _audio_source_runtime=runtime,
        cfg=SimpleNamespace(sensors=SimpleNamespace(audio_observe=("mic",))),
        sim=SimpleNamespace(get_physics_step_count=lambda: 3),
        spec=SimpleNamespace(observations=SimpleNamespace(groups=(group,))),
        sensed_group=lambda name: audio_source_group(env, name),
    )
    with pytest.raises(RuntimeError, match="PBR"):
        _SensedMixin._native_sensed(None, env, "audio")
    policy = runtime.view()
    assert policy.device.type == torch.device(device).type
    assert policy.data_ptr() == runtime.view().data_ptr()
    recorded = audio_host_view(runtime)
    assert recorded.shape == (2, 4, 3, 1)
    assert recorded.dtype.name == "float32"
    assert counts == {"provider": 1, "sample": 1}
    assert runtime.view().data_ptr() == policy.data_ptr()


@pytest.mark.parametrize("device", _DEVICES)
def test_reset_clears_source_sampler_and_cache_together(monkeypatch, device):
    runtime, counts, inputs = _runtime(monkeypatch, device)
    runtime.prepare(4)
    mask = torch.tensor([True, False], device=device)
    retained = runtime.view()[1, :, :, 0].clone()
    runtime.reset(mask)
    assert runtime.key is None
    assert runtime.source.generation == 1
    assert runtime.sensor._device_sampler.generation == 1
    assert torch.count_nonzero(runtime.source.frame.valid_mask[mask]) == 0
    assert torch.count_nonzero(runtime.sensor._device_sampler.ring[0] + 8) == 0
    assert torch.equal(runtime.sensor._device_sampler.ring[1], retained)
    with pytest.raises(RuntimeError, match="not been prepared"):
        runtime.view()
    runtime.prepare(4)
    assert runtime.key == (4, 1)
    assert counts == {"provider": 2, "sample": 2}
    assert runtime.source.frame.generation == 1


@pytest.mark.parametrize("device", _DEVICES)
def test_external_generation_change_invalidates_before_same_step(monkeypatch,
                                                                 device):
    runtime, counts, _ = _runtime(monkeypatch, device)
    runtime.prepare(5)
    runtime.source.reset(torch.ones(2, dtype=torch.bool, device=device))
    with pytest.raises(RuntimeError, match="not been prepared"):
        runtime.view()
    assert torch.count_nonzero(runtime.sensor._device_sampler.ring + 8) == 0
    runtime.prepare(5)
    assert runtime.key == (5, 1)
    assert counts == {"provider": 2, "sample": 2}


@pytest.mark.parametrize("device", _DEVICES)
def test_online_prepare_and_policy_read_avoid_host_reads(monkeypatch, device):
    runtime, _, _ = _runtime(monkeypatch, device)

    def forbidden(*args, **kwargs):
        pytest.fail("online audio performed a host read")

    with monkeypatch.context() as patch:
        for name in ("cpu", "numpy", "item"):
            patch.setattr(torch.Tensor, name, forbidden)
        runtime.prepare(0)
        runtime.prepare(0)
        runtime.view()
        assert audio_source_group(
            SimpleNamespace(cfg=SimpleNamespace(sensors=object())), "audio"
        ) is None


def test_only_explicit_host_consumption_performs_d2h(monkeypatch):
    runtime, _, _ = _runtime(monkeypatch)
    calls = []
    original = torch.Tensor.cpu

    def counted(tensor, *args, **kwargs):
        calls.append(tensor.device)
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", counted)
    runtime.prepare(1)
    runtime.view()
    assert calls == []
    audio_host_view(runtime)
    assert calls == [torch.device("cpu")]


def test_unprepared_reads_never_implicitly_prepare(monkeypatch):
    runtime, counts, _ = _runtime(monkeypatch)
    with pytest.raises(RuntimeError, match="not been prepared"):
        runtime.view()
    assert counts == {"provider": 0, "sample": 0}


@pytest.mark.parametrize("device", _DEVICES)
def test_same_step_partial_reset_preserves_unselected_state(monkeypatch,
                                                            device):
    runtime, counts, _ = _runtime(monkeypatch, device, num_envs=3)
    runtime.prepare(3)
    runtime.prepare(4)
    energy = runtime.source.energy.clone()
    ring = runtime.sensor._device_sampler.ring.clone()
    mask = torch.tensor([True, False, False], device=device)
    runtime.reset(mask)
    with pytest.raises(RuntimeError, match="not been prepared"):
        runtime.view()
    assert torch.count_nonzero(runtime.source.energy[0]) == 0
    assert torch.count_nonzero(runtime.sensor._device_sampler.ring[0] + 8) == 0
    runtime.prepare(4)
    assert torch.equal(runtime.source.energy[1:], energy[1:])
    assert torch.equal(runtime.sensor._device_sampler.ring[1:], ring[1:])
    assert runtime.source.energy[0] > 0
    assert not torch.equal(runtime.sensor._device_sampler.ring[0], ring[0])
    assert counts == {"provider": 3, "sample": 3}
    energy = runtime.source.energy.clone()
    ring = runtime.sensor._device_sampler.ring.clone()
    runtime.prepare(5)
    assert not torch.equal(runtime.source.energy, energy)
    assert not torch.equal(runtime.sensor._device_sampler.ring, ring)
    assert counts == {"provider": 4, "sample": 4}


@pytest.mark.parametrize("device", _DEVICES)
def test_same_step_reset_masks_OR_and_intersect_provider(monkeypatch, device):
    runtime, counts, inputs = _runtime(monkeypatch, device, num_envs=3)
    runtime.prepare(1)
    runtime.prepare(2)
    energy = runtime.source.energy.clone()
    ring = runtime.sensor._device_sampler.ring.clone()
    provider_mask = torch.tensor([True, False, True], device=device)

    def provider(step):
        counts["provider"] += 1
        return replace(inputs, env_mask=provider_mask)

    runtime._input_provider = provider
    runtime.reset(torch.tensor([True, False, False], device=device))
    runtime.reset(torch.tensor([False, True, False], device=device))
    runtime.prepare(2)
    assert torch.equal(
        runtime.source.frame.valid_mask,
        torch.tensor([True, False, False], device=device),
    )
    assert runtime.source.energy[0] > 0
    assert torch.count_nonzero(runtime.source.energy[1]) == 0
    assert torch.equal(runtime.source.energy[2], energy[2])
    assert not torch.equal(runtime.sensor._device_sampler.ring[0], ring[0])
    assert torch.count_nonzero(runtime.sensor._device_sampler.ring[1] + 8) == 0
    assert torch.equal(runtime.sensor._device_sampler.ring[2], ring[2])
    assert counts == {"provider": 3, "sample": 3}
    runtime.prepare(3)
    assert torch.equal(runtime.source.frame.valid_mask, provider_mask)
    assert runtime.source.energy[1] == 0
    assert runtime.source.energy[2] != energy[2]
    assert counts == {"provider": 4, "sample": 4}


@pytest.mark.parametrize("device", _DEVICES)
def test_external_partial_and_empty_reset_are_lane_local(monkeypatch,
                                                         device):
    runtime, counts, _ = _runtime(monkeypatch, device, num_envs=3)
    runtime.prepare(5)
    ring = runtime.sensor._device_sampler.ring.clone()
    mask = torch.tensor([True, False, True], device=device)
    provider = runtime._input_provider
    resets = []
    provider_mask = torch.tensor([True, True, False], device=device)

    def wrapped(step):
        return replace(provider(step), env_mask=provider_mask)

    wrapped.reset = lambda selected: resets.append(selected.clone())
    runtime._input_provider = wrapped
    runtime.source.reset(mask)
    with pytest.raises(RuntimeError, match="not been prepared"):
        runtime.view()
    assert len(resets) == 1
    assert torch.equal(resets[0], mask)
    assert torch.count_nonzero(runtime.sensor._device_sampler.ring[0] + 8) == 0
    assert torch.count_nonzero(runtime.sensor._device_sampler.ring[2] + 8) == 0
    assert torch.equal(runtime.sensor._device_sampler.ring[1], ring[1])
    runtime.prepare(5)
    expected = torch.tensor([True, False, False], device=device)
    assert torch.equal(runtime.source.frame.valid_mask, expected)
    assert counts == {"provider": 2, "sample": 2}
    key, view = runtime.key, runtime.view()
    before_empty = runtime.sensor._device_sampler.ring.clone()
    generation = runtime.source.generation
    empty = torch.zeros(3, dtype=torch.bool, device=device)
    runtime.reset(empty)
    runtime.source.reset(empty)
    assert runtime.key == key
    assert runtime.view() is view
    assert runtime.source.generation == generation
    assert torch.equal(runtime.sensor._device_sampler.ring, before_empty)
