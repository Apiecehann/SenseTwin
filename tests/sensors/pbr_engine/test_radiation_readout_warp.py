"""Small-data contracts for deterministic CUDA fused modal readout."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_readout_warp as readout,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_device import (
    DeviceGainTrack,
)


@pytest.fixture
def cuda_runtime():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    warp = pytest.importorskip("warp")
    if warp.get_cuda_device_count() < 1:
        pytest.skip("Warp has no CUDA device")
    return torch, warp


def _inputs(modes=131, samples=11, seed=913):
    rng = np.random.default_rng(seed)
    return tuple(rng.normal(size=(modes, samples)) for _ in range(4))


def _cuda(torch, values):
    return tuple(torch.as_tensor(value, dtype=torch.float64, device="cuda")
                 for value in values)


def _run(torch, values):
    tensors = _cuda(torch, values)
    return readout.fused_modal_readout(tensors[:2], *tensors[2:])


def _expected(values):
    real, imag, velocity, accel = values
    return np.sum(real * velocity + imag * accel, axis=0)


def _finish(out, expected):
    torch = pytest.importorskip("torch")
    assert isinstance(out, torch.Tensor)
    assert out.is_cuda and out.dtype == torch.float64
    assert out.shape == expected.shape
    actual = readout.to_host(out)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)


def _track(torch, real, imag):
    return DeviceGainTrack(real=real, imag=imag, shape=real.shape,
                           device=real.device,
                           stream=torch.cuda.current_stream(real.device),
                           mode_kind="full")


def test_random_parity_across_mode_blocks(cuda_runtime):
    torch, _ = cuda_runtime
    values = _inputs()
    _finish(_run(torch, values), _expected(values))


def test_device_gain_track_and_pair_match(cuda_runtime):
    torch, _ = cuda_runtime
    values = _cuda(torch, _inputs())
    real, imag, velocity, accel = values
    track = _track(torch, real, imag)
    from_track = readout.fused_modal_readout(track, velocity, accel)
    from_pair = readout.fused_modal_readout((real, imag), velocity, accel)
    _finish(from_track, _expected(_inputs()))
    assert readout.to_host(from_track).tobytes() == (
        readout.to_host(from_pair).tobytes())


def test_static_gain_broadcast(cuda_runtime):
    torch, _ = cuda_runtime
    real, imag, velocity, accel = _inputs()
    static = _expected((real[:, :1], imag[:, :1], velocity, accel))
    out = _run(torch, (real[:, :1], imag[:, :1], velocity, accel))
    _finish(out, static)


def test_complex_coherent_cancellation(cuda_runtime):
    torch, _ = cuda_runtime
    modes, samples = 128, 7
    rng = np.random.default_rng(47)
    gain = rng.normal(size=(modes // 2, samples))
    motion = rng.normal(size=(modes // 2, samples))
    real = np.repeat(gain, 2, axis=0)
    imag = np.repeat(gain + 0.5, 2, axis=0)
    velocity = np.repeat(motion, 2, axis=0)
    velocity[1::2] *= -1.0
    accel = np.repeat(motion - 0.25, 2, axis=0)
    accel[1::2] *= -1.0
    out = _run(torch, (real, imag, velocity, accel))
    _finish(out, np.zeros(samples))
    np.testing.assert_array_equal(readout.to_host(out), 0.0)


@contextmanager
def _forbid_transfer_or_global_sync(monkeypatch, torch, warp):
    def forbidden(*args, **kwargs):
        raise AssertionError("readout transferred or globally synchronized")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", forbidden)
        patch.setattr(torch.Tensor, "numpy", forbidden)
        patch.setattr(torch.cuda, "synchronize", forbidden)
        patch.setattr(warp, "synchronize", forbidden)
        patch.setattr(warp, "synchronize_stream", forbidden)
        patch.setattr(warp, "synchronize_device", forbidden)
        yield


def test_no_d2h_or_global_sync(cuda_runtime, monkeypatch):
    torch, warp = cuda_runtime
    values = _cuda(torch, _inputs())
    with _forbid_transfer_or_global_sync(monkeypatch, torch, warp):
        out = readout.fused_modal_readout(values[:2], *values[2:])
    _finish(out, _expected(_inputs()))


def test_pointer_shape_and_stream_contract(cuda_runtime, monkeypatch):
    torch, warp = cuda_runtime
    values = _cuda(torch, _inputs())
    pointers = [value.data_ptr() for value in values]
    stream = torch.cuda.current_stream()
    launches = []
    original = warp.launch

    def record(kernel, **kwargs):
        launches.append((kernel.key, kwargs["dim"]))
        return original(kernel, **kwargs)

    monkeypatch.setattr(warp, "launch", record)
    out = readout.fused_modal_readout(values[:2], *values[2:])
    assert [value.data_ptr() for value in values] == pointers
    assert out.data_ptr() not in pointers
    assert torch.cuda.current_stream() == stream
    assert launches == [("accumulate_mode_blocks", 3 * 11),
                        ("reduce_mode_blocks", 11)]
    _finish(out, _expected(_inputs()))


def test_repeated_calls_are_bitwise_deterministic(cuda_runtime):
    torch, _ = cuda_runtime
    values = _cuda(torch, _inputs())
    first = readout.fused_modal_readout(values[:2], *values[2:])
    second = readout.fused_modal_readout(values[:2], *values[2:])
    assert readout.to_host(first).tobytes() == (
        readout.to_host(second).tobytes())


def test_accepts_noncontiguous_and_rejects_wrong_dtype(cuda_runtime):
    torch, _ = cuda_runtime
    values = list(_cuda(torch, _inputs()))
    with pytest.raises(ValueError, match="FP64"):
        readout.fused_modal_readout((values[0].float(), values[1]),
                                    *values[2:])
    values = [value[:, ::2] for value in values]
    out = readout.fused_modal_readout(values[:2], *values[2:])
    expected = _expected(tuple(value[:, ::2].cpu().numpy()
                               for value in _cuda(torch, _inputs())))
    _finish(out, expected)


def test_rejects_shape_and_device_mismatches(cuda_runtime):
    torch, _ = cuda_runtime
    real, imag, velocity, accel = _cuda(torch, _inputs())
    with pytest.raises(ValueError, match="shapes must match"):
        readout.fused_modal_readout((real, imag[:-1]), velocity, accel)
    with pytest.raises(ValueError, match="mode counts"):
        readout.fused_modal_readout((real[:1], imag[:1]), velocity, accel)
    with pytest.raises(ValueError, match="time dimension"):
        readout.fused_modal_readout((real[:, :2], imag[:, :2]),
                                    velocity, accel)
    with pytest.raises(ValueError, match="must be positive"):
        readout.fused_modal_readout((real[:0], imag[:0]),
                                    velocity[:0], accel[:0])


def test_rejects_cpu_inputs(cuda_runtime):
    torch, _ = cuda_runtime
    values = _cuda(torch, _inputs())
    with pytest.raises(ValueError, match="CUDA tensor"):
        readout.fused_modal_readout((values[0].cpu(), values[1]),
                                    *values[2:])


def test_missing_cuda_runtime_has_clear_error(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(readout, "_RUNTIME", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        readout.fused_modal_readout(None, None, None)
