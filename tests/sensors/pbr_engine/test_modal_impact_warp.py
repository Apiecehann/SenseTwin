"""Small-data contracts for independent impact modal CUDA channels."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    modal_impact_warp as impact,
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


def _cuda(torch, values):
    return tuple(torch.as_tensor(value, dtype=torch.float64, device="cuda")
                 for value in values)


def _reference_mode(mode, drive, seating, sample_rate):
    hz, rt60, _, _ = mode
    omega = 2.0 * np.pi * hz
    gamma = np.log(1000.0) / rt60
    pole = np.exp(-gamma / sample_rate + 1j * omega / sample_rate)
    damping = gamma / omega
    velocity = np.zeros_like(drive)
    accel = np.zeros_like(drive)
    state = 0.0j
    for sample, value in enumerate(drive):
        state = pole * state * seating[sample] + value
        velocity[sample] = state.real - damping * state.imag
        accel[sample] = (-2.0 * damping * state.real
                         - (1.0 - damping ** 2) * state.imag)
    return velocity, accel


def _reference(modes, drive, seating, sample_rate):
    """Independent scalar-Python complex recurrence reference."""
    if seating is None:
        seating = np.ones(drive.shape[1])
    channels = [_reference_mode(mode, drive[index], seating, sample_rate)
                for index, mode in enumerate(modes)]
    return (np.stack([channel[0] for channel in channels]),
            np.stack([channel[1] for channel in channels]))


def _finish(out, expected):
    torch = pytest.importorskip("torch")
    assert isinstance(out, tuple) and len(out) == 2
    for actual, reference in zip(out, expected):
        assert isinstance(actual, torch.Tensor)
        assert actual.is_cuda and actual.dtype == torch.float64
        assert actual.shape == reference.shape
    actual = impact.to_host(out)
    for value, reference in zip(actual, expected):
        assert value.dtype == np.float64
        np.testing.assert_allclose(value, reference, rtol=5e-13, atol=5e-13)
    return actual


def _inputs(modes=7, samples=19):
    rng = np.random.default_rng(20261213)
    rows = np.empty((modes, 4), dtype=np.float64)
    rows[:, 0] = np.linspace(37.0, 311.0, modes)
    rows[:, 1] = np.linspace(0.09, 0.8, modes)
    rows[:, 2] = np.linspace(0.5, 3.0, modes)
    rows[:, 3] = np.linspace(-1.5, 2.0, modes)
    return rows, rng.normal(size=(modes, samples))


def _run(torch, values, seating=None, sample_rate=48000.0):
    modes, drive = _cuda(torch, values)
    if seating is not None:
        seating = _cuda(torch, (seating,))[0]
    return impact.impact_channels_device(modes, drive, seating, sample_rate)


@pytest.mark.parametrize("sample_rate", [8000.0, 48000.0, 96000.0])
def test_random_reference_parity(cuda_runtime, sample_rate):
    torch, _ = cuda_runtime
    modes, drive = _inputs()
    seating = np.linspace(0.2, 1.0, drive.shape[1])
    _finish(_run(torch, (modes, drive), seating, sample_rate),
            _reference(modes, drive, seating, sample_rate))


def test_seating_none_equals_all_ones(cuda_runtime):
    torch, _ = cuda_runtime
    values = _inputs()
    seating = np.ones(values[1].shape[1])
    implicit = impact.to_host(_run(torch, values))
    explicit = impact.to_host(_run(torch, values, seating))
    for left, right in zip(implicit, explicit):
        assert left.tobytes() == right.tobytes()


def test_decaying_seating_reference_parity(cuda_runtime):
    torch, _ = cuda_runtime
    modes, drive = _inputs(modes=3, samples=33)
    seating = 0.5 ** np.arange(drive.shape[1])
    _finish(_run(torch, (modes, drive), seating),
            _reference(modes, drive, seating, 48000.0))


def test_free_decay_closed_form(cuda_runtime):
    torch, _ = cuda_runtime
    modes, _ = _inputs(modes=2, samples=1)
    drive = np.zeros((2, 33))
    drive[:, 0] = (1.0, -0.25)
    sample_rate = 48000.0
    omega = 2.0 * np.pi * modes[:, 0]
    gamma = np.log(1000.0) / modes[:, 1]
    samples = np.arange(drive.shape[1])
    states = drive[:, :1] * np.exp(
        samples[None, :] * (-gamma[:, None] / sample_rate
                            + 1j * omega[:, None] / sample_rate))
    damping = gamma / omega
    velocity = states.real - damping[:, None] * states.imag
    accel = (-2.0 * damping[:, None] * states.real
             - (1.0 - damping[:, None] ** 2) * states.imag)
    _finish(_run(torch, (modes, drive)), (velocity, accel))


def test_zero_drive_is_zero(cuda_runtime):
    torch, _ = cuda_runtime
    modes, drive = _inputs()
    seating = np.linspace(0.1, 1.0, drive.shape[1])
    actual = _finish(_run(torch, (modes, np.zeros_like(drive)), seating),
                     _reference(modes, np.zeros_like(drive), seating, 48000.0))
    for channel in actual:
        np.testing.assert_array_equal(channel, 0.0)


def test_repeated_calls_are_bitwise_deterministic(cuda_runtime):
    torch, _ = cuda_runtime
    values = _inputs()
    seating = np.linspace(0.2, 1.0, values[1].shape[1])
    first = impact.to_host(_run(torch, values, seating))
    second = impact.to_host(_run(torch, values, seating))
    for left, right in zip(first, second):
        assert left.tobytes() == right.tobytes()


@contextmanager
def _forbid_transfer_or_global_sync(monkeypatch, torch, warp):
    def forbidden(*args, **kwargs):
        raise AssertionError("channels transferred or globally synchronized")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", forbidden)
        patch.setattr(torch.Tensor, "numpy", forbidden)
        patch.setattr(torch.cuda, "synchronize", forbidden)
        patch.setattr(warp, "synchronize", forbidden)
        patch.setattr(warp, "synchronize_stream", forbidden)
        patch.setattr(warp, "synchronize_device", forbidden)
        yield


def test_no_d2h_global_sync_and_current_stream(cuda_runtime, monkeypatch):
    torch, warp = cuda_runtime
    modes, drive = _cuda(torch, _inputs())
    seating = np.linspace(0.2, 1.0, drive.shape[1])
    seating = _cuda(torch, (seating,))[0]
    stream = torch.cuda.Stream(device=modes.device)
    launches = []
    original = warp.launch

    def record(kernel, **kwargs):
        launches.append((kernel.key, kwargs["dim"]))
        current = warp.get_stream(f"cuda:{modes.device.index}")
        expected = warp.stream_from_torch(stream)
        assert current.cuda_stream == expected.cuda_stream
        return original(kernel, **kwargs)

    caller = torch.cuda.current_stream(modes.device)
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        with _forbid_transfer_or_global_sync(monkeypatch, torch, warp):
            monkeypatch.setattr(warp, "launch", record)
            out = impact.impact_channels_device(modes, drive, seating,
                                                48000.0)
        assert torch.cuda.current_stream(modes.device) == stream
    caller.wait_stream(stream)
    assert launches == [("impact_channels", modes.shape[0])]
    _finish(out, _reference(*_inputs(), seating.cpu().numpy(), 48000.0))


def test_noncontiguous_inputs(cuda_runtime):
    torch, _ = cuda_runtime
    values = _inputs()
    modes, drive = _cuda(torch, values)
    seating = _cuda(torch, (np.linspace(0.2, 1.0, values[1].shape[1] * 2),))[0]
    seating = seating[::2]
    out = impact.impact_channels_device(
        modes.t().contiguous().t(), drive.t().contiguous().t(), seating,
        48000.0)
    _finish(out, _reference(*values, seating.cpu().numpy(), 48000.0))


@pytest.mark.parametrize("case", ["modes", "drive", "seating", "mismatch"])
def test_rejects_invalid_shapes(cuda_runtime, case):
    torch, _ = cuda_runtime
    values = _inputs()
    modes, drive = _cuda(torch, values)
    seating = _cuda(torch, (np.ones(values[1].shape[1]),))[0]
    cases = {"modes": (modes[:, :3], drive, seating),
             "drive": (modes, drive[0], seating),
             "seating": (modes, drive, seating[:, None]),
             "mismatch": (modes[:1], drive, seating)}
    selected = cases[case]
    with pytest.raises(ValueError, match="shape|mode counts"):
        impact.impact_channels_device(*selected, 48000.0)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_rejects_non_fp64_inputs(cuda_runtime, index):
    torch, _ = cuda_runtime
    modes, drive = _cuda(torch, _inputs())
    seating = _cuda(torch, (np.ones(19),))[0]
    values = [modes, drive, seating]
    values[index] = values[index].float()
    with pytest.raises(ValueError, match="FP64"):
        impact.impact_channels_device(*values, 48000.0)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_rejects_cpu_inputs(cuda_runtime, index):
    torch, _ = cuda_runtime
    modes, drive = _cuda(torch, _inputs())
    seating = _cuda(torch, (np.ones(19),))[0]
    values = [modes, drive, seating]
    values[index] = values[index].cpu()
    with pytest.raises(ValueError, match="CUDA tensor"):
        impact.impact_channels_device(*values, 48000.0)


@pytest.mark.parametrize("rate", [0.0, -1.0, np.nan, np.inf, "48000"])
def test_rejects_invalid_sample_rate(cuda_runtime, rate):
    torch, _ = cuda_runtime
    with pytest.raises(ValueError, match="sample_rate"):
        _run(torch, _inputs(), sample_rate=rate)


def test_missing_cuda_runtime_has_clear_error(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(impact, "_RUNTIME", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="require CUDA"):
        impact.impact_channels_device(None, None, None, 48000.0)
