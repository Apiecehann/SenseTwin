"""Small-data contracts for independent forced-ZOH CUDA channels."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    modal_forced_warp as forced,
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


def _reference(coefficients, forcing, initial_q, initial_v):
    """Independent scalar-Python state recurrence and acceleration."""
    velocity = np.zeros_like(forcing)
    accel = np.zeros_like(forcing)
    for mode, row in enumerate(coefficients):
        a00, a01, a10, a11, iq, iv, omega, gamma = row
        q, v = initial_q[mode], initial_v[mode]
        for sample, u in enumerate(forcing[mode]):
            q, v = a00 * q + a01 * v + iq * u, a10 * q + a11 * v + iv * u
            velocity[mode, sample] = v
            accel[mode, sample] = (u - 2.0 * gamma * v - omega**2 * q) / omega
    return velocity, accel


def _finish(out, expected):
    torch = pytest.importorskip("torch")
    assert isinstance(out, tuple) and len(out) == 2
    for actual, reference in zip(out, expected):
        assert isinstance(actual, torch.Tensor)
        assert actual.is_cuda and actual.dtype == torch.float64
        assert actual.shape == reference.shape
    actual = forced.to_host(out)
    for value, reference in zip(actual, expected):
        assert value.dtype == np.float64
        np.testing.assert_allclose(value, reference, rtol=2e-13, atol=2e-13)
    return actual


def _inputs(modes=7, samples=19):
    rng = np.random.default_rng(20261213)
    coefficients = np.empty((modes, 8), dtype=np.float64)
    coefficients[:, :4] = (0.92, 0.25, -0.3, 0.9)
    coefficients[:, 4:6] = rng.normal(scale=0.1, size=(modes, 2))
    coefficients[:, 6] = np.linspace(37.0, 311.0, modes)
    coefficients[:, 7] = np.linspace(0.5, 12.0, modes)
    values = (coefficients, rng.normal(size=(modes, samples)),
              rng.normal(size=modes), rng.normal(size=modes))
    return values


def _run(torch, values):
    return forced.forced_channels_device(*_cuda(torch, values))


def test_reference_parity_and_initial_conditions(cuda_runtime):
    torch, _ = cuda_runtime
    values = _inputs()
    out = _run(torch, values)
    _finish(out, _reference(*values))
    coefficients, forcing, q0, v0 = values
    q, v = q0.copy(), v0.copy()
    a00, a01, a10, a11, iq, iv, _, _ = coefficients[0]
    u = forcing[0, 0]
    expected_q = a00 * q[0] + a01 * v[0] + iq * u
    expected_v = a10 * q[0] + a11 * v[0] + iv * u
    expected = (expected_v,
                (u - 2 * coefficients[0, 7] * expected_v
                 - coefficients[0, 6]**2 * expected_q)
                / coefficients[0, 6])
    actual = forced.to_host(out)
    np.testing.assert_allclose(actual[0][0, 0], expected[0])
    np.testing.assert_allclose(actual[1][0, 0], expected[1])


def test_zero_forcing_with_zero_initial_state(cuda_runtime):
    torch, _ = cuda_runtime
    values = list(_inputs())
    values[1] = np.zeros_like(values[1])
    values[2] = np.zeros_like(values[2])
    values[3] = np.zeros_like(values[3])
    actual = _finish(_run(torch, values), _reference(*values))
    for channel in actual:
        np.testing.assert_array_equal(channel, 0.0)


def test_zero_forcing_decays_initial_state(cuda_runtime):
    torch, _ = cuda_runtime
    values = list(_inputs(modes=3, samples=129))
    values[1] = np.zeros_like(values[1])
    _finish(_run(torch, values), _reference(*values))


def _damping_coefficients(damping):
    omega = np.array([2.0, 7.0])
    gamma = damping * omega
    dt = 0.125
    rows = np.zeros((2, 8))
    rows[:, 6:8] = np.column_stack((omega, gamma))
    critical = damping == 1.0
    delta = np.sqrt(gamma**2 - omega**2) if not critical else np.zeros(2)
    plus = -gamma + delta
    minus = -gamma - delta
    exp_plus, exp_minus = np.exp(plus * dt), np.exp(minus * dt)
    mean = 0.5 * (exp_plus + exp_minus)
    difference = 0.5 * (exp_plus - exp_minus)
    b = dt * difference / delta if not critical else dt * exp_plus
    rows[:, 0] = mean + gamma * dt * difference
    rows[:, 1] = b
    rows[:, 2] = -omega**2 * b
    rows[:, 3] = mean - gamma * dt * difference
    a_minus_one = 0.5 * (np.expm1(plus * dt) + np.expm1(minus * dt))
    rows[:, 4] = -(a_minus_one + gamma * dt * b) / omega**2
    rows[:, 5] = b
    return rows


@pytest.mark.parametrize("damping", [1.0, 2.0])
def test_critical_and_overdamped_stable_coefficients(cuda_runtime, damping):
    torch, _ = cuda_runtime
    coefficients = _damping_coefficients(damping)
    values = (coefficients, np.array([[1.0, -0.5, 0.25],
                                      [-1.0, 0.75, 0.5]]),
              np.array([0.2, -0.4]), np.array([-0.3, 0.1]))
    _finish(_run(torch, values), _reference(*values))


def test_repeated_calls_are_bitwise_deterministic(cuda_runtime):
    torch, _ = cuda_runtime
    values = _inputs()
    first = forced.to_host(_run(torch, values))
    second = forced.to_host(_run(torch, values))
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
        patch.setattr(torch.cuda.Stream, "synchronize", forbidden)
        patch.setattr(warp, "synchronize", forbidden)
        patch.setattr(warp, "synchronize_stream", forbidden)
        patch.setattr(warp, "synchronize_device", forbidden)
        yield


def test_no_d2h_global_sync_and_current_stream(cuda_runtime, monkeypatch):
    torch, warp = cuda_runtime
    stream = torch.cuda.current_stream()
    launches = []
    original = warp.launch

    def record(kernel, **kwargs):
        launches.append((kernel.key, kwargs["dim"]))
        expected = warp.stream_from_torch(stream)
        assert warp.get_stream("cuda:0").cuda_stream == expected.cuda_stream
        return original(kernel, **kwargs)

    with _forbid_transfer_or_global_sync(monkeypatch, torch, warp):
        monkeypatch.setattr(warp, "launch", record)
        out = _run(torch, _inputs())
    assert launches == [("forced_channels", 7)]
    assert torch.cuda.current_stream() == stream
    _finish(out, _reference(*_inputs()))


def test_noncontiguous_inputs(cuda_runtime):
    torch, _ = cuda_runtime
    values = _cuda(torch, _inputs())
    out = forced.forced_channels_device(
        values[0].t().contiguous().t(), values[1].t().contiguous().t(),
        values[2], values[3])
    _finish(out, _reference(*_inputs()))


@pytest.mark.parametrize("index,message", [(0, "coefficients"),
                       (1, "forcing"), (2, "initial_q"),
                       (3, "initial_v")])
def test_rejects_cpu_inputs(cuda_runtime, index, message):
    torch, _ = cuda_runtime
    values = list(_cuda(torch, _inputs()))
    values[index] = values[index].cpu()
    with pytest.raises(ValueError, match=f"{message} must be a CUDA tensor"):
        forced.forced_channels_device(*values)


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_rejects_non_fp64_inputs(cuda_runtime, index):
    torch, _ = cuda_runtime
    values = list(_cuda(torch, _inputs()))
    values[index] = values[index].float()
    with pytest.raises(ValueError, match="FP64"):
        forced.forced_channels_device(*values)


@pytest.mark.parametrize("index,message", [
    (0, "coefficients must have shape"), (1, "forcing must have shape"),
    (2, "initial_q and initial_v"), (3, "initial_q and initial_v"),
])
def test_rejects_invalid_shapes(cuda_runtime, index, message):
    torch, _ = cuda_runtime
    values = list(_cuda(torch, _inputs()))
    if index == 0:
        values[index] = values[index][:, :7]
    elif index == 1:
        values[index] = values[index][0]
    else:
        values[index] = values[index][:-1]
    with pytest.raises(ValueError, match=message):
        forced.forced_channels_device(*values)


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_rejects_non_tensors(cuda_runtime, index):
    torch, _ = cuda_runtime
    values = list(_cuda(torch, _inputs()))
    values[index] = None
    with pytest.raises(ValueError, match="must be a tensor"):
        forced.forced_channels_device(*values)


def test_rejects_mismatched_or_empty_shapes(cuda_runtime):
    torch, _ = cuda_runtime
    coefficients, forcing, q, v = _cuda(torch, _inputs())
    with pytest.raises(ValueError, match="mode counts"):
        forced.forced_channels_device(coefficients, forcing[:2], q, v)
    with pytest.raises(ValueError, match="mode counts"):
        forced.forced_channels_device(coefficients, forcing[:, :0], q, v)


def test_missing_cuda_runtime_has_clear_error(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(forced, "_RUNTIME", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="require CUDA"):
        forced.forced_channels_device(None, None, None, None)
