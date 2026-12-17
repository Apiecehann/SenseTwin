"""CUDA parity and fallback contracts for Warp radiation contraction."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, PI
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_batch, radiation_diagonal, radiation_track, radiation_warp,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    SurfaceAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_track import (
    project_aperture_track,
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


def _shape(full, frequency_count, sample_count, rows):
    if full:
        return frequency_count, sample_count, rows
    return frequency_count, sample_count


def _inputs(full, complex_modes=False):
    rng = np.random.default_rng(12013)
    distances = rng.uniform(0.4, 3.0, (5, 131))
    frequencies = np.array([180.0, 440.0, 920.0])
    weights = rng.uniform(0.01, 0.2, distances.shape[1])
    rows = 4 if full else len(frequencies)
    modes = rng.normal(size=(rows, distances.shape[1]))
    if complex_modes:
        modes = modes + 1j * rng.normal(size=modes.shape)
    shape = _shape(full, len(frequencies), len(distances), rows)
    initial = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return distances, frequencies, weights, modes, initial


def _run(inputs, backend):
    distances, frequencies, weights, modes, initial = inputs
    out = initial.copy()
    timings = {}
    options = {} if backend == "default" else {
        "min_elements": 0 if backend == "warp" else 10**30,
        "backend": "numpy" if backend == "numpy" else "auto"}
    radiation_warp.accumulate_nodes(
        distances, frequencies, weights, modes, out,
        timings=timings, **options)
    return out, timings


@pytest.mark.parametrize("complex_modes", [False, True])
def test_full_modes_match_cpu(cuda_runtime, complex_modes):
    inputs = _inputs(full=True, complex_modes=complex_modes)
    actual, timings = _run(inputs, "warp")
    expected, _ = _run(inputs, "numpy")
    assert timings["backend"] == "warp"
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)


@pytest.mark.parametrize("complex_modes", [False, True])
def test_effective_and_diagonal_modes_match_cpu(cuda_runtime, complex_modes):
    inputs = _inputs(full=False, complex_modes=complex_modes)
    actual, timings = _run(inputs, "warp")
    expected, _ = _run(inputs, "numpy")
    assert timings["backend"] == "warp"
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)


def test_absolute_phase_uses_distance_in_exponential(cuda_runtime):
    distances = np.array([[1.0], [2.0]])
    frequencies = np.array([200.0])
    out = np.zeros((1, 2, 1), dtype=complex)
    radiation_warp.accumulate_nodes(
        distances, frequencies, np.ones(1), np.ones((1, 1)), out,
        min_elements=0)
    wave = 2.0 * PI * frequencies / C_AIR
    expected = np.exp(-1j * wave[:, None] * distances.T) / distances.T
    np.testing.assert_allclose(out[:, :, 0], expected, rtol=2e-14,
                               atol=2e-15)


@pytest.mark.parametrize("distances,frequencies,modes,shape", [
    (np.empty((0, 3)), np.array([200.0]), np.ones((2, 3)), (1, 0, 2)),
    (np.empty((2, 0)), np.array([200.0]), np.ones((2, 0)), (1, 2, 2)),
    (np.ones((2, 3)), np.empty(0), np.ones((2, 3)), (0, 2, 2)),
])
def test_empty_inputs_stay_on_numpy(distances, frequencies, modes, shape):
    out = np.zeros(shape, dtype=complex)
    timings = {}
    radiation_warp.accumulate_nodes(
        distances, frequencies, np.ones(distances.shape[1]), modes, out,
        min_elements=0, timings=timings)
    assert timings["backend"] == "numpy"
    np.testing.assert_array_equal(out, 0.0)


def test_complex_coordinate_cancellation_is_coherent(cuda_runtime):
    rng = np.random.default_rng(47)
    modes = rng.normal(size=(1, 131)) + 1j * rng.normal(size=(1, 131))
    modes = np.concatenate((modes, -modes), axis=0)
    distances = rng.uniform(0.5, 2.0, (3, 131))
    weights = rng.uniform(0.01, 0.2, 131)
    out = np.zeros((1, 3, 2), dtype=complex)
    radiation_warp.accumulate_nodes(
        distances, np.array([470.0]), weights, modes, out, min_elements=0)
    np.testing.assert_array_equal(out[..., 0], -out[..., 1])
    np.testing.assert_array_equal(out.sum(axis=-1), 0.0)


def test_small_workload_falls_back_without_loading_runtime(monkeypatch):
    def forbidden():
        raise AssertionError("small workload loaded the GPU runtime")

    monkeypatch.setattr(radiation_warp, "_load_runtime", forbidden)
    inputs = _inputs(full=True)
    actual, timings = _run(inputs, "default")
    expected, _ = _run(inputs, "numpy")
    assert timings["backend"] == "numpy"
    np.testing.assert_array_equal(actual, expected)


def test_unavailable_runtime_does_not_accumulate_with_numpy(monkeypatch):
    monkeypatch.setattr(
        radiation_warp, "_load_runtime",
        lambda: (_ for _ in ()).throw(RuntimeError("CUDA unavailable")))
    monkeypatch.setattr(
        radiation_warp, "_numpy_accumulate",
        lambda *args: pytest.fail("CUDA failure used NumPy"))
    inputs = _inputs(full=False, complex_modes=True)
    with pytest.raises(RuntimeError, match="backend=warp device=cuda") as error:
        _run(inputs, "warp")
    assert "CUDA unavailable" in str(error.value)


def _aperture():
    points = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0],
                       [0.0, 0.08, 0.0], [0.04, 0.03, 0.01]])
    frequencies = np.array([210.0, 470.0, 830.0])
    return SurfaceAperture(
        points, np.array([0.1, 0.2, 0.3, 0.4]),
        [(float(hz), 0.03) for hz in frequencies],
        lambda index, values: np.cos((index + 1) * values[:, 0]))


def _fixed(receiver):
    return lambda times: np.broadcast_to(receiver, np.shape(times) + (3,))


def test_track_and_diagonal_dispatch_to_warp(cuda_runtime, monkeypatch):
    calls = []
    original = radiation_batch.execute_window

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(radiation_batch, "execute_window", counted)
    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 0)
    aperture = _aperture()
    frequencies = np.array([210.0, 470.0, 830.0])
    receiver = np.array([0.31, -0.17, 0.94])
    receivers = np.tile(receiver, (5, 1))
    full = project_aperture_track(
        aperture, frequencies, receivers, _fixed(receiver), 1000.0)
    diagonal = radiation_diagonal.project_aperture_diagonal_track(
        aperture, frequencies, receivers, _fixed(receiver), 1000.0)
    assert calls
    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 10**30)
    expected_full = radiation_track.project_aperture_track(
        aperture, frequencies, receivers, _fixed(receiver), 1000.0)
    expected_diagonal = radiation_diagonal.project_aperture_diagonal_track(
        aperture, frequencies, receivers, _fixed(receiver), 1000.0)
    np.testing.assert_allclose(full, expected_full, rtol=3e-13, atol=3e-14)
    np.testing.assert_allclose(diagonal, expected_diagonal,
                               rtol=3e-13, atol=3e-14)


def test_outer_batch_packs_private_partials_and_one_transfer(cuda_runtime,
                                                            monkeypatch):
    torch, warp = cuda_runtime
    inputs = [_inputs(full=True), _inputs(full=True)]
    expected = [values[4].copy() for values in inputs]
    for values, out in zip(inputs, expected):
        radiation_warp.accumulate_nodes(
            *values[:4], out, min_elements=10**30)
    outputs = [values[4].copy() for values in inputs]
    syncs, transfers, launches = [], [], []
    original_sync = warp.synchronize
    original_cpu = torch.Tensor.cpu
    original_launch = warp.launch
    original_stream_sync = torch.cuda.Stream.synchronize

    def synchronize(*args, **kwargs):
        syncs.append(1)
        return original_sync(*args, **kwargs)

    def transfer(*args, **kwargs):
        transfers.append(1)
        return original_cpu(*args, **kwargs)

    def launch(*args, **kwargs):
        launches.append(args[0].key)
        return original_launch(*args, **kwargs)

    def stream_sync(*args, **kwargs):
        syncs.append(1)
        return original_stream_sync(*args, **kwargs)

    monkeypatch.setattr(warp, "synchronize", synchronize)
    monkeypatch.setattr(torch.Tensor, "cpu", transfer)
    monkeypatch.setattr(warp, "launch", launch)
    monkeypatch.setattr(torch.cuda.Stream, "synchronize", stream_sync)
    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 0)
    with radiation_warp.node_batch():
        for values, out in zip(inputs, outputs):
            assert radiation_warp.dispatch_nodes(*values[:4], out)
    assert len(syncs) == 1
    assert len(transfers) == 1
    assert len(launches) == 2
    assert len({launches[0], launches[1]}) == 2
    for actual, reference in zip(outputs, expected):
        np.testing.assert_allclose(actual, reference, rtol=3e-13, atol=3e-14)
