"""Reuse, isolation, eviction and upload-byte contracts for batch caching."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_batch, radiation_batch_cache, radiation_budget,
    radiation_warp_batch,
)


@pytest.fixture
def cuda_runtime():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    warp = pytest.importorskip("warp")
    if warp.get_cuda_device_count() < 1:
        pytest.skip("Warp has no CUDA device")
    radiation_batch_cache.clear_cache()
    yield torch, warp
    radiation_batch_cache.clear_cache()


def _task(seed=1, nodes=65, samples=4):
    rng = np.random.default_rng(seed)
    receiver = np.array([0.4, 0.3, 0.5]) + np.column_stack((
        0.0001 * np.arange(samples), np.zeros(samples), np.zeros(samples)))
    return dict(
        frequencies=np.array([210.0, 470.0]),
        weights=rng.uniform(0.01, 0.2, nodes),
        modes=rng.normal(size=(2, nodes))
        + 1j * rng.normal(size=(2, nodes)),
        mode_kind="frequency", points=rng.normal(scale=0.03, size=(nodes, 3)),
        receiver_track=receiver,
        times=np.arange(samples) / 1000.0, sample_rate=1000.0)


def _reference(task):
    distance = np.linalg.norm(
        task["points"][:, None, :] - task["receiver_track"][None, :, :],
        axis=-1).T
    from sensetwin.sensors.audio.pbr_engine.physics.radiation_kernel import (
        ABSOLUTE_PHASE, propagation_kernel,
    )
    kernel = propagation_kernel(
        distance[None], task["frequencies"][:, None, None], ABSOLUTE_PHASE)
    weighted = kernel * task["weights"][None, None, :]
    return np.einsum("fn,ftn->ft", task["modes"], weighted)


def test_dynamic_payload_excludes_static_arrays_and_preserves_layout():
    task = _task()
    normalized = [radiation_batch._normalize(task)]
    layout = radiation_warp_batch._layout(normalized)
    full, metadata = radiation_warp_batch._pack(normalized, layout)
    dynamic, destinations = radiation_batch_cache.dynamic_payload(
        normalized, layout)
    assert metadata.dtype == np.int32
    restored = np.zeros_like(full)
    source = 0
    for target, count in destinations:
        restored[target:target + count] = dynamic[source:source + count]
        source += count
    assert source == len(dynamic)
    expected = full.copy()
    # Static points/frequencies/weights/modes and alignment holes stay zero.
    expected[:normalized[0].nodes * 3] = 0.0
    offsets = radiation_warp_batch._task_offsets(normalized[0], 0)
    expected[offsets[4]:offsets[-1]] = 0.0
    expected[offsets[-1]:offsets[-1] + 6] = 0.0
    np.testing.assert_array_equal(restored, expected)
    assert dynamic.nbytes < full.nbytes


def test_key_changes_with_content_and_layout_not_dynamic_poses():
    first, second = _task(), _task()
    normalized = [radiation_batch._normalize(first)]
    layout = radiation_warp_batch._layout(normalized)
    key = radiation_batch_cache.window_key(normalized, layout, 0)
    first["receiver_track"] += 0.1
    first["times"] += 0.01
    moved = [radiation_batch._normalize(first)]
    assert radiation_batch_cache.window_key(moved, layout, 0) == key
    first["weights"] = first["weights"].copy()
    first["weights"][0] += 0.25
    changed = [radiation_batch._normalize(first)]
    assert radiation_batch_cache.window_key(changed, layout, 0) != key
    second["frequencies"] = np.array([211.0, 470.0])
    assert radiation_batch_cache.window_key(
        [radiation_batch._normalize(second)], layout, 0) != key


def test_cache_hit_uploads_only_dynamic_values_and_is_bitwise_deterministic(
        cuda_runtime):
    task = _task()
    cold, cold_metrics = radiation_batch.execute_window(
        [task], backend="warp", return_metrics=True)
    warm, warm_metrics = radiation_batch.execute_window(
        [task], backend="warp", return_metrics=True)
    assert cold_metrics["cache_misses"] == 1
    assert warm_metrics["cache_hits"] == 1
    assert warm_metrics["h2d_count"] == cold_metrics["h2d_count"] == 2
    assert warm_metrics["h2d_bytes"] < cold_metrics["h2d_bytes"]
    assert warm_metrics["h2d_bytes"] == (
        warm_metrics["host_bytes"])
    np.testing.assert_array_equal(cold[0], warm[0])
    np.testing.assert_allclose(warm[0], _reference(task),
                               rtol=3e-13, atol=3e-14)
    task["receiver_track"] += 0.02
    moved, moved_metrics = radiation_batch.execute_window(
        [task], backend="warp", return_metrics=True)
    assert moved_metrics["cache_hits"] == 1
    assert moved_metrics["h2d_bytes"] == warm_metrics["h2d_bytes"]
    np.testing.assert_allclose(moved[0], _reference(task),
                               rtol=3e-13, atol=3e-14)
    assert not np.array_equal(moved[0], warm[0])


def test_host_mutation_isolated_and_new_content_misses(cuda_runtime):
    task = _task()
    cold = radiation_batch.execute_window([task], backend="warp")[0]
    task["points"][0, 0] += 0.01
    changed, metrics = radiation_batch.execute_window(
        [task], backend="warp", return_metrics=True)
    assert metrics["cache_misses"] == 1
    np.testing.assert_allclose(changed[0], _reference(task),
                               rtol=3e-13, atol=3e-14)
    assert not np.array_equal(cold, changed[0])
    task["modes"] = task["modes"].copy()
    task["modes"][0, 0] += 1.0
    _, metrics = radiation_batch.execute_window(
        [task], backend="warp", return_metrics=True)
    assert metrics["cache_misses"] == 1


def test_warm_hit_without_dynamic_fields_clones_without_payload_upload(
        cuda_runtime, monkeypatch):
    torch, _warp = cuda_runtime
    task = _task()
    cold, cold_metrics = radiation_batch.execute_window(
        [task], backend="warp", return_metrics=True)
    normalized = [radiation_batch._normalize(task)]
    layout = radiation_warp_batch._layout(normalized)
    key = radiation_batch_cache.window_key(
        normalized, layout, torch.cuda.current_device())
    retained = radiation_batch_cache._CACHE.get(key)
    snapshot = retained.clone()
    original_from_numpy = torch.from_numpy

    def from_numpy(values):
        assert values is not None
        return original_from_numpy(values)

    monkeypatch.setattr(radiation_warp_batch, "dynamic_payload",
                        lambda *_args: (None, []))
    monkeypatch.setattr(torch, "from_numpy", from_numpy)
    warm, warm_metrics = radiation_batch.execute_window(
        [task], backend="warp", return_metrics=True)
    assert cold_metrics["cache_misses"] == 1
    assert warm_metrics["cache_hits"] == 1
    assert warm_metrics["cache_misses"] == 0
    assert warm_metrics["h2d_count"] == 1
    assert warm_metrics["h2d_bytes"] == warm_metrics["host_bytes"]
    assert warm_metrics["h2d_bytes"] < cold_metrics["h2d_bytes"]
    np.testing.assert_array_equal(cold[0], warm[0])
    np.testing.assert_array_equal(retained.cpu().numpy(),
                                  snapshot.cpu().numpy())


def test_mixed_window_reuse_preserves_direct_static_and_moving_values(
        cuda_runtime):
    from test_radiation_batch import _direct, _moving, _reference

    tasks = [_direct(67, 5, 1), _task(2), _moving(66, 4, 3)]
    expected = [_reference(task) for task in tasks]
    cold, cold_metrics = radiation_batch.execute_window(
        tasks, backend="warp", return_metrics=True)
    warm, warm_metrics = radiation_batch.execute_window(
        tasks, backend="warp", return_metrics=True)
    assert cold_metrics["cache_misses"] == 1
    assert warm_metrics["cache_hits"] == 1
    assert warm_metrics["h2d_bytes"] < cold_metrics["h2d_bytes"]
    for first, second, reference in zip(cold, warm, expected):
        np.testing.assert_array_equal(first, second)
        np.testing.assert_allclose(second, reference,
                                   rtol=3e-13, atol=3e-14)


def test_direct_distances_do_not_alias_later_geometry_output(cuda_runtime):
    from test_radiation_batch import _direct, _moving, _static

    tasks = [_moving(38, 6, 80), _direct(55, 2, 81),
             _static(72, 21, 82)]
    expected = radiation_batch.execute_window(tasks, backend="numpy")
    cold, cold_metrics = radiation_batch.execute_window(
        tasks, backend="warp", return_metrics=True)
    warm, warm_metrics = radiation_batch.execute_window(
        tasks, backend="warp", return_metrics=True)
    assert cold_metrics["cache_misses"] == 1
    assert warm_metrics["cache_hits"] == 1
    for first, second, reference in zip(cold, warm, expected):
        np.testing.assert_array_equal(first, second)
        np.testing.assert_allclose(second, reference,
                                   rtol=3e-13, atol=3e-14)


def test_parallel_cache_hits_keep_dynamic_payloads_isolated(
        cuda_runtime, monkeypatch):
    torch, warp = cuda_runtime
    device = f"cuda:{torch.cuda.current_device()}"
    previous = warp.get_stream(device)
    launch = warp.launch

    def check_stream(kernel, **kwargs):
        assert warp.get_stream(device) is previous
        caller = torch.cuda.current_stream()
        assert kwargs["stream"].cuda_stream == caller.cuda_stream
        return launch(kernel, **kwargs)

    first, second = _task(1), _task(1)
    second["receiver_track"] += 0.05
    radiation_batch.execute_window([first], backend="warp")
    normalized = [radiation_batch._normalize(first)]
    layout = radiation_warp_batch._layout(normalized)
    key = radiation_batch_cache.window_key(
        normalized, layout, torch.cuda.current_device())
    retained = radiation_batch_cache._CACHE.get(key)
    snapshot = retained.clone()
    barrier = Barrier(2)
    original_launch = radiation_warp_batch._launch

    def synchronized_launch(*args, **kwargs):
        barrier.wait(timeout=10)
        return original_launch(*args, **kwargs)

    def render(task):
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            return radiation_batch.execute_window([task], backend="warp")

    monkeypatch.setattr(radiation_warp_batch, "_launch", synchronized_launch)
    monkeypatch.setattr(warp, "launch", check_stream)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(render, task) for task in (first, second)]
        actual = [future.result(timeout=30) for future in futures]
    assert warp.get_stream(device) is previous
    np.testing.assert_array_equal(retained.cpu().numpy(),
                                  snapshot.cpu().numpy())
    for task, values in zip((first, second), actual):
        np.testing.assert_allclose(values[0], _reference(task),
                                   rtol=3e-13, atol=3e-14)


def test_lru_entry_eviction_is_deterministic(cuda_runtime, monkeypatch):
    monkeypatch.setattr(radiation_batch_cache, "_MAX_ENTRIES", 1)
    first, second = _task(1), _task(2)
    _, metrics = radiation_batch.execute_window(
        [first], backend="warp", return_metrics=True)
    assert metrics["cache_entries"] == 1
    _, metrics = radiation_batch.execute_window(
        [second], backend="warp", return_metrics=True)
    assert metrics["cache_evictions"] == 1
    _, metrics = radiation_batch.execute_window(
        [first], backend="warp", return_metrics=True)
    assert metrics["cache_misses"] == 1
    assert metrics["cache_evictions"] == 2


def test_cache_retention_respects_existing_device_budget(cuda_runtime,
                                                        monkeypatch):
    monkeypatch.setattr(radiation_budget, "_DEVICE_BYTES", 200_000)
    for seed in range(20):
        task = _task(seed, nodes=128, samples=16)
        _, metrics = radiation_batch.execute_window(
            [task], backend="warp", return_metrics=True)
        assert metrics["cache_bytes"] <= 100_000
        assert metrics["cache_entries"] <= radiation_batch_cache._MAX_ENTRIES
        assert (metrics["cache_bytes"] + metrics["device_bytes"]
                <= radiation_budget._DEVICE_BYTES)
    assert metrics["cache_evictions"] > 0


def test_cache_reserve_hard_fails_above_device_budget(monkeypatch):
    monkeypatch.setattr(radiation_budget, "_DEVICE_BYTES", 10)
    with pytest.raises(RuntimeError, match="device batch budget exceeded"):
        radiation_batch_cache._CACHE.reserve(11)
