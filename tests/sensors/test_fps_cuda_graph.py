"""CUDA Graph FPS ownership, cache keys, equivalence and hard failures."""

from __future__ import annotations

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import sleep
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.geometry import fps_cuda_graph as graphs
from sensetwin.sensors.geometry import pointcloud_pipeline_cuda as pipeline
from sensetwin.sensors.geometry.fps_batch import farthest_point_sample_batch


@pytest.fixture
def cuda() -> object:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("FPS CUDA Graph tests require CUDA")
    graphs._CACHE.clear()
    yield torch
    graphs._CACHE.clear()


def _inputs(count: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(
        size=(count, 3),
    ).astype(np.float32)


def _devices(arrays: tuple[np.ndarray, ...], cuda: object) -> tuple:
    return tuple(
        pipeline.DeviceCloud(
            cuda.as_tensor(xyz, device="cuda"),
            cuda.zeros((len(xyz), 3), dtype=cuda.uint8, device="cuda"),
            cuda.zeros(len(xyz), dtype=cuda.uint8, device="cuda"),
            ("scene",),
        )
        for xyz in arrays
    )


def test_replay_returns_independent_output_and_matches_eager(cuda) -> None:
    points = cuda.as_tensor(_inputs(24, 1), device="cuda")[None]
    valid = cuda.ones((1, 24), dtype=cuda.bool, device="cuda")
    first = graphs.run_fps(points, valid, 8)
    changed = cuda.as_tensor(_inputs(24, 2), device="cuda")[None]
    second = graphs.run_fps(changed, valid, 8)
    expected = graphs._batch_function()(points, valid, 8)
    changed_expected = graphs._batch_function()(changed, valid, 8)

    assert first.data_ptr() != second.data_ptr()
    cuda.testing.assert_close(first.cpu(), expected.cpu(), rtol=0, atol=0)
    cuda.testing.assert_close(
        second.cpu(), changed_expected.cpu(), rtol=0, atol=0,
    )
    assert graphs._CACHE.cache_info() == (1, 1, 1)


def test_cache_separates_shapes_counts_and_dtypes(cuda) -> None:
    for batch, size, count, dtype in (
        (1, 20, 4, cuda.float32),
        (2, 24, 4, cuda.float32),
        (2, 24, 5, cuda.float32),
        (2, 24, 4, cuda.float64),
    ):
        points = cuda.randn(
            (batch, size, 3), dtype=dtype, device="cuda",
        )
        valid = cuda.ones(
            (batch, size), dtype=cuda.bool, device="cuda",
        )
        graphs.run_fps(points, valid, count)
    assert graphs._CACHE.cache_info() == (0, 4, 4)

    graphs.run_fps(points.float(), valid, 4)
    assert graphs._CACHE.cache_info() == (1, 4, 4)


def test_cache_isolates_valid_layout_before_normal_batch(cuda) -> None:
    single_points = cuda.randn((1, 24, 3), device="cuda")
    single_valid = cuda.ones((1, 24), dtype=cuda.bool, device="cuda")
    batch_points = cuda.randn((2, 24, 3), device="cuda")
    batch_valid = cuda.ones((2, 24), dtype=cuda.bool, device="cuda")
    function = graphs._batch_function()

    graphs.run_fps(single_points, single_valid, 4)
    for _ in range(3):
        actual = graphs.run_fps(batch_points, batch_valid, 4)
        expected = function(batch_points, batch_valid, 4)
        cuda.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert graphs._CACHE.cache_info() == (2, 2, 2)


def test_cache_key_separates_valid_dtype_and_device(monkeypatch) -> None:
    cache = graphs.FpsCudaGraphCache()
    points = SimpleNamespace(device="cuda:0", shape=(1, 16, 3), dtype="f32")
    valid = SimpleNamespace(device="cuda:0", shape=(1, 16), dtype="bool")
    monkeypatch.setattr(graphs, "_capture", lambda *args: object())

    cache._lookup(points, valid, 4)
    cache._lookup(points, SimpleNamespace(
        device="cuda:0", shape=(1, 16), dtype="uint8",
    ), 4)
    cache._lookup(points, SimpleNamespace(
        device="cuda:1", shape=(1, 16), dtype="bool",
    ), 4)

    assert cache.cache_info() == (0, 3, 3)


def test_lru_evicts_oldest_and_recaptures_correct_output(cuda) -> None:
    function = graphs._batch_function()
    for size in range(16, 16 + graphs._MAX_ENTRIES + 1):
        points = cuda.randn((1, size, 3), device="cuda")
        valid = cuda.ones((1, size), dtype=cuda.bool, device="cuda")
        actual = graphs.run_fps(points, valid, 4)
        cuda.testing.assert_close(
            actual, function(points, valid, 4), rtol=0, atol=0,
        )
    assert graphs._CACHE.cache_info() == (0, 9, graphs._MAX_ENTRIES)

    points = cuda.randn((1, 16, 3), device="cuda")
    valid = cuda.ones((1, 16), dtype=cuda.bool, device="cuda")
    actual = graphs.run_fps(points, valid, 4)
    cuda.testing.assert_close(
        actual, function(points, valid, 4), rtol=0, atol=0,
    )
    assert graphs._CACHE.cache_info() == (0, 10, graphs._MAX_ENTRIES)


def test_eviction_and_clear_release_owned_buffers(monkeypatch) -> None:
    cache = graphs.FpsCudaGraphCache()
    references = []
    def capture(*args):
        resource = type("Resource", (), {})
        parts = tuple(resource() for _ in range(4))
        references.extend(weakref.ref(part) for part in parts)
        return graphs._GraphEntry(*parts)

    monkeypatch.setattr(graphs, "_capture", capture)
    points = SimpleNamespace(device="cuda", shape=(1, 16, 3), dtype="f32")
    valid = SimpleNamespace(device="cuda", shape=(1, 16), dtype="bool")
    for count in range(graphs._MAX_ENTRIES + 1):
        cache._lookup(points, valid, count)
    cache._lookup(points, valid, 1)
    gc.collect()

    assert all(reference() is None for reference in references[:4])
    assert cache.cache_info() == (1, 9, graphs._MAX_ENTRIES)
    cache.clear()
    gc.collect()
    assert all(reference() is None for reference in references)
    assert cache.cache_info() == (0, 0, 0)


def test_cache_serializes_lookups_across_threads(monkeypatch) -> None:
    cache = graphs.FpsCudaGraphCache()
    active = 0
    guard = Lock()

    def capture(*args):
        nonlocal active
        with guard:
            active += 1
            assert active == 1
        sleep(0.001)
        with guard:
            active -= 1
        return object()

    points = SimpleNamespace(device="cuda", shape=(1, 16, 3), dtype="f32")
    valid = SimpleNamespace(device="cuda", shape=(1, 16), dtype="bool")
    monkeypatch.setattr(graphs, "_require_graph", lambda *args: None)
    monkeypatch.setattr(graphs, "torch_module", lambda *args: object())
    monkeypatch.setattr(graphs, "_capture", capture)
    monkeypatch.setattr(graphs, "_replay", lambda *args: object())
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(
            lambda _: cache.run(points, valid, 4), range(32),
        ))

    assert cache.cache_info() == (31, 1, 1)


def test_device_path_preserves_mixed_reference_indices(cuda) -> None:
    arrays = (
        np.zeros((0, 3), dtype=np.float32),
        _inputs(5, 3),
        np.repeat(np.zeros((1, 3), np.float32), 32, axis=0),
        _inputs(40, 4),
        _inputs(40, 5),
    )
    devices = _devices(arrays, cuda)

    actual = pipeline.sample_device_clouds(
        devices, 8, seed=7, use_fps=True,
    )
    expected = farthest_point_sample_batch(
        arrays, 8, seed=7, backend="reference",
    )

    for cloud, indices, xyz in zip(
        actual, expected, arrays, strict=True,
    ):
        np.testing.assert_array_equal(cloud.xyz.cpu().numpy(), xyz[indices])


def test_graph_unavailable_hard_fails(cuda, monkeypatch) -> None:
    points = cuda.zeros((1, 16, 3), device="cuda")
    valid = cuda.ones((1, 16), dtype=cuda.bool, device="cuda")
    monkeypatch.setattr(cuda.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA Graph is unavailable"):
        graphs.run_fps(points, valid, 4)

    assert graphs._CACHE.cache_info() == (0, 0, 0)


def test_script_compilation_failure_is_chained(cuda, monkeypatch) -> None:
    points = cuda.zeros((1, 16, 3), device="cuda")
    valid = cuda.ones((1, 16), dtype=cuda.bool, device="cuda")
    error = RuntimeError("script compilation failed")

    def fail_compile():
        raise error

    monkeypatch.setattr(graphs, "_batch_function", fail_compile)
    with pytest.raises(RuntimeError, match="TorchScript preparation") as caught:
        graphs.run_fps(points, valid, 4)
    assert caught.value.__cause__ is error


def test_capture_failure_is_chained(cuda, monkeypatch) -> None:
    points = cuda.zeros((1, 16, 3), device="cuda")
    valid = cuda.ones((1, 16), dtype=cuda.bool, device="cuda")
    error = RuntimeError("capture failed")

    def fail_capture(*args, **kwargs):
        raise error

    monkeypatch.setattr(graphs, "_warmup_and_capture", fail_capture)
    with pytest.raises(RuntimeError, match="warm-up/capture failed") as caught:
        graphs.run_fps(points, valid, 4)
    assert caught.value.__cause__ is error


def test_cache_lookup_failure_is_chained(cuda, monkeypatch) -> None:
    points = cuda.zeros((1, 16, 3), device="cuda")
    valid = cuda.ones((1, 16), dtype=cuda.bool, device="cuda")
    error = RuntimeError("cache lookup failed")

    def fail_lookup(*args, **kwargs):
        raise error

    monkeypatch.setattr(graphs._CACHE, "_lookup", fail_lookup)
    with pytest.raises(RuntimeError, match="cache execution failed") as caught:
        graphs._CACHE.run(points, valid, 4)
    assert caught.value.__cause__ is error


@pytest.mark.parametrize("failure", ["copy", "replay", "clone"])
def test_replay_failures_are_chained_without_fallback(failure: str) -> None:
    error = RuntimeError(f"{failure} failed")

    def fail(*args, **kwargs):
        raise error

    def operation(name: str):
        return fail if name == failure else lambda *args: None

    points = SimpleNamespace(copy_=operation("copy"))
    valid = SimpleNamespace(copy_=lambda x: None)
    output = SimpleNamespace(clone=operation("clone"))
    graph = SimpleNamespace(
        replay=operation("replay"),
    )
    entry = graphs._GraphEntry(graph, points, valid, output)

    with pytest.raises(RuntimeError, match="buffer copy/replay") as caught:
        graphs._replay(entry, object(), object())
    assert caught.value.__cause__ is error


def test_cpu_tensor_hard_fails_before_script_compile(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    points = torch.zeros((1, 16, 3))
    valid = torch.ones((1, 16), dtype=torch.bool)
    monkeypatch.setattr(
        graphs, "_batch_function",
        lambda: pytest.fail("CPU path must not execute FPS"),
    )
    with pytest.raises(RuntimeError, match="CUDA tensors are required"):
        graphs.run_fps(points, valid, 4)
