"""Batched FPS preserves indices and never silently changes backends."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.geometry import fps_batch
from sensetwin.sensors.geometry.geometry_3d import (
    farthest_point_sample,
)


def _cloud(seed: int, count: int = 640) -> np.ndarray:
    return np.random.default_rng(seed).normal(
        size=(count, 3),
    ).astype(np.float32)


def _fake_torch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    available: bool = True,
    probe_error: Exception | None = None,
) -> ModuleType:
    module = ModuleType("torch")
    module.float32 = "float32"
    module.bool = "bool"
    module.no_grad = nullcontext
    module.as_tensor = lambda *args, **kwargs: object()

    def probe() -> bool:
        if probe_error is not None:
            raise probe_error
        return available

    module.cuda = SimpleNamespace(is_available=probe)
    monkeypatch.setitem(sys.modules, "torch", module)
    return module


def _unexpected_reference(*args, **kwargs) -> None:
    raise AssertionError("CUDA path must not fall back to CPU")


def test_default_backend_hard_fails_without_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_torch(monkeypatch, available=False)
    monkeypatch.setattr(fps_batch, "_reference_sample", _unexpected_reference)

    with pytest.raises(RuntimeError, match="CUDA is unavailable") as caught:
        fps_batch.farthest_point_sample_batch((_cloud(1),), 128)

    assert "backend='reference'" in str(caught.value)


def test_default_backend_hard_fails_when_torch_import_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(fps_batch, "_reference_sample", _unexpected_reference)

    with pytest.raises(RuntimeError, match="torch import failed") as caught:
        fps_batch.farthest_point_sample_batch((_cloud(1),), 128)

    assert isinstance(caught.value.__cause__, ImportError)


def test_default_backend_hard_fails_when_cuda_probe_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = RuntimeError("driver probe failed")
    _fake_torch(monkeypatch, probe_error=error)

    with pytest.raises(RuntimeError, match="CUDA probe failed") as caught:
        fps_batch.farthest_point_sample_batch((_cloud(1),), 128)

    assert caught.value.__cause__ is error


@pytest.mark.parametrize(
    "message",
    ["CUDA out of memory", "kernel launch failed"],
    ids=["oom", "launch"],
)
def test_default_backend_hard_fails_on_gpu_errors(
    monkeypatch: pytest.MonkeyPatch,
    message: str,
) -> None:
    _fake_torch(monkeypatch)
    monkeypatch.setattr(fps_batch, "_reference_sample", _unexpected_reference)
    error = RuntimeError(message)

    def fail_launch(*args, **kwargs) -> None:
        raise error

    monkeypatch.setattr(fps_batch, "_batch_function", lambda: fail_launch)

    with pytest.raises(RuntimeError, match="GPU execution failed") as caught:
        fps_batch.farthest_point_sample_batch((_cloud(1),), 128)

    assert caught.value.__cause__ is error


def test_default_backend_hard_fails_on_script_compilation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _fake_torch(monkeypatch)
    error = RuntimeError("TorchScript compilation failed")

    def fail_script(function):
        raise error

    module.jit = SimpleNamespace(script=fail_script)
    monkeypatch.setattr(fps_batch, "_BATCH_FN", None)

    with pytest.raises(RuntimeError, match="GPU execution failed") as caught:
        fps_batch.farthest_point_sample_batch((_cloud(1),), 128)

    assert caught.value.__cause__ is error


def test_explicit_reference_never_imports_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    clouds = (_cloud(1), _cloud(2, 900))

    output = fps_batch.farthest_point_sample_batch(
        clouds,
        128,
        batch_limit=1,
        backend="reference",
    )

    expected = tuple(
        farthest_point_sample(cloud, 128)
        for cloud in clouds
    )
    assert all(
        np.array_equal(actual, wanted)
        for actual, wanted in zip(output, expected, strict=True)
    )


@pytest.mark.parametrize(
    "clouds",
    [
        (_cloud(11),),
        (_cloud(12), _cloud(13, 700)),
        (np.zeros((0, 3), dtype=np.float32),),
        (np.zeros((640, 3), dtype=np.float32),),
        (_cloud(14), np.zeros((700, 3), dtype=np.float32)),
        (
            np.repeat(
                np.array([[1, 0, 0]], dtype=np.float32),
                640,
                axis=0,
            ),
        ),
        (_cloud(35, 25001),),
    ],
    ids=["one", "many", "empty", "duplicates", "mixed", "tie", "prepool"],
)
def test_explicit_reference_preserves_reference_indices(
    clouds: tuple[np.ndarray, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    actual = fps_batch.farthest_point_sample_batch(
        clouds,
        128,
        seed=7,
        backend="reference",
    )
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    expected = tuple(
        farthest_point_sample(cloud, 128, seed=7)
        for cloud in clouds
    )

    assert all(
        np.array_equal(got, wanted)
        for got, wanted in zip(actual, expected, strict=True)
    )


def test_prepool_preserves_seed_choice_and_mapping() -> None:
    cloud = _cloud(21, 25001)
    expected = np.random.default_rng(7).choice(
        25001,
        size=24000,
        replace=False,
    )

    pooled, mapping = fps_batch._prepool(cloud, 128, seed=7)

    assert np.array_equal(mapping, expected)
    assert np.array_equal(pooled, cloud[expected])


def test_batch_rejects_invalid_sizes_and_backend() -> None:
    with pytest.raises(ValueError, match="positive"):
        fps_batch.farthest_point_sample_batch((), 0, backend="reference")
    with pytest.raises(ValueError, match="batch_limit"):
        fps_batch.farthest_point_sample_batch(
            (),
            1,
            batch_limit=0,
            backend="reference",
        )
    with pytest.raises(ValueError, match="backend"):
        fps_batch.farthest_point_sample_batch((), 1, backend="cpu")


@pytest.mark.parametrize(
    "size,count",
    [(500, 64), (640, 128), (9, 16), (16, 16), (0, 16)],
    ids=["small", "large", "padding", "equal", "empty"],
)
def test_default_cuda_samples_every_nonempty_cloud(
    size: int, count: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_torch(monkeypatch)
    monkeypatch.setattr(fps_batch, "_reference_sample", _unexpected_reference)
    monkeypatch.setattr(fps_batch, "_reference_full", _unexpected_reference)
    calls = []

    def fake_run(points, valid, requested):
        calls.append((points.copy(), valid.copy(), requested))
        return np.zeros((len(points), requested), dtype=np.int64)

    monkeypatch.setattr(fps_batch, "_run_batch", fake_run)
    output = fps_batch.farthest_point_sample_batch(
        (_cloud(8, size),), count, seed=7,
    )

    if size == 0:
        expected = np.zeros((0,), dtype=np.int64)
    elif size <= count:
        padding = np.random.default_rng(7).choice(
            size, size=count - size, replace=True,
        )
        expected = np.concatenate([np.arange(size), padding])
    else:
        expected = np.zeros((count,), dtype=np.int64)
    np.testing.assert_array_equal(output[0], expected)
    assert len(calls) == (size > 0)
    if calls:
        points, valid, requested = calls[0]
        assert points.shape == (1, size, 3)
        assert valid.all()
        assert requested == count


def test_batch_matches_reference_on_cuda() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("batched FPS GPU path requires CUDA")
    clouds = (
        _cloud(3), _cloud(4, 700), _cloud(5, 800),
        _cloud(6, 16), _cloud(7, 16),
        np.zeros((0, 3), dtype=np.float32),
        np.repeat(np.ones((1, 3), dtype=np.float32), 32, axis=0),
    )

    output = fps_batch.farthest_point_sample_batch(
        clouds,
        128,
        batch_limit=2,
        seed=7,
    )
    expected = fps_batch.farthest_point_sample_batch(
        clouds,
        128,
        batch_limit=2,
        backend="reference",
        seed=7,
    )

    assert all(
        np.array_equal(actual, wanted)
        for actual, wanted in zip(output, expected, strict=True)
    )
