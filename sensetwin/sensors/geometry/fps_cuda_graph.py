"""Capture and replay the fixed-shape TorchScript FPS device loop."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Any, NamedTuple

from sensetwin.sensors.geometry.fps_batch import _batch_function


_MAX_ENTRIES = 8


class _GraphError(RuntimeError):
    """Contextual failure that already carries its original cause."""


class CacheInfo(NamedTuple):
    """CUDA Graph cache lookup counters and current entry count."""

    hits: int
    misses: int
    graphs: int


@dataclass(frozen=True)
class _GraphEntry:
    graph: object
    points: object
    valid: object
    output: object


class FpsCudaGraphCache:
    """Serialize access to static buffers and their cached CUDA Graphs."""

    def __init__(self) -> None:
        self._entries: OrderedDict[tuple, _GraphEntry] = OrderedDict()
        self._lock = Lock()
        self._hits = 0
        self._misses = 0

    def run(self, points: object, valid: object, count: int) -> object:
        """Patch inputs, replay the cached graph and clone its output."""
        try:
            _require_graph(torch_module(points), points)
            with self._lock:
                entry = self._lookup(points, valid, count)
                return _replay(entry, points, valid)
        except Exception as error:
            if isinstance(error, _GraphError):
                raise
            raise _GraphError(
                f"FPS CUDA graph: cache execution failed: {error}"
            ) from error

    def _lookup(self, points: object, valid: object, count: int) -> _GraphEntry:
        key = (_tensor_layout(points), _tensor_layout(valid), int(count))
        entry = self._entries.get(key)
        if entry is not None:
            self._hits += 1
            self._entries.move_to_end(key)
            return entry
        self._misses += 1
        entry = _capture(torch_module(points), points, valid, count)
        self._evict_oldest()
        self._entries[key] = entry
        return entry

    def _evict_oldest(self) -> None:
        if len(self._entries) < _MAX_ENTRIES:
            return
        _, entry = self._entries.popitem(last=False)
        del entry

    def clear(self) -> None:
        """Drop cached graphs and reset lookup counters."""
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0

    def cache_info(self) -> CacheInfo:
        """Return lookup counters without exposing mutable cache state."""
        with self._lock:
            return CacheInfo(
                self._hits, self._misses, len(self._entries),
            )


_CACHE = FpsCudaGraphCache()


def run_fps(points: object, valid: object, count: int) -> object:
    """Run the TorchScript FPS chain through the shared CUDA Graph cache."""
    torch = torch_module(points)
    _require_graph(torch, points)
    try:
        with torch.no_grad():
            function = _batch_function()
            return _CACHE.run(points, valid, count)
    except Exception as error:
        if isinstance(error, _GraphError):
            raise
        raise RuntimeError(
            f"FPS CUDA graph: TorchScript preparation failed: {error}"
        ) from error


def torch_module(points: object) -> Any:
    """Import torch without providing an eager or CPU fallback."""
    try:
        import torch

        return torch
    except Exception as error:
        raise _GraphError(
            f"FPS CUDA graph: torch import failed: {error}"
        ) from error


def _require_graph(torch: Any, points: object) -> None:
    if not getattr(points, "is_cuda", False):
        raise _GraphError("FPS CUDA graph: CUDA tensors are required")
    _require_cuda(torch)
    _require_graph_api(torch)


def _tensor_layout(tensor: object) -> tuple:
    return str(tensor.device), tuple(tensor.shape), tensor.dtype


def _require_cuda(torch: Any) -> None:
    try:
        available = bool(torch.cuda.is_available())
    except Exception as error:
        raise _GraphError(
            f"FPS CUDA graph: CUDA probe failed: {error}"
        ) from error
    if not available:
        raise _GraphError(
            "FPS CUDA graph: PyTorch CUDA Graph is unavailable"
        )


def _require_graph_api(torch: Any) -> None:
    graph_type = getattr(torch.cuda, "CUDAGraph", None)
    graph_context = getattr(torch.cuda, "graph", None)
    if not callable(graph_type) or not callable(graph_context):
        raise _GraphError(
            "FPS CUDA graph: PyTorch CUDA Graph is unavailable"
        )


def _capture(
    torch: Any, points: object, valid: object, count: int,
) -> _GraphEntry:
    try:
        with torch.no_grad(), torch.cuda.device(points.device):
            static_points = points.clone()
            static_valid = valid.clone()
            function = _batch_function()
            graph, output = _warmup_and_capture(
                torch, function, static_points, static_valid, count,
            )
            return _GraphEntry(graph, static_points, static_valid, output)
    except Exception as error:
        raise _GraphError(
            f"FPS CUDA graph: warm-up/capture failed: {error}"
        ) from error


def _warmup_and_capture(
    torch: Any, function: Any, points: object, valid: object, count: int,
) -> tuple[object, object]:
    stream = torch.cuda.Stream(device=points.device)
    current = torch.cuda.current_stream(points.device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(3):
            function(points, valid, count)
    current.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = function(points, valid, count)
    current.wait_stream(stream)
    return graph, captured


def _replay(entry: _GraphEntry, points: object, valid: object) -> object:
    try:
        entry.points.copy_(points)
        entry.valid.copy_(valid)
        entry.graph.replay()
        return entry.output.clone()
    except Exception as error:
        raise _GraphError(
            f"FPS CUDA graph: buffer copy/replay/output copy failed: {error}"
        ) from error
