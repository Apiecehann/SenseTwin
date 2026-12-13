"""Host and device timing for one simulation control loop."""
from __future__ import annotations

from collections import defaultdict, deque
import time
from typing import Any


class _CudaUnavailable:
    """A requested CUDA timeline that could not be created."""

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def mark(self, name: str) -> None:
        """Ignores an interval when CUDA timing is unavailable."""
        return None

    def summary(self) -> dict[str, Any]:
        """Returns why CUDA timing was unavailable."""
        return {"enabled": False, "reason": self.reason}


class _CudaTrace:
    """Bounded CUDA event ring drained into constant-cardinality totals."""

    def __init__(self, device: Any, max_segments: int = 4096) -> None:
        import torch

        if max_segments <= 0:
            raise ValueError("max_segments must be positive")
        if device is None or not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        self._torch = torch
        self._device = torch.device(device)
        self.max_segments = int(max_segments)
        self._start = torch.cuda.Event(enable_timing=True)
        self._segments: deque[tuple[str, Any, Any]] = deque(
            maxlen=self.max_segments
        )
        self._elapsed: defaultdict[str, float] = defaultdict(float)
        self.dropped_count = 0
        self._synchronizations = 0
        self._start.record()

    def mark(self, name: str) -> None:
        """Closes one interval and drains a full ring without losing time."""
        end = self._torch.cuda.Event(enable_timing=True)
        end.record()
        self._segments.append((name, self._start, end))
        self._start = end
        if len(self._segments) == self.max_segments:
            self._drain()

    def summary(self) -> dict[str, Any]:
        """Synchronizes once more and returns cumulative device seconds."""
        self._drain()
        return {
            "enabled": True,
            "device": str(self._device),
            "synchronization": "bounded ring drains plus final summary",
            "components_device_s": dict(self._elapsed),
            "dropped_count": self.dropped_count,
            "max_segments": self.max_segments,
            "retained_segments": len(self._segments),
            "synchronization_count": self._synchronizations,
        }

    def _drain(self) -> None:
        if not self._segments:
            return
        self._torch.cuda.synchronize(self._device)
        self._synchronizations += 1
        while self._segments:
            name, start, end = self._segments.popleft()
            self._elapsed[name] += start.elapsed_time(end) / 1000.0


def _cuda_trace(
    device: Any, max_segments: int
) -> _CudaTrace | _CudaUnavailable | None:
    if device is None:
        return None
    try:
        return _CudaTrace(device, max_segments)
    except Exception as exc:  # noqa: BLE001 - absence is a profile fact
        return _CudaUnavailable(f"{type(exc).__name__}: {exc}")


class LoopProfile:
    """Host wall-time intervals and optional per-stage CUDA event timing."""

    def __init__(
        self,
        control_dt: float,
        clock: Any = time.perf_counter,
        *,
        device: Any = None,
        max_segments: int = 4096,
    ) -> None:
        self.control_dt = float(control_dt)
        self.clock = clock
        self.started = clock()
        self.mark = self.started
        self.wall: defaultdict[str, float] = defaultdict(float)
        self.phases: defaultdict[str, int] = defaultdict(int)
        self.cuda = _cuda_trace(device, max_segments)

    def interval(self, name: str) -> None:
        """Closes a host and device interval."""
        now = self.clock()
        self.wall[name] += now - self.mark
        self.mark = now
        if self.cuda is not None:
            self.cuda.mark(name)

    def phase(self, name: str) -> None:
        """Counts one controller phase."""
        self.phases[str(name)] += 1

    def summary(self) -> dict[str, Any]:
        """Returns host timing plus optional synchronized CUDA timing."""
        result = {
            "clock": (
                "host monotonic; asynchronous CUDA work charged at "
                "synchronization"
            ),
            "wall_s": self.clock() - self.started,
            "components_wall_s": dict(self.wall),
            "control_dt_s": self.control_dt,
            "phases": {
                name: {
                    "steps": steps,
                    "simulation_s": steps * self.control_dt,
                }
                for name, steps in self.phases.items()
            },
        }
        if self.cuda is not None:
            result["cuda"] = self.cuda.summary()
        return result
