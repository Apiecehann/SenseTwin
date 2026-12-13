"""Internal byte budgets for explicit CUDA radiation workloads."""
from __future__ import annotations

from dataclasses import dataclass

_DEVICE_BYTES = 8 * 1024**3
_HOST_GEOMETRY_BYTES = 512 * 1024**2
_MAX_BATCH_BYTES = 8 * 1024**3


@dataclass(frozen=True)
class Budget:
    """Estimated live allocation for one operation, in bytes."""

    host: int = 0
    device: int = 0

    def checked(self):
        """Reject work before an allocation or CPU fallback exceeds budget."""
        if self.host > _HOST_GEOMETRY_BYTES:
            raise RuntimeError(
                f"host geometry budget exceeded: {self.host} bytes")
        if self.device > _DEVICE_BYTES:
            raise RuntimeError(
                f"device geometry budget exceeded: {self.device} bytes")
        return self


def require_batch(estimates):
    """Bound the sum of independent asynchronous operation allocations."""
    total = sum(estimate.device for estimate in estimates)
    if total > _MAX_BATCH_BYTES:
        raise RuntimeError(f"device batch budget exceeded: {total} bytes")
    return total


def fp64_bytes(*shapes):
    """Return the FP64 byte count for one or more dense shapes."""
    total = 0
    for shape in shapes:
        count = 1
        for extent in shape:
            count *= int(extent)
        total += count
    return total * 8
