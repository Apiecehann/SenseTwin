"""Serialized lazy Warp CUDA context initialization for worker threads."""
from __future__ import annotations

from threading import Lock

_CONTEXT_LOCK = Lock()


def ensure_warp_context(wp, index):
    """Finish context and stream initialization before scoped stream use."""
    device = wp.get_device(f"cuda:{index}")
    with _CONTEXT_LOCK:
        _ = device.context
    return device
