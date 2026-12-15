"""Serialize shared NativeBatch dispatch across channel workers."""
from __future__ import annotations

from contextlib import contextmanager
from contextlib import nullcontext


@contextmanager
def locked_batch(renderer):
    """Hold the renderer-owned reentrant native dispatch lock."""
    batch = getattr(renderer, "native_batch", None)
    lock = getattr(batch, "_lock", None)
    with lock if lock is not None else nullcontext():
        yield
