"""The machine-wide RTX transition window this tier serializes across processes.

Native context creation, stage load, the first frame and native destruction are
the transitions that corrupt the shared runtime when two processes run them at
once. This module owns the one directory lock that serializes those windows and
nothing else: the renderer adapter in
:mod:`sensetwin.sim.backends.ovrtx_renderer` takes and releases it around each
of them, and a scene rebuilt after a USD edit
(:mod:`sensetwin.sensors.vision.stage_reload`) is one more of them.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

__all__ = [
    "DEVICE_LOCK",
    "DeviceBusy",
    "GUARD_STALE_S",
    "GUARD_WAIT_S",
    "device_guard",
    "hold_device",
    "release_device",
]

DEVICE_LOCK = Path(tempfile.gettempdir()) / "osl-ovrtx-device.lock"
"""Machine-wide directory used to serialize RTX context transitions."""

GUARD_STALE_S = 180.0
"""Age after which an untouched lock is treated as abandoned [s]."""

GUARD_WAIT_S = 360.0
"""How long to wait for another process's lock before raising [s]."""


class DeviceBusy(RuntimeError):
    """Another process held the transition lock beyond its expected window."""


class _DeviceGuard:
    """A re-entrant process guard backed by one atomically created directory."""

    def __init__(self) -> None:
        self.held: int = 0
        self._path: Path | None = None

    def hold(
        self,
        wait_s: float = GUARD_WAIT_S,
        path: Path | None = None,
    ) -> None:
        """Take the lock, waiting for a live peer or stealing a stale one."""
        if self.held > 0:
            self.held += 1
            return
        lock = DEVICE_LOCK if path is None else path
        deadline = time.monotonic() + wait_s
        self._claim(lock, deadline)
        self.held = 1
        self._path = lock

    def _claim(self, lock: Path, deadline: float) -> None:
        """Claim a free lock or wait until this process can try again."""
        while True:
            try:
                lock.mkdir()
                return
            except FileExistsError:
                self._wait_for_peer(lock, deadline)

    def _wait_for_peer(self, lock: Path, deadline: float) -> None:
        """Clear an abandoned peer or wait briefly for a live one."""
        age = self._lock_age(lock)
        if age is None:
            return
        if age > GUARD_STALE_S:
            shutil.rmtree(lock, ignore_errors=True)
            return
        self._wait_or_raise(lock, age, deadline)

    def _lock_age(self, lock: Path) -> float | None:
        """Return the lock's silent age, or ``None`` if it just vanished."""
        try:
            return time.time() - lock.stat().st_mtime
        except FileNotFoundError:
            return None

    def _wait_or_raise(
        self,
        lock: Path,
        age: float,
        deadline: float,
    ) -> None:
        """Wait one poll interval unless the lock outlived its deadline."""
        if time.monotonic() >= deadline:
            raise DeviceBusy(
                f"{lock} has been held for {age:.0f} s without a touch, "
                "longer than any RTX transition this tier takes. "
                "The process holding it died inside the runtime; remove "
                "that directory to run on."
            )
        time.sleep(0.05)

    def let_go(self, path: Path | None = None) -> None:
        """Release one hold; remove the lock after the last re-entrant hold."""
        if self.held == 0:
            return
        self.held -= 1
        if self.held == 0:
            self._release_lock(path)

    def _release_lock(self, path: Path | None) -> None:
        """Remove the held lock and forget its path."""
        lock = self._path if path is None else path
        if lock is not None:
            shutil.rmtree(lock, ignore_errors=True)
        self._path = None


_DEVICE = _DeviceGuard()
"""The transition lock owned by this process."""


@contextmanager
def device_guard(wait_s: float = GUARD_WAIT_S) -> Iterator[None]:
    """Hold the machine-wide RTX transition window for the block."""
    hold_device(wait_s)
    try:
        yield
    finally:
        release_device()


def hold_device(wait_s: float = GUARD_WAIT_S) -> None:
    """Take the transition window for a caller that releases it later.

    A native transition whose end is a later call rather than the end of a block
    — a context creation that ends at the first frame, a scene rebuild that ends
    the same way — cannot use :func:`device_guard`, so it takes and gives the
    window through these two functions.
    """
    _DEVICE.hold(wait_s)


def release_device() -> None:
    """Release a window taken by :func:`hold_device` or by the guard."""
    _DEVICE.let_go()
