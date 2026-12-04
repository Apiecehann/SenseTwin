"""SenseTwin's lifecycle adapter for IsaacLab's native OVRTX multi-view renderer.

IsaacLab 3.0.0 owns one product, pose binding, and output buffer per camera. Its
``OVRTXRenderer.render_batch`` submits all registered products in one native step.
This module keeps two properties SenseTwin needs around that contract:

* native context creation, stage load, first frame, and destruction are mutually
  exclusive across processes on the machine;
* a synchronous native step is bounded and reports a stall instead of waiting forever.

The historical class name is retained because the renderer config names it.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pxr.Usd  # noqa: F401  # must precede the RTX runtime's USD plugin paths

from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer

from sensetwin.sim.backends.ovrtx_step import _BoundedStep

__all__ = [
    "DeviceBusy",
    "MultiViewOVRTXRenderer",
    "device_guard",
    "install_ovrtx_backend",
]

DEVICE_LOCK = Path(tempfile.gettempdir()) / "osl-ovrtx-device.lock"
"""Machine-wide directory used to serialize RTX context transitions."""

GUARD_STALE_S = 180.0
"""Age after which an untouched lock is treated as abandoned [s]."""

GUARD_WAIT_S = 360.0
"""How long to wait for another process's lock before raising [s]."""


class DeviceBusy(RuntimeError):
    """Another process held the RTX transition lock beyond its expected window."""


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
        """Take the machine lock, waiting for a live peer or stealing a stale one."""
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
        """Release one hold and remove the lock after the final re-entrant hold."""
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
    _DEVICE.hold(wait_s)
    try:
        yield
    finally:
        _DEVICE.let_go()


def _guard_backend_close(backend: Any) -> None:
    """Wrap the native backend's idempotent ``close`` with the device guard."""
    if getattr(backend, "_sensetwin_close_guarded", False):
        return
    original_close = backend.close

    def guarded_close() -> None:
        with device_guard():
            original_close()

    backend.close = guarded_close
    backend._sensetwin_close_guarded = True


class MultiViewOVRTXRenderer(OVRTXRenderer):
    """IsaacLab's native multi-view renderer plus SenseTwin lifecycle protections."""

    def __init__(self, cfg: Any) -> None:
        """Store the config without touching the RTX device during inspection."""
        self.cfg = cfg
        self._context_ready = False
        self._held = False
        self._camera_names: dict[str, str] = {}

    def prepare_cameras(self, stage: Any, spec: Any) -> None:
        """Initialize the native context before applying this camera's own setup."""
        self._ensure_context()
        try:
            super().prepare_cameras(stage, spec)
        except BaseException:
            self._give_device()
            raise

    def prepare_stage(self, stage: Any, num_envs: int) -> None:
        """Initialize the native context before exporting the shared stage."""
        self._ensure_context()
        try:
            super().prepare_stage(stage, num_envs)
        except BaseException:
            self._give_device()
            raise

    def create_render_data(self, spec: Any) -> Any:
        """Create native per-camera data and retain its diagnostic camera name."""
        self._ensure_context()
        render_data = super().create_render_data(spec)
        source = (
            spec.camera_prim_paths[0]
            if spec.camera_prim_paths
            else "camera"
        )
        self._camera_names[render_data.render_product_path] = source
        return render_data

    def render_batch(self, render_data: Sequence[Any]) -> None:
        """Delegate one native batch submission and close creation's guard window."""
        if not render_data:
            return
        try:
            super().render_batch(render_data)
        finally:
            self._give_device()

    def render_products_batch(self, render_data: Sequence[Any]) -> set[str]:
        """Compatibility alias for the old internal batch method."""
        self.render_batch(render_data)
        return {data.render_product_path for data in render_data}

    def cleanup(self, render_data: Any | None) -> None:
        """Release native resources and the matching diagnostic mapping."""
        product = getattr(render_data, "render_product_path", None)
        try:
            super().cleanup(render_data)
        finally:
            if product is not None:
                self._camera_names.pop(product, None)

    def close(self) -> None:
        """Release all camera resources while holding the RTX transition lock."""
        if not self._context_ready:
            return
        self._take_device()
        try:
            super().close()
        finally:
            self._give_device()

    def _ensure_context(self) -> None:
        """Create the native backend once, under the RTX transition lock."""
        if self._context_ready:
            return
        self._take_device()
        try:
            OVRTXRenderer.__init__(self, self.cfg)
            self.backend.renderer = _BoundedStep(
                self.backend.renderer,
                self.cfg.log_file_path,
                self._camera_names,
            )
            _guard_backend_close(self.backend)
        except BaseException:
            self._give_device()
            raise
        self._context_ready = True

    def _take_device(self) -> None:
        """Take a re-entrant hold on the RTX transition lock."""
        if self._held:
            return
        _DEVICE.hold()
        self._held = True

    def _give_device(self) -> None:
        """Release this renderer's current transition hold, if it has one."""
        if not self._held:
            return
        self._held = False
        _DEVICE.let_go()


def install_ovrtx_backend(cfg: Any) -> Any:
    """Point an OVRTX renderer config at this lifecycle adapter."""
    cfg.class_type = MultiViewOVRTXRenderer
    return cfg
