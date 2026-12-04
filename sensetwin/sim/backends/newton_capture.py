"""The window a scene build's CUDA graph is captured in, opened the way Newton's own RTX path opens it.

``NewtonManager._capture_graph(capture_target)`` captures the physics graph with ``wp.ScopedCapture()``, whose defaults
are a
``cudaStreamCaptureModeThreadLocal`` capture on Warp's **device stream** -- a *blocking* stream, and therefore one CUDA
binds to the legacy stream for the life of the capture. Everything that lands in the window while it is open is then
judged against rules written for a stream nothing else may touch, and one call that breaks them invalidates the whole
capture: the failure surfaces at the *next* Warp launch as ``Warp CUDA error 901`` ("operation failed due to a previous
error during capture"), which is what a scene build after a long test history hits. The window is long -- it is where a
build's kernels are loaded -- so the exposure is real rather than theoretical.

Newton already knows the cure: its RTX path (``_capture_relaxed_graph``) captures on a **fresh non-blocking stream** in
**relaxed** mode, with the reason stated in that code -- "A blocking stream synchronises implicitly with legacy stream
0 ... Create a non-blocking stream: no implicit sync with legacy stream 0". That path is only taken when a USD-RT stage
is present, and on Windows it is not taken at all: it loads ``libcudart.so.12`` by name, which does not exist there, so
every capture on this platform uses the standard window.

So this module reopens the standard window with that same configuration, using the **driver API** (``nvcuda.dll`` /
``libcuda.so.1``, always present with the driver) rather than a runtime library by name. Nothing about the graph is
meant to change: the same ``simulate()`` runs, the same operations are recorded, and the graph replays on the stream it
is launched on. What changes is the stream the *recording* happens on and the mode it is recorded in, which is what
makes the window survive calls this one cannot refuse -- ``docs/01-dependencies`` §12 has the measured table.

One tier is left alone: the gel pad's coupled manager records differently enough in this window that its readings move
(measured: the pad's free-space reading fails its 0.1 mm bound at 0.2668 mm with this window and passes without it), so
``_KEEP_ITS_OWN_WINDOW`` hands that tier the manager's own capture call back. The mechanism is open, and §12 records it
as the limit rather than guessing.

Nothing here imports the stack: ``warp`` is reached on first call, and the manager class is patched where the seam hands
it out (:func:`patch_symbol`), never by importing it here. Making the manager the process's first ``isaaclab*`` import
changes what the rest of the stack binds, which is a measured physics difference rather than a style point -- the same
section records it.
"""

from __future__ import annotations

import contextlib
import ctypes
import sys
from typing import Any, Callable, Iterator

__all__ = ["apply", "open_scene_window", "patch", "patch_symbol"]

_CU_STREAM_NON_BLOCKING = 0x01
"""``CU_STREAM_NON_BLOCKING``: no implicit synchronization with the legacy stream."""

_APPLIED: tuple[str, ...] | None = None
"""What :func:`patch` put in place, or ``None`` before it has patched anything."""

_DRIVER: Any = None
"""The CUDA driver library, opened once."""

_WARP: Any = None
"""The ``warp`` module, imported on first call rather than at import time."""

_PLAIN_CAPTURE: Any = None
"""``wp.ScopedCapture`` as the stack provides it, so a nested capture is left to Warp's own class."""

_OPEN = False
"""Whether a window this module opened is active."""

_ORIGINAL: Any = None
"""The manager's own capture call as an unbound function, so a kept tier can have it back."""

_KEEP_ITS_OWN_WINDOW = (
    "isaaclab_contrib.custom_coupling.coupled_mjwarp_vbd_manager",
    "NewtonCoupledMJWarpVBDManager",
)
"""The tier whose readings move in this window, and which therefore keeps the manager's own (``docs/01-dependencies``
§12 states the measurement). Named as a module and a class so it is looked up, never imported."""


def _warp() -> Any:
    """Returns the ``warp`` module, importing it on first call."""
    global _WARP
    if _WARP is None:
        import warp  # noqa: PLC0415 - deliberately late: a funnel must not import the stack

        _WARP = warp
    return _WARP


def _driver() -> Any:
    """Returns the CUDA driver library, opened on first use."""
    global _DRIVER
    if _DRIVER is None:
        failure: Exception | None = None
        for name in ("nvcuda.dll", "libcuda.so.1", "libcuda.so"):
            try:
                _DRIVER = ctypes.CDLL(name)
                break
            except OSError as exc:  # pragma: no cover - platform dependent
                failure = exc
        if _DRIVER is None:
            raise RuntimeError(f"no CUDA driver library found: {failure}")
        _DRIVER.cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        _DRIVER.cuStreamCreate.restype = ctypes.c_int
        _DRIVER.cuStreamSynchronize.argtypes = [ctypes.c_void_p]
        _DRIVER.cuStreamSynchronize.restype = ctypes.c_int
        _DRIVER.cuStreamDestroy.argtypes = [ctypes.c_void_p]
        _DRIVER.cuStreamDestroy.restype = ctypes.c_int
    return _DRIVER


def _open_stream(device: Any) -> tuple[Any, int]:
    """Returns a fresh non-blocking stream on ``device`` and the raw handle that owns it."""
    handle = ctypes.c_void_p()
    with device.context_guard:
        code = _driver().cuStreamCreate(ctypes.byref(handle), ctypes.c_uint(_CU_STREAM_NON_BLOCKING))
    if code != 0 or not handle.value:
        raise RuntimeError(f"cuStreamCreate(CU_STREAM_NON_BLOCKING) failed with CUDA error {code}")
    return _warp().Stream(device, cuda_stream=handle.value, owner=False), handle.value


def _close_stream(device: Any, handle: int) -> None:
    """Waits for a stream this module created, then destroys it. The captured graph does not reference it."""
    with device.context_guard:
        _driver().cuStreamSynchronize(ctypes.c_void_p(handle))
        _driver().cuStreamDestroy(ctypes.c_void_p(handle))


def open_scene_window(simulate: Callable[[], None], device: Any = None) -> Any:
    """Captures ``simulate`` in the window this module installs, and returns its graph.

    Newton's own capture call goes through :class:`_RelaxedWindow` directly, because it decides whether to capture and
    what to record; this is the same window for a caller that has a body and wants the graph.

    Args:
        simulate: The body to record, called once with the capture open.
        device: The device to capture on; the current one when omitted.

    Returns:
        The captured graph, ready for ``wp.capture_launch``.
    """
    warp = _warp()
    with _relaxed_default():
        with warp.ScopedCapture(device=device) as capture:
            simulate()
    return capture.graph


class _RelaxedWindow:
    """Stands in for ``wp.ScopedCapture`` inside a scene build's capture call, with the window changed.

    Newton's own code decides *whether* to capture and what to record; this only decides the stream and the mode the
    recording happens in, and forwards every attribute -- ``graph`` above all -- to the real capture.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args
        self._kwargs = kwargs
        self._capture: Any = None
        self._stream: Any = None
        self._scope: Any = None
        self._handle = 0
        self._device: Any = None

    def __enter__(self) -> _RelaxedWindow:
        global _OPEN
        warp = _warp()
        if _OPEN or _PLAIN_CAPTURE is None:  # a nested capture is Warp's business, not this module's
            self._capture = _PLAIN_CAPTURE(*self._args, **self._kwargs)
            self._capture.__enter__()
            return self
        self._device = _capture_device(warp, self._kwargs)
        # Order the window with the eager work around it, both ways: everything issued before it has finished when the
        # recording starts, and anything the window executed eagerly has finished before its stream is destroyed. A
        # capture records rather than runs, but a call the driver tolerates in relaxed mode does run.
        warp.synchronize_device(self._device)
        self._stream, self._handle = _open_stream(self._device)
        _OPEN = True
        try:
            self._scope = warp.ScopedStream(self._stream, sync_enter=False)
            self._scope.__enter__()
            self._capture = _PLAIN_CAPTURE(
                stream=self._stream,
                capture_mode=warp.CaptureMode.RELAXED,
                force_module_load=False,
            )
            self._capture.__enter__()
        except BaseException:
            _OPEN = False
            _close_stream(self._device, self._handle)
            raise
        return self

    def __getattr__(self, name: str) -> Any:
        capture = self.__dict__.get("_capture")
        if capture is None:
            raise AttributeError(name)
        return getattr(capture, name)

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> Any:
        global _OPEN
        try:
            return self._capture.__exit__(exc_type, exc_value, traceback)
        finally:
            if self._stream is not None and self._device is not None:
                self._scope.__exit__(exc_type, exc_value, traceback)
                if self._handle:
                    _close_stream(self._device, self._handle)
                    self._handle = 0
            _OPEN = False


def _capture_device(warp: Any, kwargs: dict[str, Any]) -> Any:
    """Resolves the device Warp provides to the v3 capture call."""
    device = kwargs.get("device")
    stream = kwargs.get("stream")
    if device is None and stream is not None:
        device = stream.device
    return warp.get_device(device)


@contextlib.contextmanager
def _relaxed_default() -> Iterator[None]:
    """Makes ``wp.ScopedCapture`` construct :class:`_RelaxedWindow` for the duration of the block."""
    global _PLAIN_CAPTURE
    warp = _warp()
    if _PLAIN_CAPTURE is None:
        _PLAIN_CAPTURE = warp.ScopedCapture
    warp.ScopedCapture = _RelaxedWindow  # type: ignore[assignment]
    try:
        yield
    finally:
        warp.ScopedCapture = _PLAIN_CAPTURE  # type: ignore[assignment]


def _manager() -> Any:
    """Returns ``NewtonManager`` if the stack has already imported it, else ``None``. Never imports it."""
    module = sys.modules.get("isaaclab_newton.physics.newton_manager")
    return None if module is None else getattr(module, "NewtonManager", None)


def patch(manager: Any) -> tuple[str, ...]:
    """Opens that manager's scene-build captures in the relaxed, non-blocking window.

    Idempotent, so every hand-out of the class may call it. A subclass named in :data:`_KEEP_ITS_OWN_WINDOW` is given the
    capture call it had back, so this cannot move that tier's readings.

    Args:
        manager: The manager class to patch, usually ``NewtonManager``.

    Returns:
        One entry per patch in effect, ``"<class>.<method>"``; the same tuple on every call.
    """
    global _APPLIED
    if _APPLIED is not None:
        return _APPLIED
    return _install_patch(manager)


def _install_patch(manager: Any) -> tuple[str, ...]:
    """Installs the capture wrapper once after the module-level state is known."""
    global _APPLIED, _ORIGINAL
    if manager is None:
        _APPLIED = ()
        return _APPLIED
    if getattr(manager, "_osl_relaxed_window", False):
        _APPLIED = ()
        return _APPLIED
    original = manager._capture_graph
    _ORIGINAL = original.__func__

    def patched(cls: Any, capture_target: Callable[[], None]) -> Any:
        with _relaxed_default():
            return original.__func__(cls, capture_target)

    patched._osl_relaxed_window = True  # type: ignore[attr-defined]
    manager._capture_graph = classmethod(patched)
    manager._osl_relaxed_window = True  # type: ignore[attr-defined]
    _APPLIED = (f"{manager.__name__}._capture_graph",)
    _repin_kept(manager)
    return _APPLIED


def _repin_kept(manager: Any) -> bool:
    """Gives a tier that keeps its own window the capture call it inherited, so this module cannot move its readings.

    Set as a fresh ``classmethod`` over the unbound function rather than as the bound method it was read from: upstream's
    call takes the class it was reached through, and a bound method would hand it the base class instead of the tier.
    """
    module = sys.modules.get(_KEEP_ITS_OWN_WINDOW[0])
    kept = None if module is None else getattr(module, _KEEP_ITS_OWN_WINDOW[1], None)
    if kept is None or _ORIGINAL is None or not issubclass(kept, manager):
        return False
    kept._capture_graph = classmethod(_ORIGINAL)
    kept._osl_relaxed_window = False
    return True


def patch_symbol(name: str, value: Any) -> tuple[str, ...]:
    """Patches ``value`` when the seam is handing out a class this module has a window for.

    Args:
        name: The upstream symbol name being resolved.
        value: The resolved object.

    Returns:
        :func:`patch`'s report when the name is one this module covers, else ``()``.
    """
    if name == _KEEP_ITS_OWN_WINDOW[1]:
        _repin_kept(_manager() or value)
        return ()
    if name != "NewtonManager":
        return ()
    return patch(value)


def apply() -> tuple[str, ...]:
    """Patches the manager if the stack has already imported it; otherwise reports nothing yet.

    A funnel may call this freely: it imports nothing, so it cannot reorder the stack's own imports.

    Returns:
        :func:`patch`'s report, or ``()`` while the manager is not imported.
    """
    return patch(_manager())
