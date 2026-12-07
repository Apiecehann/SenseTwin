"""The CUDA window a scene build's physics graph is captured in.

``NewtonManager._capture_graph`` records the step with ``wp.ScopedCapture`` on
Warp's device stream, which is a **blocking** stream. CUDA binds a blocking
stream to the legacy default stream for the life of a capture, so any work
another library issues there -- a torch allocation, a torch kernel -- is
refused with ``cudaErrorStreamCaptureImplicit`` (906) at the call that makes
it, not at the capture that opened.

Two measured facts decide this window (RTX 5070, driver 13.5, warp 1.20):

* A **non-blocking** stream removes the 906: nothing implicitly synchronises
  with legacy stream 0 while the capture is open. Relaxed mode alone does not
  -- a capture on a blocking stream fails with 906 in relaxed mode too.
* A capture-unsafe call that a library still makes (a lazy allocator grow, a
  module load) is refused with ``cudaErrorStreamCaptureUnsupported`` (900)
  when the capture stays thread-local, and tolerated in relaxed mode. Relaxed
  does not make inherently conflicting calls capturable: a context
  synchronise fails in every mode.

The window therefore opens on a fresh non-blocking torch stream, **routes
torch onto it**, and captures in relaxed mode. Routing is not optional:
torch's current stream is the legacy default stream, so a torch call made
while the window is open runs outside the graph and is never replayed. A
physics step that lost its torch work would replay wrong, not fail.

One tier is left alone: the gel pad's coupled manager records differently
enough in this window that its measured readings move, so
:data:`_KEEP_ITS_OWN_WINDOW` hands that tier the manager's own capture call
back.

The recorded body itself is Warp work only; ``tests/sim/test_capture_audit.py``
replays a real scene build through Warp's own window on request, so a torch
call that reached the region fails there instead of being lost from every
replay. This window is therefore the safety net for the case that stops being
true, not the thing that makes the build work.

Nothing here imports the stack: ``warp`` and ``torch`` are reached on first
call, and the manager class is patched where the seam hands it out
(:func:`patch_symbol`), never by importing it here.
"""

from __future__ import annotations

import sys
from typing import Any, Callable

__all__ = ["apply", "keep_own_window", "patch", "patch_symbol"]

_APPLIED: tuple[str, ...] | None = None
"""What :func:`patch` put in place, or ``None`` before it has patched anything."""

_ORIGINAL: Any = None
"""The manager's own capture call, kept for the tier that must keep it."""

_WARP: Any = None
"""The ``warp`` module, imported on first call rather than at import time."""

_TORCH: Any = None
"""The ``torch`` module, imported on first call rather than at import time."""

_KEEP_ITS_OWN_WINDOW = (
    (
        "isaaclab_contrib.custom_coupling.coupled_mjwarp_vbd_manager",
        "NewtonCoupledMJWarpVBDManager",
    ),
    (
        "sensetwin.sensors.tactile.backends.newton_pad_coupler",
        "NewtonCoupledPadManager",
    ),
    (
        "sensetwin.sensors.tactile.backends.newton_audio_coupler",
        "NewtonCoupledAudioManager",
    ),
)
"""The tiers that keep the manager's own capture window, as ``(module, class)`` pairs.

Three of them now: the vendored coupled manager (cloth's legacy path) and the two SenseTwin coupler subclasses a pad
and a soft specimen run. Each is a tier whose readings the relaxed non-blocking window moves, so each keeps the call it
inherited.
"""


def _warp() -> Any:
    global _WARP
    if _WARP is None:
        import warp

        _WARP = warp
    return _WARP


def _torch() -> Any:
    global _TORCH
    if _TORCH is None:
        import torch

        _TORCH = torch
    return _TORCH


def _capture(capture_target: Callable[[], None]) -> Any:
    """Records ``capture_target`` in this module's window and returns its graph.

    Args:
        capture_target: The body to record, called once with the window open.

    Returns:
        The captured graph, ready for ``wp.capture_launch``.
    """
    warp = _warp()
    torch = _torch()
    device = warp.get_device(None)
    stream = torch.cuda.Stream(
        device=torch.device("cuda", int(device.ordinal))
    )
    warp_stream = warp.stream_from_torch(stream)
    with torch.cuda.stream(stream):
        with warp.ScopedStream(warp_stream, sync_enter=False):
            with warp.ScopedCapture(
                stream=warp_stream,
                capture_mode=warp.CaptureMode.RELAXED,
            ) as capture:
                capture_target()
    return capture.graph


def _manager() -> Any:
    """Returns ``NewtonManager`` if the stack has already imported it, else ``None``."""
    module = sys.modules.get("isaaclab_newton.physics.newton_manager")
    return None if module is None else getattr(module, "NewtonManager", None)


def patch(manager: Any) -> tuple[str, ...]:
    """Opens that manager's scene-build captures in this module's window.

    Idempotent, so every hand-out of the class may call it. Every tier listed in
    :data:`_KEEP_ITS_OWN_WINDOW` is given the capture call it had back, so this
    cannot move that tier's readings.

    Args:
        manager: The manager class to patch, usually ``NewtonManager``.

    Returns:
        One entry per patch in effect, ``"<class>.<method>"``; the same tuple on
        every call.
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

    def capture_graph(cls: Any, capture_target: Callable[[], None]) -> Any:
        return _capture(capture_target)

    capture_graph._osl_relaxed_window = True  # type: ignore[attr-defined]
    manager._capture_graph = classmethod(capture_graph)
    manager._osl_relaxed_window = True  # type: ignore[attr-defined]
    _APPLIED = (f"{manager.__name__}._capture_graph",)
    _repin_kept(manager)
    return _APPLIED


def keep_own_window(manager: Any) -> bool:
    """Gives ``manager`` the capture call it inherited, so this window cannot move its readings.

    A manager class built **before** ``NewtonManager`` was patched has no original call to inherit yet, so this returns
    ``False`` and lets :func:`patch` pin it later through :data:`_KEEP_ITS_OWN_WINDOW`. The two paths are the same
    statement made at different times: whichever happens last leaves the tier on its own window.
    """
    if manager is None or _ORIGINAL is None:
        return False
    manager._capture_graph = classmethod(_ORIGINAL)
    manager._osl_relaxed_window = False
    return True


def _repin_kept(manager: Any) -> bool:
    """Gives every tier that keeps its own window the capture call it inherited.

    Set as a fresh ``classmethod`` over the unbound function rather than as the
    bound method it was read from: upstream's call takes the class it was
    reached through, and a bound method would hand it the base class instead of
    the tier.
    """
    pinned = False
    for module_name, name in _KEEP_ITS_OWN_WINDOW:
        module = sys.modules.get(module_name)
        kept = None if module is None else getattr(module, name, None)
        if kept is None or _ORIGINAL is None or not issubclass(kept, manager):
            continue
        kept._capture_graph = classmethod(_ORIGINAL)
        kept._osl_relaxed_window = False
        pinned = True
    return pinned


def patch_symbol(name: str, value: Any) -> tuple[str, ...]:
    """Patches ``value`` when the seam is handing out a class this module covers.

    Args:
        name: The upstream symbol name being resolved.
        value: The resolved object.

    Returns:
        :func:`patch`'s report when the name is one this module covers, else ``()``.
    """
    kept_names = {kept_name for _, kept_name in _KEEP_ITS_OWN_WINDOW}
    if name in kept_names:
        _repin_kept(_manager() or value)
        return ()
    if name != "NewtonManager":
        return ()
    return patch(value)


def apply() -> tuple[str, ...]:
    """Patches the manager if the stack has already imported it; otherwise reports nothing yet.

    A funnel may call this freely: it imports nothing, so it cannot reorder the
    stack's own imports.

    Returns:
        :func:`patch`'s report, or ``()`` while the manager is not imported.
    """
    return patch(_manager())
