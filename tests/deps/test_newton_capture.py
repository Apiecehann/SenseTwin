"""The window a scene build records its graph in, and the calls that window has to survive.

A scene build's capture window is long -- it is where the build's kernels are loaded -- and everything that lands in it
is judged by CUDA against the stream it was opened on. ``wp.ScopedCapture()``'s defaults are a ThreadLocal capture on
Warp's *device stream*, which is a blocking stream and therefore bound to the legacy stream for the life of the capture;
one call that breaks those rules invalidates it, and the failure surfaces at the **next** Warp launch as ``Warp CUDA
error 901``. That is what a scene build after a long history of tests hits, and it is why a test-suite schedule change
could not be verified: which calls land in the window depends on the order the tests ran in.

:mod:`deps.newton_capture` reopens that window the way Newton's own RTX path opens it -- a fresh **non-blocking**
stream, in **relaxed** mode -- so a call the default window cannot refuse is tolerated instead of poisoning the build.
These tests pin the window's behaviour, the graph that comes out of it (an empty or mis-streamed capture would replay
as nothing, which is worse than the crash it replaces), and the module-boundary rule its hook depends on: the seam
imports it, so importing it must not import the stack.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # noqa: F841 - its presence is what makes the runtime library resolvable here
wp = pytest.importorskip("warp")

from deps import newton_capture  # noqa: E402

_CUDA_MEMCPY_HOST_TO_DEVICE = 1
_DEVICE = "cuda:0"
_STACK_ROOTS = ("warp", "newton", "isaaclab", "isaaclab_newton")


@wp.kernel
def _write_seven(values: wp.array(dtype=wp.float32)):
    values[0] = 7.0


def _load_cudart():
    """Returns the CUDA runtime library, by name or from the installed toolkit, or ``None``."""
    candidates = [ctypes.util.find_library("cudart"), "cudart64_13.dll", "cudart64_12.dll"]
    toolkit = os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    candidates.extend(sorted(glob.glob(os.path.join(toolkit, "*", "bin", "cudart64_*.dll")), reverse=True))
    for name in candidates:
        if not name:
            continue
        try:
            library = ctypes.CDLL(name)
        except OSError:
            continue
        library.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        library.cudaMemcpy.restype = ctypes.c_int
        return library
    return None


def _cuda() -> bool:
    """Whether a CUDA device is present, so the tests skip rather than fail on a machine without one."""
    wp.init()
    return bool(wp.get_cuda_devices())


def test_the_scene_window_tolerates_a_pageable_upload_and_records_the_launch() -> None:
    """The window the shim opens survives a pageable host->device copy, and its graph replays the work it recorded.

    A pageable ``cudaMemcpy`` to the device stream's capture is refused with ``cudaErrorStreamCaptureImplicit`` (906)
    and invalidates it; the same copy on a non-blocking stream in relaxed mode is accepted. The copy is deliberately
    *not* expected in the graph -- relaxed mode tolerates such a call rather than recording it -- so what the replay is
    checked against is the kernel, on an array zeroed after the window closed.
    """
    if not _cuda():
        pytest.skip("needs a CUDA device")
    cudart = _load_cudart()
    if cudart is None:
        pytest.skip("libcudart is not loadable on this machine")

    device = wp.get_device(_DEVICE)
    values = wp.zeros(4, dtype=wp.float32, device=device)
    host = np.arange(4, dtype=np.float32)
    seen: list[int] = []

    def simulate() -> None:
        seen.append(cudart.cudaMemcpy(values.ptr, host.ctypes.data, host.nbytes, _CUDA_MEMCPY_HOST_TO_DEVICE))
        wp.launch(_write_seven, dim=1, inputs=[values])

    graph = newton_capture.open_scene_window(simulate, device)

    assert seen == [0], (
        "a pageable upload inside the scene window must be tolerated, but the runtime reported "
        f"CUDA error {seen[0] if seen else 'none'}; the window is not the relaxed, non-blocking one"
    )
    assert graph is not None, "the window produced no graph"

    values.zero_()
    wp.capture_launch(graph)
    wp.synchronize_device(device)
    assert values.numpy().tolist() == [7.0, 0.0, 0.0, 0.0], (
        "the replayed graph did not run the kernel the window recorded: an empty or mis-streamed capture replays as "
        "nothing, which is worse than the crash it replaces"
    )


def _default_window_copy() -> tuple[int, str | None]:
    """Runs the pageable copy and the launch inside Warp's **default** window, and reports what the driver did.

    The body of :func:`test_the_default_window_does_not_tolerate_it`, which runs it in a process of its own for the
    reason that test gives.

    Returns:
        The ``cudaMemcpy``'s return code, and the text of the error the launch raised, or ``None`` when it did not.
    """
    cudart = _load_cudart()
    device = wp.get_device(_DEVICE)
    values = wp.zeros(4, dtype=wp.float32, device=device)
    host = np.arange(4, dtype=np.float32)
    codes: list[int] = []
    try:
        with wp.ScopedCapture():
            codes.append(cudart.cudaMemcpy(values.ptr, host.ctypes.data, host.nbytes, _CUDA_MEMCPY_HOST_TO_DEVICE))
            wp.launch(_write_seven, dim=1, inputs=[values])
    except RuntimeError as exc:
        return (codes[0] if codes else 0), str(exc)
    return (codes[0] if codes else 0), None


def test_the_default_window_does_not_tolerate_it() -> None:
    """The default window refuses that same copy -- the measured reason this shim exists.

    **It runs in a process of its own, and that is part of the test rather than tidiness.** This is a window that fails
    by *invalidating a capture*, and the invalidation outlives the case: Warp's ``ScopedCapture.__exit__`` calls
    ``capture_end`` and **swallows its failure** when an exception is already in flight, so the stream is left capturing
    and every later legacy-stream call in that process is refused with ``cudaErrorStreamCaptureImplicit`` (906). Measured
    on this box: `tests/integration/test_vase_render.py` passes **5 of 5** alone in **20.74 s** and errors **5 of 5** in
    **4.92 s** with this case run before it in one process, dying in ``_init_usd_physics_scene`` on the scene build's own
    ``torch.tensor(cfg.gravity, ...)``. That is the suite's *schedule-sensitive* scene-build failure, and it is this case
    rather than a rate: the file it was attributed to did not exist when that history was measured. Confining it is what
    makes a schedule change safe to verify, and the process is the only boundary that holds.

    Skipped rather than failed when a driver accepts the copy: the claim is about what the *defaults* do on the driver
    this suite runs against, and a driver that changes its mind makes the shim unnecessary rather than wrong.
    """
    if not _cuda():
        pytest.skip("needs a CUDA device")
    if _load_cudart() is None:
        pytest.skip("libcudart is not loadable on this machine")

    code = (
        "import importlib.util, json, sys\n"
        f"spec = importlib.util.spec_from_file_location('probe', {__file__!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules['probe'] = module\n"
        "spec.loader.exec_module(module)\n"
        "print('PROBE ' + json.dumps(list(module._default_window_copy())))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=300, cwd=os.getcwd()
    )
    assert result.returncode == 0, (
        f"the probe process exited {result.returncode} rather than reporting the window's behaviour: "
        f"{result.stderr.strip()[-400:]}"
    )
    reported = [line for line in result.stdout.splitlines() if line.startswith("PROBE ")]
    assert reported, f"the probe process reported nothing: {result.stdout.strip()[-400:]}"
    copy_code, message = json.loads(reported[-1][len("PROBE ") :])

    if message is None:
        if copy_code == 0:
            pytest.skip(
                "this driver accepts a pageable upload in a ThreadLocal window; the shim is then belt and braces"
            )
        pytest.fail(f"the copy was refused with CUDA error {copy_code} yet the default window ended without complaint")
    assert copy_code != 0, "the capture failed without the copy being refused"
    assert "901" in message or "capture" in message.lower(), f"unexpected failure: {message}"


def test_the_seam_patches_the_manager_it_hands_out() -> None:
    """Resolving ``NewtonManager`` through the seam is what installs the window, and it is installed once."""
    pytest.importorskip("isaaclab_newton")
    from deps import resolve_symbol

    manager, _module = resolve_symbol("NewtonManager")
    assert getattr(manager, "_osl_relaxed_window", False), (
        "the seam handed out a manager whose capture call is not the one this module installs"
    )
    assert newton_capture._APPLIED == (f"{manager.__name__}._capture_or_defer_graph",)
    assert resolve_symbol("NewtonManager")[0] is manager


def test_capture_preserves_the_selected_solver_subclass(monkeypatch) -> None:
    """A custom solver's substep hooks must be included in its captured graph."""
    from contextlib import nullcontext

    class Base:
        @classmethod
        def _capture_or_defer_graph(cls):
            return cls._simulate()

        @classmethod
        def _simulate(cls):
            return "base"

    class Instrumented(Base):
        @classmethod
        def _simulate(cls):
            return "with contact meter"

    monkeypatch.setattr(newton_capture, "_APPLIED", None)
    monkeypatch.setattr(newton_capture, "_ORIGINAL", None)
    monkeypatch.setattr(newton_capture, "_relaxed_default", nullcontext)
    newton_capture.patch(Base)
    assert Base._capture_or_defer_graph() == "base"
    assert Instrumented._capture_or_defer_graph() == "with contact meter"


def test_the_coupled_pad_tier_keeps_the_managers_own_window() -> None:
    """The one tier whose readings move in this window keeps what it had: the manager's own capture call.

    A subclass that inherits the patched call would record in the new window, so the tier is re-pinned to a fresh
    ``classmethod`` over the original function -- not to the bound method, which would hand upstream's call the base
    class instead of the tier.
    """
    pytest.importorskip("isaaclab_contrib")
    from deps import resolve_symbol

    manager, _module = resolve_symbol("NewtonManager")
    coupled, _module = resolve_symbol("NewtonCoupledMJWarpVBDManager")
    assert getattr(manager, "_osl_relaxed_window", False), "the base manager's window was not installed"
    assert not getattr(coupled, "_osl_relaxed_window", False), "the coupled tier kept the new window"
    assert coupled._capture_or_defer_graph.__func__ is not manager._capture_or_defer_graph.__func__, (
        "the coupled tier still inherits the window this module installs"
    )
    assert coupled.__mro__[1]._capture_or_defer_graph.__func__ is manager._capture_or_defer_graph.__func__


def test_importing_this_module_imports_no_stack_module() -> None:
    """The seam imports it during a resolution, so it must not import the stack itself.

    Importing the manager from a funnel makes it the process's first ``isaaclab*`` module, and that changes what the
    rest of the stack binds -- measured as a physics change on the pad tier (``docs/01-dependencies`` §12). This is the
    rule that keeps the hook from doing it.
    """
    code = (
        "import sys, deps.newton_capture; "
        f"print(sorted(n for n in {_STACK_ROOTS!r} if n in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=300, cwd=os.getcwd()
    )
    assert result.stdout.strip() == "[]", f"importing deps.newton_capture imported the stack: {result.stdout.strip()}"
