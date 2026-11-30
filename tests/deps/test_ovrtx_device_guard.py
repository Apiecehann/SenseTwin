"""The window one process at a time may create, load or destroy an RTX context in.

`deps/ovrtx_renderer.device_guard` is what stands between this tier and the runtime's device-wide state, and the shape
of the window is measured rather than assumed: **two** processes each *cycling* 40 contexts of the wheel's own scene
lost **2** of **6** processes to `STATUS_HEAP_CORRUPTION` and an access violation named `shutdownRTX`, while two
processes each *holding* a context ran **1441** and **1447** steps beside each other unharmed (twice) and **80**
contexts created and destroyed one process at a time finished green. So what may not happen is a context appearing or
disappearing inside a peer's use of the device - not two contexts existing (`docs/01-dependencies` §11, and the module
docstring states every number).

Every test here drives a guard on a path of its own, and never `DEVICE_LOCK`: the suite runs two workers and one of them
may be inside a real window, which a test of the window must not itself hold.

The file asks for the wheel at its own module scope, and it is one of the files `tests/test_optional_path_skips.py`
excepts for that: the guard lives in `deps/ovrtx_renderer.py`, so reading it means importing the module that imports the
runtime, and there is no test here that could run without it. What the *window* then costs a machine that never
installed the wheel is nothing - it is not built at all.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("pxr.Usd")  # first: the runtime publishes its own USD plugin paths (docs/01-dependencies §4)
pytest.importorskip("ovrtx")
pytest.importorskip("isaaclab_ov")

from deps import ovrtx_renderer  # noqa: E402
from deps.ovrtx_renderer import DeviceBusy, MultiViewOVRTXRenderer, _DeviceGuard  # noqa: E402
from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer  # noqa: E402

HOLD_S = 1.0
"""How long the stand-in peer below holds the window for [s]."""


def test_a_window_is_a_directory_and_is_gone_once_it_is_let_go(tmp_path: Path) -> None:
    """The window is one name every process can see, and letting it go removes it."""
    path = tmp_path / "window"
    guard = _DeviceGuard()

    guard.hold(path=path)
    assert path.is_dir(), "the window was not claimed where a peer would look for it"
    assert guard.held == 1

    guard.let_go(path=path)
    assert not path.exists(), "the window was still there after it was let go"
    assert guard.held == 0


def test_a_second_hold_in_one_process_does_not_wait_for_itself(tmp_path: Path) -> None:
    """Two contexts in one process is this tier's own case, so the second hold counts rather than waits."""
    path = tmp_path / "window"
    guard = _DeviceGuard()

    guard.hold(path=path)
    guard.hold(path=path)
    assert guard.held == 2

    guard.let_go(path=path)
    assert path.is_dir(), "the window went while a hold was still outstanding"
    guard.let_go(path=path)
    assert not path.exists()


def test_a_window_left_silent_is_stolen(tmp_path: Path) -> None:
    """A holder killed inside the runtime cannot let its window go, so silence is what a peer reads as abandoned."""
    path = tmp_path / "window"
    path.mkdir()
    aged = time.time() - ovrtx_renderer.GUARD_STALE_S - 10.0
    os.utime(path, (aged, aged))
    guard = _DeviceGuard()

    guard.hold(wait_s=1.0, path=path)
    assert guard.held == 1, "the silent window was not taken"
    guard.let_go(path=path)
    assert not path.exists()


def test_a_window_that_has_gone_silent_is_stolen_before_the_wait_gives_up() -> None:
    """The two bounds are ordered: silence is what ends a dead holder's window, not the waiter's own deadline."""
    assert ovrtx_renderer.GUARD_STALE_S < ovrtx_renderer.GUARD_WAIT_S


def test_a_window_a_peer_holds_is_waited_for(tmp_path: Path) -> None:
    """A live peer's window is waited out rather than broken into, and taken as soon as it is given up."""
    path = tmp_path / "window"
    holder = subprocess.Popen(  # noqa: S603  # this interpreter, holding the window where a peer process would
        [
            sys.executable,
            "-c",
            "import pathlib, sys, time; p = pathlib.Path(sys.argv[1]); p.mkdir(); time.sleep(float(sys.argv[2])); "
            "p.rmdir()",
            str(path),
            str(HOLD_S),
        ]
    )
    try:
        deadline = time.monotonic() + 10.0
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert path.is_dir(), "the stand-in peer never claimed the window"

        guard = _DeviceGuard()
        started = time.monotonic()
        guard.hold(wait_s=10.0, path=path)
        waited = time.monotonic() - started
        assert waited >= 0.2, f"the window was taken in {waited:.2f} s while a peer still held it"
        guard.let_go(path=path)
    finally:
        holder.wait(timeout=10)
    assert not path.exists()


def test_a_window_no_one_lets_go_raises_with_the_path_to_remove(tmp_path: Path) -> None:
    """A window held past its wait is reported by name, and a failed wait leaves this process holding nothing."""
    path = tmp_path / "window"
    path.mkdir()
    guard = _DeviceGuard()

    with pytest.raises(DeviceBusy) as refused:
        guard.hold(wait_s=0.2, path=path)
    assert str(path) in str(refused.value), "the failure does not name the directory to remove"
    assert guard.held == 0, "a refused hold left the window claimed"
    assert path.is_dir(), "the peer's window was taken rather than waited for"


def test_the_tier_holds_the_window_across_the_context_it_builds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A context is built and destroyed inside the window, and the tier takes and gives it up itself.

    The vendored constructor and teardown are stood in for, so what is read is where the tier puts the window rather
    than what the runtime does with a GPU (`tests/deps/test_ovrtx_context.py` reads the rest of that path).
    """
    path = tmp_path / "window"
    inside: dict[str, bool] = {}

    def fake_init(self: OVRTXRenderer, cfg: object) -> None:
        inside["creating"] = path.is_dir()
        self._renderer = SimpleNamespace(destroy=lambda: None)  # what the vendored constructor leaves for this tier to bound
        self._object_binding = None
        self._object_newton_indices = None
        self._camera_binding = None
        self._render_product_paths = []

    def fake_cleanup(self: OVRTXRenderer, render_data: object) -> None:
        inside["destroying"] = path.is_dir()

    monkeypatch.setattr(OVRTXRenderer, "__init__", fake_init)
    monkeypatch.setattr(OVRTXRenderer, "cleanup", fake_cleanup)
    monkeypatch.setattr(ovrtx_renderer, "DEVICE_LOCK", path)
    monkeypatch.setattr(ovrtx_renderer, "_DEVICE", _DeviceGuard())

    backend = MultiViewOVRTXRenderer(
        cfg=SimpleNamespace(log_level="error", log_file_path="ovrtx_renderer.log", use_ovrtx_cloning=False)
    )
    backend._ensure_context()
    assert inside["creating"], "the context was built outside the window"
    assert path.is_dir(), "the tier built a context without holding the device's window"
    assert ovrtx_renderer._DEVICE.held == 1

    backend._release()
    assert inside["destroying"], "the context was destroyed outside the window"
    assert not path.exists(), "the tier gave the window up and left it behind"
    assert ovrtx_renderer._DEVICE.held == 0


def test_a_context_that_could_not_be_built_gives_the_window_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A runtime that refuses to build leaves no window behind, which is what a failed run would otherwise hold."""
    path = tmp_path / "window"

    def refusing_init(self: OVRTXRenderer, cfg: object) -> None:
        raise RuntimeError("no RTX device")

    monkeypatch.setattr(OVRTXRenderer, "__init__", refusing_init)
    monkeypatch.setattr(ovrtx_renderer, "DEVICE_LOCK", path)
    monkeypatch.setattr(ovrtx_renderer, "_DEVICE", _DeviceGuard())

    backend = MultiViewOVRTXRenderer(
        cfg=SimpleNamespace(log_level="error", log_file_path="ovrtx_renderer.log", use_ovrtx_cloning=False)
    )
    with pytest.raises(RuntimeError):
        backend._ensure_context()
    assert not path.exists(), "a context that failed to build kept the device's window"
    assert ovrtx_renderer._DEVICE.held == 0
