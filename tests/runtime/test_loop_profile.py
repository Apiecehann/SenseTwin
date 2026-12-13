"""Tests for host and injected CUDA loop timing."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


def _loop_profile_type():
    path = (
        Path(__file__).resolve().parents[2]
        / "sensetwin"
        / "runtime"
        / "profiling.py"
    )
    spec = importlib.util.spec_from_file_location("_loop_profile", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LoopProfile


LoopProfile = _loop_profile_type()


class _Clock:
    def __init__(self) -> None:
        self.now = 10.0

    def __call__(self) -> float:
        return self.now


def test_host_profile_keeps_legacy_timing_fields() -> None:
    clock = _Clock()
    profile = LoopProfile(0.02, clock=clock)

    clock.now = 10.25
    profile.interval("controller")
    profile.phase("grasp")
    clock.now = 10.5
    summary = profile.summary()

    assert summary["components_wall_s"] == {"controller": 0.25}
    assert summary["phases"]["grasp"] == {
        "steps": 1,
        "simulation_s": 0.02,
    }
    assert "cuda" not in summary


def test_cuda_profile_synchronizes_once(monkeypatch) -> None:
    class Event:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing is True

        def record(self) -> None:
            return None

        def elapsed_time(self, other: "Event") -> float:
            return 250.0

    calls = SimpleNamespace(sync=0)

    def synchronize(device: object) -> None:
        calls.sync += 1

    cuda = SimpleNamespace(
        Event=Event,
        is_available=lambda: True,
        synchronize=synchronize,
    )
    torch = SimpleNamespace(
        cuda=cuda,
        device=lambda value: f"device:{value}",
    )
    monkeypatch.setitem(sys.modules, "torch", torch)

    clock = _Clock()
    profile = LoopProfile(0.02, clock=clock, device="cuda:0")
    profile.interval("camera_acquisition")
    profile.interval("sensed_acquisition")
    summary = profile.summary()

    assert calls.sync == 1
    assert summary["cuda"]["enabled"] is True
    assert summary["cuda"]["device"] == "device:cuda:0"
    assert summary["cuda"]["components_device_s"] == {
        "camera_acquisition": 0.25,
        "sensed_acquisition": 0.25,
    }


def test_cuda_ring_drains_without_losing_intervals(monkeypatch) -> None:
    class Event:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing is True

        def record(self) -> None:
            return None

        def elapsed_time(self, other: "Event") -> float:
            return 250.0

    calls = SimpleNamespace(sync=0)

    def synchronize(device: object) -> None:
        calls.sync += 1

    cuda = SimpleNamespace(Event=Event, is_available=lambda: True,
                           synchronize=synchronize)
    torch = SimpleNamespace(cuda=cuda, device=lambda value: value)
    monkeypatch.setitem(sys.modules, "torch", torch)
    profile = LoopProfile(0.02, clock=_Clock(), device="cuda:0",
                          max_segments=2)
    for _ in range(5):
        profile.interval("controller")
    summary = profile.summary()
    assert calls.sync == 3
    assert summary["cuda"]["components_device_s"] == {"controller": 1.25}
    assert summary["cuda"]["dropped_count"] == 0
    assert summary["cuda"]["max_segments"] == 2
    assert summary["cuda"]["retained_segments"] == 0
