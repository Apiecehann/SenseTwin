"""Wall-time accounting for the preview capture sidecar."""

from contextlib import ExitStack
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import harness_run as run
from sensetwin.envs.sim2real_bench import harness_profile as profile
from sensetwin.envs.sim2real_bench import harness_observer as observer
from sensetwin.envs.sim2real_bench.harness_run import close_writer


def test_default_skips_clock_and_output(monkeypatch, tmp_path):
    monkeypatch.delenv("SENSETWIN_CAPTURE_PROFILE", raising=False)
    monkeypatch.setattr(profile, "perf_counter_ns", pytest.fail)
    with profile.capture_profile(tmp_path):
        with profile.stage("reset"):
            pass
    assert not list(tmp_path.iterdir())


def test_capture_statistics(monkeypatch, tmp_path):
    monkeypatch.setenv("SENSETWIN_CAPTURE_PROFILE", "1")
    ticks = iter([0, 1, 2, 3, 6, 7])
    clock = lambda: next(ticks) * 1_000_000
    monkeypatch.setattr(profile, "perf_counter_ns", clock)
    with profile.capture_profile(tmp_path):
        for _ in range(2):
            with profile.stage("advance"):
                pass
    data = json.loads((tmp_path / "capture_profile.json").read_text())
    assert data["capture_ms"] == 7
    assert data["stages"]["advance"] == pytest.approx({
        "count": 2, "median_ms": 2, "p95_ms": 2.9, "total_ms": 4,
    })


def test_video_calls_counted_per_stream(monkeypatch, tmp_path):
    monkeypatch.setenv("SENSETWIN_CAPTURE_PROFILE", "1")
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    monkeypatch.setattr(observer, "compose_montage", lambda *a: frame)
    streams = [Mock(), Mock(), Mock()]
    state = SimpleNamespace(
        writer=streams[0], view_writers={"scene": streams[1]},
        ready_frames=None, camera_strip=streams[2],
    )
    frames = {"scene": frame}
    with profile.capture_profile(tmp_path):
        observer.write_montage(state, frames, None, None)
        observer.write_views(state, frames)
        for stream in streams:
            close_writer(stream)
            stream.write.assert_called_once()
            stream.close.assert_called_once()
    data = json.loads((tmp_path / "capture_profile.json").read_text())
    stages = data["stages"]
    assert stages["camera_strip"]["count"] == 1
    assert stages["montage"]["count"] == 1
    assert stages["ffmpeg_write"]["count"] == 3
    assert stages["ffmpeg_close"]["count"] == 3


def test_joint_read_timings(monkeypatch, tmp_path):
    monkeypatch.setenv("SENSETWIN_CAPTURE_PROFILE", "1")
    monkeypatch.setattr(run, "Mp4PipeWriter", Mock())
    monkeypatch.setattr(run, "save_initial", Mock())
    monkeypatch.setattr(run, "read_tactile", Mock())
    monkeypatch.setattr(run, "capture_visuals", Mock())
    monkeypatch.setattr(run, "write_montage", Mock())
    monkeypatch.setattr(run, "write_views", Mock())
    read = Mock(return_value=({}, {}))
    monkeypatch.setattr(run, "read_preview", read)
    state = SimpleNamespace(writer=Mock())
    layout = SimpleNamespace(tile_width=2, tile_height=2)
    views = SimpleNamespace(paths={"scene": "", "wrist": ""})
    env = Mock()
    with profile.capture_profile(tmp_path), ExitStack() as outputs:
        run._open_views(
            state, outputs, views, layout, tmp_path, True, env, {},
        )
        run.capture_step(
            env, state, {}, tmp_path, 0, {}, {}, observer=views, layout=layout,
        )
        run.capture_step(
            env, state, None, tmp_path, 1, {}, {}, observer=None, layout=None,
        )
    assert read.call_count == 2
    data = json.loads((tmp_path / "capture_profile.json").read_text())
    assert data["stages"]["initial_preview_capture"]["count"] == 1
    assert data["stages"]["preview_capture"]["count"] == 1
