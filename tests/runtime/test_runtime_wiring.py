"""Regression tests for runner module wiring and FK target shapes."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, get_type_hints

import numpy as np
import torch

from sensetwin.runtime.record import EpisodeRecorder
from sensetwin.runtime.runner import run_task_camera_flags
from sensetwin.runtime.runner import run_task_camera_resolution
from sensetwin.runtime.runner import run_task_cameras
from sensetwin.runtime.runner import run_task_export
from sensetwin.runtime.runner import run_task_recording_session


def test_camera_resolution_uses_flag_helpers(monkeypatch) -> None:
    calls: list[tuple[object, ...]] = []
    sensors = SimpleNamespace(
        views=("wrist",),
        projection=None,
        fov_deg=None,
        state_lens=lambda view, **values: calls.append(
            ("lens", view, values)
        ),
        state_observe=lambda views: calls.append(("observe", views)),
        entry=lambda view: view,
        observation=lambda: None,
    )
    cfg = SimpleNamespace(sensors=sensors)
    monkeypatch.setattr(
        run_task_camera_resolution,
        "camera_mounts",
        lambda *_args, **_kwargs: (SimpleNamespace(lens="lens"),),
    )

    views, lenses = run_task_camera_resolution.resolve_cameras(
        cfg,
        sensor=None,
        projection=["wrist=fisheye"],
        fov=["wrist=90"],
        observe=["wrist"],
    )

    assert views == ("wrist",)
    assert lenses == {"wrist": "lens"}
    assert ("observe", ["wrist"]) in calls
    assert run_task_cameras.parse_angle is run_task_camera_flags.parse_angle
    assert run_task_cameras.parse_angle("90", "--camera-fov") == 90.0


def test_recording_session_uses_shared_recording_options(
    monkeypatch,
) -> None:
    received: dict[str, Any] = {}

    class Recorder:
        def __init__(self, env: object, **kwargs: Any) -> None:
            received["env"] = env
            received.update(kwargs)

    monkeypatch.setattr(
        run_task_recording_session,
        "EpisodeRecorder",
        Recorder,
    )
    group = SimpleNamespace(name="state")
    env = SimpleNamespace(
        spec=SimpleNamespace(
            observations=SimpleNamespace(
                state_groups=lambda: (group,)
            )
        )
    )
    cfg = SimpleNamespace(
        meta=SimpleNamespace(description="test task"),
        sim=SimpleNamespace(dt=0.02),
        decimation=2,
    )
    run = SimpleNamespace(close=lambda _payload: None)

    recorder = run_task_recording_session._open_exporter(
        cfg,
        env,
        run,
    )

    assert isinstance(recorder, Recorder)
    assert received["env"] is env
    assert received["fps"] == 25.0
    assert received["observe_groups"] == ("state",)


def test_export_annotations_resolve_at_runtime() -> None:
    hints = get_type_hints(run_task_export._export_combination)

    assert hints["read"] is Any
    assert hints["return"] == list[dict[str, Any]]


def test_forward_action_sends_only_arm_targets_to_fk() -> None:
    class FakeFK:
        def __init__(self) -> None:
            self.target: torch.Tensor | None = None

        def evaluate_numpy(self, target: torch.Tensor) -> np.ndarray:
            self.target = target
            return np.zeros((target.shape[0], 1, 7), dtype=np.float32)

    recorder = EpisodeRecorder.__new__(EpisodeRecorder)
    recorder.fk = FakeFK()
    recorder.arm_ids = (1, 2, 3, 4, 5, 6, 7)
    target = torch.arange(18, dtype=torch.float32).reshape(2, 9)

    poses = recorder._forward_action(target)

    assert poses is not None
    assert poses.shape == (2, 1, 7)
    assert recorder.fk.target is not None
    assert torch.equal(
        recorder.fk.target,
        target[:, [1, 2, 3, 4, 5, 6, 7]],
    )

def test_camera_isp_schema_skips_a_recorded_pad_view(monkeypatch) -> None:
    """A recorded view is not always a camera: a pad's picture carries no ISP."""
    camera = SimpleNamespace(cfg=SimpleNamespace(isp_cfg="summary"))
    pad = SimpleNamespace(cfg=SimpleNamespace(isp_cfg=None))
    env = SimpleNamespace(
        cfg=SimpleNamespace(sensors=SimpleNamespace(views=("scene",))),
        scene={"camera_scene": camera, "tactile_pad_left": pad},
    )
    monkeypatch.setattr(
        run_task_recording_session, "isp_summary", lambda cfg: cfg
    )

    summary = run_task_recording_session._camera_isp_schema(
        env, ("scene", "pad_left"), True
    )

    assert summary == {"scene": "summary"}


def test_finish_recording_writes_and_reports_manifest(capsys):
    manifest = dict(file="run.h5", rows=3, episodes=1, successes=1, frames=0,
                    bytes=1000, frame_encoding="raw", orphan_rows=0)
    written = {}
    result = run_task_recording_session.finish_recording(
        SimpleNamespace(close=lambda: manifest),
        SimpleNamespace(write_json=written.__setitem__),
    )
    assert result == written["recording.json"] == manifest
    assert "run.h5: 3 rows, 1 episode(s)" in capsys.readouterr().out
