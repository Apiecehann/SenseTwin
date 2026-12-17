"""Collection summary remains JSON-serializable with path products."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from scripts.collect_artifacts import _summary_payload


def test_collection_summary_serializes_paths(tmp_path: Path) -> None:
    setup = SimpleNamespace(
        args=SimpleNamespace(
            task="SenseTwin-CubePlate-v0",
            scenery="lab-real2sim",
            robot="franka",
            renderer="newton_warp",
            depth_profile="clean",
        ),
        spec_hash="abc",
        target_eps=1,
        trial_plan=SimpleNamespace(summary=lambda: {}),
        fps=30.0,
        started_at=0.0,
        controller=SimpleNamespace(diagnostic_summary=lambda: {
            "phase": "push", "tool_speed_m_s": {"mean": 0.08}}),
    )
    episode = SimpleNamespace(success=True, length=1)
    session = SimpleNamespace(
        collected_episodes=[episode],
        attempted_episodes=1,
        episode_outcomes=[],
        ep0_scene_frames=[],
        ep0_success=True,
        ep_sensed_records=[],
    )

    summary = _summary_payload(
        setup,
        session,
        (tmp_path / "data.h5", tmp_path / "zarr"),
        {},
        {},
        {},
        tmp_path / "video.mp4",
    )

    json.dumps(summary)
    assert summary["zarr_path"] == str(tmp_path / "zarr")
    assert summary["controller_diagnostics"]["phase"] == "push"
