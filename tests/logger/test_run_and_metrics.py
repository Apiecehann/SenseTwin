"""Run directories and metric aggregation.

The logger is filesystem-only, so these tests need nothing but a temporary directory — and they assert the properties
a long run depends on: a record is on disk as soon as it is written, and the summary arithmetic is what an eval report
would quote.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from logger import EpisodeRecord, MetricsRecorder, RunDir, RunInfo, code_revision


def _info(**overrides) -> RunInfo:
    payload = {"task_id": "OSL-Toy-v0", "mode": "smoke", "seed": 7, "num_envs": 4, "tag": "unit"}
    payload.update(overrides)
    return RunInfo(**payload)


def test_run_directory_layout_and_identity(tmp_path):
    run = RunDir(tmp_path, _info())
    try:
        assert run.path.parent == tmp_path / "OSL-Toy-v0"
        assert run.path.name.endswith("_unit")
        payload = json.loads((run.path / "run.json").read_text(encoding="utf-8"))
        for key in ("task_id", "mode", "seed", "num_envs", "tag", "code_revision", "started_at", "host"):
            assert key in payload, key
        assert payload["task_id"] == "OSL-Toy-v0"
        assert payload["started_at"]
    finally:
        run.close()


def test_written_documents_are_readable_and_sorted(tmp_path):
    run = RunDir(tmp_path, _info(tag=""))
    try:
        run.write_json("config.json", {"b": 1, "a": 2})
        text = (run.path / "config.json").read_text(encoding="utf-8")
        assert text.index('"a"') < text.index('"b"'), "keys should be written sorted for stable diffs"
        assert text.endswith("\n")
    finally:
        run.close()


def test_a_metric_record_is_on_disk_before_close(tmp_path):
    """A crashed run must still leave usable data, so each record is flushed as it is written."""
    run = RunDir(tmp_path, _info())
    record = EpisodeRecord(env_id=0, episode=1, steps=10, total_return=1.5, success=True)
    run.append_metrics(record.to_json_dict())
    lines = (run.path / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["success"] is True
    run.close()


def test_close_writes_the_summary_and_a_finish_timestamp(tmp_path):
    run = RunDir(tmp_path, _info())
    run.close({"episodes": 0})
    payload = json.loads((run.path / "run.json").read_text(encoding="utf-8"))
    assert payload["finished_at"] >= payload["started_at"]
    assert json.loads((run.path / "summary.json").read_text(encoding="utf-8")) == {"episodes": 0}


def test_context_manager_writes_a_run_file_even_without_a_summary(tmp_path):
    with RunDir(tmp_path, _info()) as run:
        path = run.path
    assert (path / "run.json").is_file()


def test_code_revision_is_a_non_empty_string():
    revision = code_revision()
    assert isinstance(revision, str) and revision


# ---------------------------------------------------------------------------- records


def test_record_json_has_the_documented_flat_keys():
    record = EpisodeRecord(
        env_id=3,
        episode=17,
        steps=240,
        total_return=12.5,
        success=True,
        first_success_step=118,
        terminated=True,
        extra={"note": "kept"},
    )
    payload = record.to_json_dict()
    assert payload["env_id"] == 3 and payload["episode"] == 17
    assert payload["note"] == "kept" and "extra" not in payload
    assert json.loads(json.dumps(payload)) == payload


def test_steps_to_success_is_none_until_the_predicate_latches():
    assert EpisodeRecord(env_id=0, episode=1, steps=5, total_return=0.0, success=False).steps_to_success is None
    assert EpisodeRecord(env_id=0, episode=1, steps=5, total_return=0.0, success=True, first_success_step=4).steps_to_success == 4


# ---------------------------------------------------------------------------- aggregation


def test_episode_indices_are_per_environment():
    recorder = MetricsRecorder()
    assert recorder.next_episode_index(0) == 1
    assert recorder.next_episode_index(0) == 2
    assert recorder.next_episode_index(1) == 1


def test_summary_of_no_episodes_is_zeroed():
    summary = MetricsRecorder().summary()
    assert summary.episodes == 0 and summary.success_rate == 0.0
    assert summary.mean_steps_to_success is None
    assert "episodes=0" in summary.format_line()


def test_summary_arithmetic():
    recorder = MetricsRecorder()
    recorder.extend(
        [
            EpisodeRecord(env_id=0, episode=1, steps=100, total_return=1.0, success=True, first_success_step=40),
            EpisodeRecord(env_id=1, episode=1, steps=200, total_return=3.0, success=False),
            EpisodeRecord(env_id=0, episode=2, steps=300, total_return=2.0, success=True, first_success_step=60),
        ]
    )
    summary = recorder.summary()
    assert summary.episodes == 3
    assert summary.successes == 2
    assert summary.success_rate == pytest.approx(2 / 3)
    assert summary.mean_return == pytest.approx(2.0)
    assert summary.mean_steps == pytest.approx(200.0)
    assert summary.mean_steps_to_success == pytest.approx(50.0), "only successful episodes count"
    assert (summary.min_steps, summary.max_steps) == (100, 300)
    assert "66.7%" in summary.format_line()


def test_summary_skips_steps_to_success_when_nothing_succeeded():
    recorder = MetricsRecorder()
    recorder.add(EpisodeRecord(env_id=0, episode=1, steps=50, total_return=0.0, success=False))
    summary = recorder.summary()
    assert summary.mean_steps_to_success is None
    assert "n/a" in summary.format_line()


def test_summary_is_json_serializable():
    recorder = MetricsRecorder()
    recorder.add(EpisodeRecord(env_id=0, episode=1, steps=1, total_return=0.5, success=True, first_success_step=1))
    assert json.loads(json.dumps(recorder.summary().to_json_dict()))["successes"] == 1


def test_run_root_is_created_on_demand(tmp_path):
    nested = tmp_path / "a" / "b" / "runs"
    run = RunDir(nested, _info())
    try:
        assert run.path.is_dir()
        assert Path(run.path).exists()
    finally:
        run.close()
