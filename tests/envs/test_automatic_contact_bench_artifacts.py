"""Bench collection and preview automatic-contact sidecar seams."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from sensetwin.envs.sim2real_bench import collector_runtime, harness_run


def _env(enabled):
    return SimpleNamespace(
        cfg=SimpleNamespace(sensors=SimpleNamespace(
            automatic_contacts=object() if enabled else None)),
        reset=lambda **kwargs: None,
        enable_contact_audio=lambda: None,
        drain_contact_work=lambda: [],
        settle=lambda steps, render=False: None,
        context=lambda index: SimpleNamespace(custom_events=[]),
        save_automatic_contacts=lambda path: path,
    )


def test_collection_sidecar_without_cfg_is_noop(tmp_path):
    collector_runtime._save_automatic_contacts(
        SimpleNamespace(), tmp_path, 0)


def test_preview_sidecar_without_cfg_is_noop(tmp_path):
    harness_run._save_automatic_contacts(SimpleNamespace(), tmp_path)


def test_collection_saves_successful_episode_sidecar(monkeypatch, tmp_path):
    saved = []
    env = _env(True)
    env.save_automatic_contacts = saved.append
    result = {"success": True}
    monkeypatch.setattr(collector_runtime, "_run_attempt",
                        lambda *args, **kwargs: result)
    monkeypatch.setattr(collector_runtime, "attempt_summary",
                        lambda *args, **kwargs: {})
    monkeypatch.setattr(collector_runtime, "print_attempt",
                        lambda *args, **kwargs: None)
    recorded = []
    monkeypatch.setattr(collector_runtime, "_record_result",
                        lambda *args, **kwargs: recorded.append(args))
    driver_dir = tmp_path / "driver"
    collected, attempts, _ = collector_runtime.run_collection_variant(
        env, SimpleNamespace(), need=1, episode_offset=2, variant_id=1,
        base_seed=3, max_attempts_per_ep=1, out_dir=tmp_path,
        driver_dir=driver_dir, writer=object(), headless=True,
        pc_points=1, tactile_type="none", record_tactile=False)
    assert (collected, attempts) == (1, 1)
    assert saved == [driver_dir / "ep_0002_automatic_contacts.npz"]
    assert len(recorded) == 1


@pytest.mark.parametrize("enabled", [True, False])
def test_collection_does_not_save_failed_or_disabled_episodes(
        monkeypatch, tmp_path, enabled):
    saved = []
    env = _env(enabled)
    env.save_automatic_contacts = saved.append
    monkeypatch.setattr(collector_runtime, "_run_attempt", lambda *a, **kw: {
        "success": False})
    monkeypatch.setattr(collector_runtime, "attempt_summary",
                        lambda *args, **kwargs: {})
    monkeypatch.setattr(collector_runtime, "print_attempt",
                        lambda *args, **kwargs: None)
    collector_runtime.run_collection_variant(
        env, SimpleNamespace(), need=1, variant_id=1, base_seed=0,
        max_attempts_per_ep=1, out_dir=tmp_path, driver_dir=tmp_path,
        writer=object(), headless=True, pc_points=1, tactile_type="none",
        record_tactile=False)
    assert saved == []


@pytest.mark.parametrize("enabled", [True, False])
def test_preview_finish_saves_sidecar_when_enabled(
        monkeypatch, tmp_path, enabled):
    saved = []
    env = _env(enabled)
    env.save_automatic_contacts = saved.append
    finished = []
    state = SimpleNamespace(
        times=[], writer=None, finish=lambda *a: finished.append(a),
    )
    audit = SimpleNamespace(finish=lambda success, metrics: success)
    monkeypatch.setattr(harness_run, "EpisodeAudit", lambda ctx: audit)
    monkeypatch.setattr(harness_run, "PreviewState", lambda **kw: state)
    monkeypatch.setattr(harness_run, "total_steps", lambda *args: 0)
    monkeypatch.setattr(harness_run, "make_writer", lambda *args: None)
    monkeypatch.setattr(harness_run, "entity_positions", lambda env: {})
    monkeypatch.setattr(harness_run, "make_sensed_specs", lambda *args: {})
    monkeypatch.setattr(harness_run, "outcome", lambda *args: (True, {}))
    result = harness_run.execute_preview(
        env, SimpleNamespace(controller_factory=lambda ctx: None),
        output=tmp_path, headless=True, seed=1, tactile_type="none",
        observer=None, layout=None, max_steps=0)
    assert result["success"]
    assert len(finished) == 1
    expected = ([tmp_path / "automatic_contacts.npz"] if enabled else [])
    assert saved == expected
