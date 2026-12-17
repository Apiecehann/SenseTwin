"""Atomic WAV publication gates for the streaming Sonic Collide benchmark."""
from pathlib import Path
from types import SimpleNamespace

from scripts import benchmark_sonic_collide as benchmark


def _artifacts(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    for name in ("audio_observation.npz", "automatic_contacts.npz"):
        (artifacts / name).write_bytes(b"artifact")
    return artifacts


def _args(artifacts, tmp_path):
    return SimpleNamespace(
        artifacts=artifacts, out=tmp_path / "report.json", render=True,
        wav_out=tmp_path / "published.wav", long_report=None,
        verify_determinism=False, sample_interval=.1)


def test_failed_render_does_not_replace_existing_wav(tmp_path, monkeypatch):
    artifacts = _artifacts(tmp_path)
    args = _args(artifacts, tmp_path)
    args.wav_out.write_bytes(b"previous")
    monkeypatch.setattr(benchmark, "_execute_worker", lambda *values: (
        1., False, [], {"ok": False, "error": "render failed"}))
    report = benchmark.run_benchmark(args)
    assert not report["ok"]
    assert args.wav_out.read_bytes() == b"previous"


def test_successful_render_publishes_only_accepted_pcm(tmp_path, monkeypatch):
    args = _args(_artifacts(tmp_path), tmp_path)
    from scripts import benchmark_sonic_collide_render as render

    monkeypatch.setattr(render, "provenance_evidence", lambda: {
        stage: {"sha256": "source", "working_tree_hash": "tree",
                "files": {"build/native/Release/pbr_principled.dll": "dll"}}
        for stage in ("capture", "apply", "render", "acceptance")})

    def execute(*values):
        Path(values[2]).write_bytes(b"complete")
        return (1., False, [], {"ok": True, "result": _bind_v6(
            _accepted_result())})

    monkeypatch.setattr(benchmark, "_execute_worker", execute)
    report = benchmark.run_benchmark(args)
    assert report["schema"] == "sensetwin.sonic_collide_benchmark.v6"
    assert report["acceptance"]["passed"], report["acceptance"]["checks"]
    assert args.wav_out.read_bytes() == b"complete"


def test_report_time_dirty_code_mismatch_does_not_publish(tmp_path,
                                                         monkeypatch):
    from scripts import benchmark_sonic_collide_render as render

    args = _args(_artifacts(tmp_path), tmp_path)
    result = _bind_v6(_accepted_result())

    def execute(*values):
        Path(values[2]).write_bytes(b"complete")
        return (1., False, [], {"ok": True, "result": result})

    def changed():
        identity = {stage: {"sha256": "changed", "working_tree_hash": "tree",
            "files": {"build/native/Release/pbr_principled.dll": "dll"}}
            for stage in ("capture", "apply", "render", "acceptance")}
        return identity

    monkeypatch.setattr(benchmark, "_execute_worker", execute)
    monkeypatch.setattr(render, "provenance_evidence", changed)
    report = benchmark.run_benchmark(args)
    assert not report["acceptance"]["passed"]
    assert not args.wav_out.exists()


def test_successful_render_with_failed_acceptance_does_not_publish(
        tmp_path, monkeypatch):
    from scripts import benchmark_sonic_collide_render as render

    args = _args(_artifacts(tmp_path), tmp_path)
    result = _bind_v6(_accepted_result())
    result["wav"]["peak_dbfs"] = 0.0

    def execute(*values):
        Path(values[2]).write_bytes(b"diagnostic only")
        return (1., False, [], {"ok": True, "result": result})

    monkeypatch.setattr(benchmark, "_execute_worker", execute)
    monkeypatch.setattr(render, "provenance_evidence", lambda: {
        stage: {"sha256": "source", "working_tree_hash": "tree",
                "files": {"build/native/Release/pbr_principled.dll": "dll"}}
        for stage in ("capture", "apply", "render", "acceptance")})
    report = benchmark.run_benchmark(args)
    assert report["ok"] is True
    assert report["acceptance"]["passed"] is False
    assert not args.wav_out.exists()


def _accepted_result():
    return {
        "stages_s": {}, "wav": {"samples": 2, "sha256": ["a", "b"],
            "channel_correlation": .5,
            "peak_dbfs": -43., "per_channel": [
                {"peak_dbfs": -44.}, {"peak_dbfs": -43.}]},
        "events_summary": {"impact": 1, "push_onset": 0,
                           "source_energy_j": 1.},
        "metrics": {"sample_count": 2, "pcm_sha256": "a",
            "event_count": 1, "push_onset_count": 0,
            "motion_unknown_count": 0, "active_friction_samples": 1,
            "active_friction_window_count": 2,
            "active_friction_contiguous_runs": 1,
            "device_count": 0, "fallback_count": 0,
            "active_friction_rms_dbfs": -60.,
            "active_friction_peak_dbfs": -44.,
            "friction_silence_ratio": 0., "captured_work_j": .5,
            "allowance_work_j": 1.,
            "allowance_utilization": {"available": True, "ratio": .5},
            "energy_balance_residual_j": 0., "radiated_energy_j": 1.,
            "impact_direct": {"owner": {
                "modal_radiated_j": .04, "modal_reserved_j": .04,
                "direct_radiated_j": .06, "event_energy_j": 1.,
                "impact_cap_j": 1.,
                "events": [{"energy_j": 1.}]}},
            "window_count": 1, "state_checksum": "s"},
        "bindings": {"valid": True}, "bounded": {"passed": True},
        "cache_metrics": {"cache_entries": 0, "cache_bytes": 0,
            "pair_plans": 0, "facet_plans": 0,
            "cache_limit_bytes": 64 * 1024 * 1024,
            "pair_plan_limit": 16, "facet_plan_limit": 64,
            "cache_entry_limit": 80, "cache_budget_count": 1,
            "cache_total_limit_bytes": 64 * 1024 * 1024},
        "repeat_pcm_sha256": ["a", "b"]}


def _bind_v6(result):
    identity = {"sha256": "source", "working_tree_hash": "tree",
                "files": {"build/native/Release/pbr_principled.dll": "dll"}}
    result["provenance"] = {stage: identity for stage in (
        "capture", "apply", "render", "acceptance")}
    result["expected_provenance"] = result["provenance"]
    result["geometry_basis"] = "usd_collider_descriptors"
    result["metrics"].update({
        "input_work_j": 1., "radiated_energy_j": .4,
        "loss_energy_j": .3, "unradiated_energy_j": .3,
        "impact_clusters": {"count": 1, "allowance_j": 1.,
            "modal_work_j": .04, "direct_self_energy_j": .06,
            "total_work_j": .1, "max_utilization": .1, "cap_ok": True},
        "physical_pre_clip_peak": .2, "clipped_sample_fraction": 0.,
        "clipped_energy_fraction": 0.})
    result["wav"].update(peak=.2, causality={"event_start_s": .1,
        "pre_event_peak": 0., "response_latency_s": .001})
    return result
