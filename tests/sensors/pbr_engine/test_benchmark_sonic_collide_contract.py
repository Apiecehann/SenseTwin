"""Focused acceptance contracts for Sonic Collide benchmark evidence."""
import json

import numpy as np
import pytest

from scripts.benchmark_sonic_collide_levels import (
    CHANNEL_CORRELATION_LIMIT, channel_peaks_valid, channels_independent,
)
from scripts.benchmark_sonic_collide_checks import (
    ALLOCATOR_NOISE_BYTES, acceptance, allowance_utilization, bounded_result,
    cache_checks, cache_manifest, funded,
)
from scripts.benchmark_sonic_collide_metrics import PCMMetrics
from scripts.benchmark_sonic_collide_render import bounded_evidence


def _event_result(impact, push, event_count):
    return {"events_summary": {"impact": impact, "push_onset": push,
        "motion_unknown": 0, "errors": [], "source_energy_j": 1.0},
        "metrics": {"event_count": event_count, "push_onset_count": push,
                    "motion_unknown_count": 0}}


def test_event_count_partitions_impacts_and_push_onsets():
    report = acceptance(_event_result(3, 1, 4))
    assert report["checks"]["events_present"]
    assert report["checks"]["push_onset_only"]
    mismatched = acceptance(_event_result(3, 1, 3))
    assert not mismatched["checks"]["push_onset_only"]
    push_only = acceptance(_event_result(0, 4, 4))
    assert not push_only["checks"]["events_present"]


def _cache_metrics():
    return {"cache_entries": 32, "cache_bytes": 52 * 1024 * 1024,
        "pair_plans": 5, "facet_plans": 24,
        "cache_limit_bytes": 128 * 1024 * 1024,
        "pair_plan_limit": 16, "facet_plan_limit": 64,
        "cache_entry_limit": 88, "cache_budget_count": 2,
        "cache_total_limit_bytes": 128 * 1024 * 1024}


def test_cache_manifest_uses_render_metrics_without_telemetry_observation():
    metrics = _cache_metrics()
    manifest = cache_manifest({"metrics": metrics})
    assert manifest == metrics
    result = {"cache_metrics": manifest, "cache_checks": cache_checks([])}
    assert acceptance(result)["checks"]["cache_evidence"]
    manifest["cache_bytes"] = manifest["cache_total_limit_bytes"] + 1
    assert not acceptance(result)["checks"]["cache_evidence"]


def test_cache_evidence_uses_declared_effective_plan_limits():
    metrics = _cache_metrics()
    metrics["facet_plan_limit"] = 16
    metrics["facet_plans"] = 5
    result = {"cache_metrics": metrics, "cache_checks": cache_checks([])}
    assert acceptance(result)["checks"]["cache_evidence"]
    metrics["facet_plans"] = 17
    assert not acceptance(result)["checks"]["cache_evidence"]


def test_funding_uses_captured_work_not_stale_utilization():
    energy = {"captured_work_j": .14824327240124907,
              "allowance_work_j": .14824327240125756,
              "allowance_utilization": {"available": True, "ratio": 0.0}}
    utilization = allowance_utilization(energy)
    assert utilization["available"]
    assert utilization["ratio"] == pytest.approx(1.0)
    assert funded(energy, True) == "funded"
    energy["captured_work_j"] = energy["allowance_work_j"] + 1.0
    assert funded(energy, True) == "unfunded"


def test_zero_allowance_keeps_three_state_funding_semantics():
    energy = {"captured_work_j": 0.0, "allowance_work_j": 0.0}
    assert funded(energy, True) == "unfunded"
    assert funded(energy, False) == "not-applicable"
    assert allowance_utilization(energy) == {"available": False,
        "ratio": None, "reason": "zero_friction_allowance"}


def test_missing_captured_work_fails_closed():
    energy = {"allowance_work_j": 1.0}
    assert funded(energy, True) == "unfunded"
    assert allowance_utilization(energy)["available"] is False


def _memory_result(short_peak, long_peak, short_work, long_work,
                   cache_bytes=0, cache_limit=64 * 1024 * 1024):
    mib = 1024 * 1024
    short = {"peak_rss_bytes": short_peak * mib, "warmup_complete": True}
    long = {"peak_rss_bytes": long_peak * mib, "warmup_complete": True}
    return bounded_result(short, long, [short_work * mib, long_work * mib],
                          cache_bytes, cache_limit)


def test_bounded_memory_allows_only_fixed_allocator_noise():
    result = _memory_result(100, 164, 90, 150)
    assert result["passed"]
    assert result["allocator_noise_bytes"] == ALLOCATOR_NOISE_BYTES
    assert not _memory_result(100, 164, 90, 150, cache_bytes=1,
        cache_limit=0)["passed"]


def test_bounded_memory_rejects_episode_growth_beyond_fixed_tolerance():
    grew = _memory_result(100, 164, 90, 150)
    assert grew["peak_rss_ok"]
    long_peak = 100 * 1024 * 1024 + ALLOCATOR_NOISE_BYTES + 1
    short = {"peak_rss_bytes": 100 * 1024 * 1024, "warmup_complete": True}
    long = {"peak_rss_bytes": long_peak, "warmup_complete": True}
    assert not bounded_result(short, long, [1, 1], 0)["peak_rss_ok"]


def test_bounded_working_set_must_stay_below_peak_rss():
    short_peak = 200 * 1024 * 1024
    long_peak = 200 * 1024 * 1024
    short = {"peak_rss_bytes": short_peak, "warmup_complete": True}
    long = {"peak_rss_bytes": long_peak, "warmup_complete": True}
    values = [100 * 1024 * 1024, 164 * 1024 * 1024]
    assert bounded_result(short, long, values, 0)["passed"]
    values[1] += ALLOCATOR_NOISE_BYTES + 1
    assert not bounded_result(short, long, values, 0)["working_set_ok"]


def test_bounded_working_sets_use_their_own_stage_peak():
    short = {"peak_rss_bytes": 100, "warmup_complete": True}
    long = {"peak_rss_bytes": 200, "warmup_complete": True}
    assert bounded_result(short, long, [200, 100], 0)["working_set_ok"]
    excess = ALLOCATOR_NOISE_BYTES + 1
    assert not bounded_result(short, long, [200 + excess, 100], 0)[
        "working_set_ok"]
    assert not bounded_result(short, long, [200, 100 + excess], 0)[
        "working_set_ok"]


def test_bounded_processing_growth_is_rejected_beyond_fixed_tolerance():
    short_peak = 300 * 1024 * 1024
    short = {"peak_rss_bytes": short_peak, "warmup_complete": True}
    long = {"peak_rss_bytes": short_peak, "warmup_complete": True}
    values = [100 * 1024 * 1024, 164 * 1024 * 1024]
    assert bounded_result(short, long, values, 0)["processing_ok"]
    values[1] += 1
    assert not bounded_result(short, long, values, 0)["processing_ok"]


def test_bounded_evidence_propagates_reference_metric_warmup(tmp_path):
    report = tmp_path / "reference.json"
    report.write_text(json.dumps({"resources": {
        "peak_rss_bytes": 100 * 1024 * 1024}, "result": {"metrics": {
            "working_set_bytes": 4096, "warmup_complete": True}}}),
        encoding="utf-8")
    result = bounded_evidence({"peak_rss_bytes": 100 * 1024 * 1024},
        report, {"working_set_bytes": 4096, "warmup_complete": True}, 0)
    assert result["warmup_complete"]
    assert result["passed"]


def _write_apply_report(path, peak, working, *, render=None):
    metrics = {"working_set_bytes": working, "warmup_complete": True}
    if render is None:
        metrics.update(apply_peak_rss_bytes=peak,
                       apply_working_set_bytes=working)
    report = {"resources": {"peak_rss_bytes": peak,
                            "warmup_complete": True},
              "result": {"metrics": metrics}}
    if render is not None:
        report["render"] = render
    path.write_text(json.dumps(report), encoding="utf-8")


def test_bounded_evidence_compares_apply_stage_not_render_working_set(
        tmp_path):
    mib = 1024 * 1024
    report = tmp_path / "long.json"
    _write_apply_report(report, 100 * mib, 90 * mib)
    metrics = {"apply_peak_rss_bytes": 100 * mib,
               "apply_working_set_bytes": 90 * mib,
               "working_set_bytes": 900 * mib, "warmup_complete": True}
    rendered = {"render_peak_rss_bytes": 1000 * mib,
                "render_working_set_bytes": 900 * mib}
    result = bounded_evidence({"peak_rss_bytes": 1000 * mib}, report,
                              metrics, 0, render_metrics=rendered)
    assert result["passed"], result
    assert result["comparison_stage"] == "apply"
    assert result["processing_bytes"] == [90 * mib, 90 * mib]
    assert result["render"]["working_set_bytes"] == 900 * mib


def test_bounded_evidence_legacy_apply_only_fallback_is_explicit(tmp_path):
    report = tmp_path / "legacy.json"
    _write_apply_report(report, 100, 90, render=False)
    metrics = {"apply_peak_rss_bytes": 100, "apply_working_set_bytes": 90,
               "working_set_bytes": 900, "warmup_complete": True}
    result = bounded_evidence({"peak_rss_bytes": 900}, report, metrics, 0,
                              render_metrics={"working_set_bytes": 900})
    assert result["passed"]
    assert result["long_apply_source"] == "legacy_apply_only_report"


def test_bounded_evidence_rejects_cross_stage_legacy_fallback(tmp_path):
    report = tmp_path / "legacy-render.json"
    _write_apply_report(report, 100, 900, render=True)
    metrics = {"apply_peak_rss_bytes": 100, "apply_working_set_bytes": 90,
               "working_set_bytes": 900, "warmup_complete": True}
    result = bounded_evidence({"peak_rss_bytes": 900}, report, metrics, 0,
                              render_metrics={"working_set_bytes": 900})
    assert not result["passed"]
    assert result["long_apply_source"] == "unavailable_full_render_report"
    metrics.pop("apply_peak_rss_bytes")
    metrics.pop("apply_working_set_bytes")
    result = bounded_evidence({"peak_rss_bytes": 900}, report, metrics, 0,
                              render_metrics={"working_set_bytes": 900})
    assert not result["passed"]


def _pcm_result(reference=None, repeat=None):
    return {"wav": {"sha256": ["left", "right"]},
            "reference_pcm_sha256": reference, "repeat_pcm_sha256": repeat}


def test_pcm_determinism_accepts_exact_long_report_reference():
    result = _pcm_result(reference=["left", "right"])
    assert acceptance(result)["checks"]["pcm_determinism"]
    result = _pcm_result(reference=["left", "RIGHT"],
                         repeat=["left", "right"])
    assert not acceptance(result)["checks"]["pcm_determinism"]


def test_pcm_determinism_rejects_repeat_mismatch_with_matching_reference():
    result = _pcm_result(reference=["left", "right"],
                         repeat=["left", "different"])
    assert not acceptance(result)["checks"]["pcm_determinism"]


def test_pcm_determinism_checks_canonical_fields_and_legacy_aliases():
    result = _pcm_result(repeat=["left", "right"])
    result.update(per_channel_sha256=["left", "right"],
                  repeat_run_sha256=["left", "right"])
    assert acceptance(result)["checks"]["pcm_determinism"]
    result["repeat_run_sha256"] = ["left", "different"]
    assert not acceptance(result)["checks"]["pcm_determinism"]
    result["repeat_run_sha256"] = ["left", "right"]
    result["per_channel_sha256"] = ["different", "right"]
    assert not acceptance(result)["checks"]["pcm_determinism"]


def test_pcm_determinism_requires_repeat_only_without_reference():
    assert acceptance(_pcm_result(repeat=["left", "right"]))["checks"][
        "pcm_determinism"]
    assert not acceptance(_pcm_result(repeat=["left", "different"]))["checks"][
        "pcm_determinism"]
    assert not acceptance(_pcm_result())["checks"]["pcm_determinism"]


def test_provisional_peak_levels_are_informational_not_independence():
    wav = {"sha256": ["left", "right"], "channel_correlation": .5,
           "peak_dbfs": -35.5,
           "per_channel": [{"peak_dbfs": -36.0}, {"peak_dbfs": -35.5}]}
    assert channel_peaks_valid(wav["per_channel"])
    assert channels_independent(wav)
    report = acceptance({"wav": wav})
    assert report["checks"]["pcm_peak_valid"]
    assert report["checks"]["channels_independent"]
    assert report["informational"]["peak_dbfs"] == -35.5
    assert report["informational"]["per_channel_peak_dbfs"] == [-36.0, -35.5]


def test_friction_levels_are_informational_not_acceptance_gates():
    result = _event_result(1, 0, 1)
    result["metrics"].update({"active_friction_rms_dbfs": -36.0,
                              "active_friction_peak_dbfs": -35.0})
    report = acceptance(result)
    assert "active_friction_rms" not in report["checks"]
    assert "active_friction_peak" not in report["checks"]
    assert report["informational"]["active_friction_rms_dbfs"] == -36.0
    assert report["informational"]["active_friction_peak_dbfs"] == -35.0


@pytest.mark.parametrize("peak", [0.0, 1.0, float("nan"), float("inf")])
def test_nonfinite_or_clipped_pcm_peaks_fail_closed(peak):
    wav = {"sha256": ["left", "right"], "channel_correlation": .5,
           "peak_dbfs": peak, "per_channel": [
               {"peak_dbfs": peak}, {"peak_dbfs": -40.0}]}
    assert not acceptance({"wav": wav})["checks"]["pcm_peak_valid"]


def test_channel_independence_rejects_duplicate_and_near_duplicate_pcm():
    wav = {"sha256": ["same", "same"], "channel_correlation": .5}
    assert not channels_independent(wav)
    wav = {"sha256": ["left", "right"],
           "channel_correlation": CHANNEL_CORRELATION_LIMIT}
    assert not channels_independent(wav)
    wav["channel_correlation"] = -1.0
    assert not channels_independent(wav)
    wav["channel_correlation"] = -CHANNEL_CORRELATION_LIMIT + 1.e-6
    assert channels_independent(wav)


@pytest.mark.parametrize("wav,expected", [
    ({"sha256": ["left", "right"],
      "channel_correlation": np.float64(.5)}, True),
    ({"sha256": ["left", "right"],
      "channel_correlation": np.float64(CHANNEL_CORRELATION_LIMIT)}, False),
    ({"sha256": ["same", "same"],
      "channel_correlation": np.float64(.5)}, False)])
def test_channel_independence_returns_python_bool(wav, expected):
    result = channels_independent(wav)
    assert result is expected
    assert type(result) is bool
    encoded = json.dumps({"channels_independent": result})
    assert json.loads(encoded)["channels_independent"] is expected


def test_channel_independence_fails_closed_without_correlation():
    assert not channels_independent({"sha256": ["left", "right"]})
    assert not channels_independent({"sha256": ["left", "right"],
                                     "channel_correlation": float("nan")})


def test_pcm_correlation_is_streaming_and_block_invariant():
    positions = np.arange(2400, dtype=np.float64)
    pcm = np.vstack((np.sin(positions / 17.0),
                     .5 * np.cos(positions / 17.0)))
    first = PCMMetrics(2, duration_s=.05)
    second = PCMMetrics(2, duration_s=.05)
    first.add(pcm)
    second.add(pcm[:, :777])
    second.add(pcm[:, 777:])
    a, b = first.finish(), second.finish()
    expected = np.corrcoef(pcm)[0, 1]
    assert a["channel_correlation"] == pytest.approx(expected)
    assert a == b


@pytest.mark.parametrize("scale", [1.0, -1.0, .25])
def test_pcm_correlation_detects_identical_inverted_and_scaled_channels(scale):
    positions = np.arange(2400, dtype=np.float64)
    left = np.sin(positions / 17.0)
    metrics = PCMMetrics(2, duration_s=.05)
    metrics.add(np.vstack((left, scale * left)))
    report = metrics.finish()
    assert report["channel_correlation"] == pytest.approx(np.sign(scale))
    assert not channels_independent(report)
