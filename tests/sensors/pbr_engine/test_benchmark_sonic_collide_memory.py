"""Direction contracts for short-versus-long apply memory evidence."""
import json

import pytest

from scripts.benchmark_sonic_collide_checks import ALLOCATOR_NOISE_BYTES
from scripts.benchmark_sonic_collide_render import bounded_evidence


def _write_long_report(path, peak, working):
    metrics = {"apply_peak_rss_bytes": peak,
               "apply_working_set_bytes": working,
               "working_set_bytes": working, "warmup_complete": True}
    report = {"resources": {"peak_rss_bytes": peak,
                            "working_set_bytes": working,
                            "warmup_complete": True},
              "result": {"metrics": metrics}}
    path.write_text(json.dumps(report), encoding="utf-8")


def _short_metrics(peak, working):
    return {"apply_peak_rss_bytes": peak,
            "apply_working_set_bytes": working,
            "working_set_bytes": working, "warmup_complete": True}


@pytest.mark.parametrize("growth, expected", [
    (ALLOCATOR_NOISE_BYTES + 1, False),
    (ALLOCATOR_NOISE_BYTES, True),
])
def test_bounded_evidence_checks_long_growth_against_short(
        tmp_path, growth, expected):
    mib = 1024 * 1024
    short_peak = 100 * mib
    long_peak = short_peak + growth
    report = tmp_path / "long.json"
    _write_long_report(report, long_peak, 4096)

    result = bounded_evidence(
        {"peak_rss_bytes": short_peak}, report,
        _short_metrics(short_peak, 4096), 0)

    assert result["passed"] is expected
    assert result["peak_rss_ok"] is expected


def test_bounded_evidence_reports_short_and_long_sources(tmp_path):
    mib = 1024 * 1024
    short_peak, short_working = 100 * mib, 90 * mib
    long_peak, long_working = 150 * mib, 140 * mib
    report = tmp_path / "long.json"
    _write_long_report(report, long_peak, long_working)

    result = bounded_evidence(
        {"peak_rss_bytes": short_peak}, report,
        _short_metrics(short_peak, short_working), 0)

    assert result["passed"]
    assert result["apply_peak_rss_bytes"] == {
        "short": short_peak, "long": long_peak}
    assert result["apply_working_set_bytes"] == {
        "short": short_working, "long": long_working}
    assert result["processing_bytes"] == [long_working, short_working]
    assert result["short_peak_rss_bytes"] == short_peak
    assert result["long_peak_rss_bytes"] == long_peak
    assert result["short_apply_peak_rss_bytes"] == short_peak
    assert result["short_apply_working_set_bytes"] == short_working
    assert result["long_apply_working_set_bytes"] == long_working
    assert result["long_apply_source"] == "apply_boundary_metrics"
