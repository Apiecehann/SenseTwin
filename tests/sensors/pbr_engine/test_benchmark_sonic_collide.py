"""Streaming Sonic Collide benchmark acceptance and report regressions."""
import hashlib
import json

import numpy as np
import pytest

from scripts import benchmark_sonic_collide as benchmark
from scripts.benchmark_sonic_collide_artifacts import (
    artifact_bindings, bindings_valid, iter_chunks, iter_records, sha256_file,
)
from scripts.benchmark_sonic_collide_checks import (
    acceptance, audit_events, bounded_result, cache_checks, funded,
)
from scripts.benchmark_sonic_collide_metrics import PCMMetrics
from scripts.benchmark_sonic_collide_render import (
    REPO_ROOT, native_library_path, streaming_renderer,
)


def _result():
    channels = [{"peak_dbfs": -44.0}, {"peak_dbfs": -43.0}]
    return {"wav": {"peak_dbfs": -43.0, "samples": 48000,
                    "per_channel": channels, "sha256": ["left", "right"],
                    "channel_correlation": .5},
            "repeat_pcm_sha256": ["left", "right"],
            "events_summary": {"impact": 1, "push_onset": 1,
                "motion_unknown": 0, "errors": [], "source_energy_j": 1.0},
            "metrics": {"sample_count": 48000, "pcm_sha256": "digest",
                "active_friction_samples": 100,
                "active_friction_rms_dbfs": -60.,
                "active_friction_window_count": 4,
                "active_friction_contiguous_runs": 1,
                "device_count": 1, "fallback_count": 0,
                "active_friction_peak_dbfs": -44.,
                "friction_silence_ratio": .1,
                "energy_balance_residual_j": 0., "radiated_energy_j": 1.,
                "push_onset_count": 1, "event_count": 2,
                "motion_unknown_count": 0,
                "captured_work_j": 1., "allowance_work_j": 2.,
                "impact_direct": {"owner": {
                    "modal_radiated_j": .04, "modal_reserved_j": .04,
                    "direct_radiated_j": .06, "event_energy_j": 1.,
                    "impact_cap_j": 1.,
                    "events": [{"energy_j": 1.}]}},
                "window_count": 20, "state_checksum": "stable"},
            "bindings": {"valid": True}, "bounded": {"passed": True},
            "telemetry": [{"kind": "cache", "entries": 2, "bytes": 128}]}


def test_acceptance_v5_passes_complete_streaming_evidence():
    evidence = _result()
    evidence["wav"].update(peak_dbfs=-35.8, per_channel=[
        {"peak_dbfs": -36.3}, {"peak_dbfs": -35.8}])
    evidence["metrics"].update(active_friction_rms_dbfs=-36.5,
                               active_friction_peak_dbfs=-35.8)
    result = acceptance(evidence)
    assert result["passed"], result["checks"]
    assert result["funding_state"] == "funded"
    assert result["informational"]["active_friction_rms_dbfs"] == -36.5


@pytest.mark.parametrize("required,allowance,expected", [
    (True, 0., "unfunded"), (True, -1., "unfunded"),
    (False, 0., "not-applicable"), (True, 1., "unfunded")])
def test_funding_is_three_state_and_never_vacuous(required, allowance,
                                                  expected):
    energy = {"allowance_work_j": allowance}
    assert funded(energy, required) == expected


def test_negative_utilization_and_missing_working_set_fail_closed():
    energy = {"captured_work_j": -0.1, "allowance_work_j": 1.}
    assert funded(energy, True) == "unfunded"
    short = {"peak_rss_bytes": 100, "warmup_complete": True}
    long = {"peak_rss_bytes": 200, "warmup_complete": True}
    assert not bounded_result(short, long, [None, None], 0)["passed"]


def test_zero_friction_fails_required_friction_task():
    result = _result()
    result["metrics"]["active_friction_samples"] = 0
    report = acceptance(result)
    assert not report["passed"]
    assert not report["checks"]["friction_present"]


def test_channel_motion_binding_and_continuity_fail_closed():
    result = _result()
    result["wav"]["per_channel"].pop()
    assert not acceptance(result)["checks"]["pcm_peak_valid"]
    result = _result()
    result["events_summary"]["errors"] = ["impact motion evidence"]
    assert not acceptance(result)["checks"]["event_evidence_valid"]
    result = _result()
    result["bindings"]["valid"] = False
    assert not acceptance(result)["checks"]["artifact_binding"]
    result = _result()
    result["wav"]["samples"] += 1
    assert not acceptance(result)["checks"]["pcm_continuity"]


def test_push_only_contact_is_not_an_impact():
    event = {"kind": "impact", "time_s": .1, "port_a": "a", "port_b": "b",
             "closing_speed_m_s": 0., "motion_first": False,
             "push_only": True}
    audit = audit_events([event], 1., {"a", "b"})
    assert "push classified as impact" in audit["errors"]
    push = {**event, "kind": "push_onset"}
    audit = audit_events([push], 1., {"a", "b"})
    assert audit["push_onset"] == 1 and audit["impact"] == 0


def test_events_require_ports_motion_and_clip_window():
    event = {"kind": "impact", "time_s": 2., "port_a": "missing",
             "port_b": "b", "closing_speed_m_s": .2,
             "motion_evidence": {"pre_speed": .1, "post_speed": .2}}
    audit = audit_events([event], 1., {"a", "b"})
    assert audit["errors"].count("event port") == 1
    assert "event outside clip" in audit["errors"]


def test_pcm_blocks_are_order_continuous_and_channel_independent():
    pcm = np.zeros((2, 2400), dtype=np.float32)
    pcm[0, :1200] = .5
    pcm[1, 1200:] = .25
    first = PCMMetrics(2, duration_s=.05)
    second = PCMMetrics(2, duration_s=.05)
    first.add(pcm)
    second.add(pcm[:, :777])
    second.add(pcm[:, 777:])
    a, b = first.finish(), second.finish()
    assert a == b
    assert a["sha256"][0] != a["sha256"][1]
    assert a["per_channel"][0]["peak"] == .5
    assert a["per_channel"][1]["peak"] == .25


def test_pcm_gated_metrics_use_incremental_active_energy_and_count():
    pcm = np.zeros((2, 3000))
    pcm[0, :1200] = .5
    pcm[0, 2400:] = .25
    pcm[1, 1200:2400] = .5
    metrics = PCMMetrics(2, duration_s=.0625)
    metrics.add(pcm)
    report = metrics.finish()
    first, second = report["per_channel"]
    assert first["full_rms"] == pytest.approx(
        np.sqrt((1200 * .5 ** 2 + 600 * .25 ** 2) / 3000))
    assert first["gated_rms_dbfs"] == pytest.approx(
        20 * np.log10(np.sqrt((1200 * .5 ** 2 + 600 * .25 ** 2) / 1800)))
    assert first["gated_fraction"] == pytest.approx(.6)
    assert first["zero_fraction"] == pytest.approx(.4)
    assert second["full_rms"] == pytest.approx(.5 / np.sqrt(2.5))
    assert report["gated"]["rms_dbfs"] == pytest.approx(
        20 * np.log10(np.sqrt((2 * 1200 * .5 ** 2 + 600 * .25 ** 2) / 3000)))
    assert all("window_rms_dbfs" not in channel for channel in report[
        "per_channel"])


def test_silent_pcm_has_finite_zero_fraction_and_no_active_rms():
    metrics = PCMMetrics(2, duration_s=.05)
    metrics.add(np.zeros((2, 2400)))
    report = metrics.finish()
    assert report["samples"] == 2400
    assert report["gated"]["rms_dbfs"] == -np.inf
    assert all(channel["full_rms"] == 0. for channel in report["per_channel"])
    assert all(channel["zero_fraction"] == 1. for channel in report[
        "per_channel"])


def test_pcm_rejects_nonfinite_and_overrun():
    metrics = PCMMetrics(2, duration_s=.025)
    with pytest.raises(ValueError):
        metrics.add(np.full((2, 1200), np.nan))
    with pytest.raises(ValueError):
        metrics.add(np.zeros((2, 1201)))


def test_working_set_and_processing_bytes_are_length_independent():
    short = {"peak_rss_bytes": 100, "warmup_complete": True}
    long = {"peak_rss_bytes": 100, "warmup_complete": True}
    assert bounded_result(short, long, [4096, 4096], 1024)["passed"]
    assert not bounded_result(short, long, [4096, 4096 + 65 * 1024 * 1024],
                              1024)["passed"]
    assert not bounded_result(short, long, [4096, 4096], 65 * 1024 * 1024)[
        "passed"]
    assert not bounded_result({**short, "warmup_complete": False}, long,
                              [4096, 4096], 1024)["passed"]


def test_telemetry_chunk_hash_and_sequence_are_verified(tmp_path):
    chunk = tmp_path / "chunk.jsonl"
    chunk.write_text('{"kind": "diagnostic"}\n', encoding="utf-8")
    metadata = sha256_file(chunk)
    manifest = {"chunks": [{**metadata, "path": chunk.name}]}
    assert list(iter_chunks(tmp_path, manifest)) == [{"kind": "diagnostic"}]
    manifest["chunks"][0]["sha256"] = "altered"
    with pytest.raises(ValueError, match="hash mismatch"):
        list(iter_chunks(tmp_path, manifest))


def test_cache_audit_remembers_transient_limit_violation():
    records = [{"kind": "cache", "scope": "pair", "entries": 17, "bytes": 1},
               {"kind": "cache", "scope": "pair", "entries": 1, "bytes": 1}]
    checks = cache_checks(records)
    assert not checks["pair_entries_ok"]
    assert checks["entries_ok"] and checks["bytes_ok"]


def test_missing_cache_evidence_fails_closed():
    result = _result()
    result.pop("telemetry")
    assert not acceptance(result)["checks"]["cache_evidence"]


def test_nested_v5_event_and_friction_telemetry_are_audited():
    event = {"kind": "event", "name": "automatic_contact.event",
             "time_s": .1, "payload": {"kind": "impact", "event": {
                 "time_s": .1, "v_impact_m_s": .2, "contact": {
                     "port_a": "a", "port_b": "b"}},
                 "telemetry": {"specimen": {
                     "source": "velocity", "max_delta_v_m_s": .2,
                     "max_delta_omega_rad_s": 0.0}}}}
    friction = {"kind": "event", "name": "automatic_contact.friction_chunk",
                "payload": {"rows": [{"start_s": 0., "end_s": .5,
                                      "power_w": 2.}]}}
    audit = audit_events([event, friction], 1., {"a", "b"})
    assert audit["impact"] == 1 and not audit["errors"]
    assert audit["source_energy_j"] == 1.


def test_event_error_history_is_bounded_but_count_is_complete():
    event = {"kind": "impact", "time_s": 2., "port_a": "a", "port_b": "b"}
    audit = audit_events([event] * 100, 1., {"a", "b"})
    assert audit["error_count"] == 400
    assert len(audit["errors"]) == 32


def test_spool_manifest_is_streamed_and_sequence_checked(tmp_path):
    chunk = tmp_path / "chunk-00000000.jsonl"
    chunk.write_text('{"seq":0,"kind":"diagnostic"}\n'
                     '{"seq":1,"kind":"diagnostic"}\n', encoding="utf-8")
    metadata = sha256_file(chunk)
    header = {"complete": True, "chunk_count": 1}
    row = {**metadata, "path": chunk.name, "chunk": 0}
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(header) + "\n" + json.dumps(row) + "\n",
                        encoding="utf-8")
    assert len(list(iter_records(tmp_path))) == 2
    chunk.write_text('{"seq":1,"kind":"diagnostic"}\n'
                     '{"seq":0,"kind":"diagnostic"}\n', encoding="utf-8")
    row = {**sha256_file(chunk), "path": chunk.name, "chunk": 0}
    manifest.write_text(json.dumps(header) + "\n" + json.dumps(row) + "\n",
                        encoding="utf-8")
    with pytest.raises(ValueError, match="sequence"):
        list(iter_records(tmp_path))


def test_native_library_requires_current_release_file(tmp_path):
    path = tmp_path / "build/native/Release/pbr_principled.dll"
    with pytest.raises(FileNotFoundError):
        native_library_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"library")
    assert native_library_path(tmp_path) == path


def test_streaming_renderer_uses_repository_native_library(tmp_path,
                                                          monkeypatch):
    from sensetwin.sensors.audio import pbr_engine

    paths = []

    class Renderer:
        def __init__(self, library, path):
            paths.append(path)

    monkeypatch.setattr(pbr_engine, "PBRPhysicalRenderer", Renderer)
    monkeypatch.setattr(pbr_engine, "PBRAcousticLibrary", lambda: object())
    streaming_renderer(tmp_path)
    assert paths == [native_library_path(REPO_ROOT)]


def test_bindings_join_observation_policy_code_and_render(tmp_path):
    paths = []
    for name in ("audio_observation.npz", "automatic_contacts.npz", "a.wav"):
        path = tmp_path / name
        path.write_bytes(name.encode())
        paths.append(path)
    apply = {"policy_hash": "p", "code_hash": "c", "input_hash": "i",
             "apply_hash": "a"}
    bindings = artifact_bindings(tmp_path, paths[2], apply,
                                 {"apply_hash": "a"})
    expected = {key: value["sha256"] if isinstance(value, dict) else value
                for key, value in bindings.items()}
    assert bindings_valid(bindings, expected)
    expected["code"] = "changed"
    assert not bindings_valid(bindings, expected)
