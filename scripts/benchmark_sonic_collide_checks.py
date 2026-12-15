"""Scene acceptance for streaming Sonic Collide benchmark evidence."""
from __future__ import annotations

import math

from scripts.benchmark_sonic_collide_events import audit_events

PEAK_DBFS_RANGE = (-50.0, -38.0)
FRICTION_RMS_RANGE = (-65.0, -55.0)
MIB = 1024 * 1024
CACHE_FIELDS = ("cache_entries", "cache_bytes", "pair_plans", "facet_plans",
                "cache_limit_bytes", "pair_plan_limit", "facet_plan_limit",
                "cache_entry_limit", "cache_budget_count",
                "cache_total_limit_bytes")


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _in_range(value, limits):
    return _finite(value) and limits[0] <= value <= limits[1]


def funded(energy, friction_required):
    """Return funded, unfunded or not-applicable without vacuous truth."""
    allowance = energy.get("allowance_work_j",
                          energy.get("friction_work_allowance_j"))
    utilization = energy.get("allowance_utilization", {})
    if not friction_required:
        return "not-applicable"
    if not _positive(allowance) or not _available_ratio(utilization):
        return "unfunded"
    ratio = utilization["ratio"]
    return _funding_ratio(ratio)


def _funding_ratio(ratio):
    return "funded" if ratio <= 1.0 + 1e-12 else "unfunded"


def _positive(value):
    return _finite(value) and value > 0.0


def _available_ratio(utilization):
    ratio = utilization.get("ratio")
    return (utilization.get("available") is True and _finite(ratio)
            and ratio >= 0)


def cache_checks(records):
    result = {"entries_ok": True, "bytes_ok": True,
              "pair_entries_ok": True, "facet_entries_ok": True,
              "entries": 0, "bytes": 0, "observed": False}
    for record in records:
        if record.get("kind") == "cache":
            _audit_cache(record, result)
            _update_cache_max(record, result)
            result["observed"] = True
    return result


def _update_cache_max(record, result):
    for name in ("entries", "bytes"):
        value = record.get(name, 0)
        if _finite(value):
            result[name] = max(result[name], value)


def _audit_cache(record, result):
    entries, size = record.get("entries"), record.get("bytes")
    result["entries_ok"] &= _cache_count_ok(entries, 64)
    result["bytes_ok"] &= _finite(size) and 0.0 <= size <= 64 * MIB
    result["pair_entries_ok"] &= _scope_count_ok(record, "pair", entries, 16)
    result["facet_entries_ok"] &= _scope_count_ok(record, "facet", entries, 64)


def _cache_count_ok(value, limit):
    return isinstance(value, int) and not isinstance(value, bool) and (
        0 <= value <= limit)


def _scope_count_ok(record, scope, value, limit):
    return record.get("scope") != scope or _cache_count_ok(value, limit)


def _channel_ok(channels):
    return len(channels) == 2 and all(
        _in_range(item.get("peak_dbfs"), PEAK_DBFS_RANGE)
        for item in channels)


def _event_checks(events, metrics):
    return {
        "events_present": events.get("impact", 0) > 0,
        "event_evidence_valid": not events.get("errors"),
        "push_onset_only": events.get("push_onset", 0) == metrics.get(
            "push_onset_count", -1) and events.get("impact", 0) == metrics.get(
                "event_count", -1) and events.get("motion_unknown", 0) == (
                    metrics.get("motion_unknown_count", -1)),
    }


def _friction_checks(metrics, events, required):
    return {
        "friction_present": not required or (
            metrics.get("active_friction_samples", 0) > 0),
        "active_friction_rms": not required or _in_range(
            metrics.get("active_friction_rms_dbfs"), FRICTION_RMS_RANGE),
        "active_friction_peak": not required or _in_range(
            metrics.get("active_friction_peak_dbfs"), PEAK_DBFS_RANGE),
        "friction_silence": not required or _in_range(
            metrics.get("friction_silence_ratio"), (0.0, 0.25)),
        "source_energy_positive": not required or (
            events.get("source_energy_j", 0.0) > 0.0),
        "friction_window_continuity": not required or (
            metrics.get("active_friction_window_count", 0) >= 2
            and metrics.get("active_friction_contiguous_runs", 0) >= 1),
    }


def _device_checks(metrics):
    counts = (metrics.get("device_count"), metrics.get("fallback_count"))
    return {"device_fallback_reported": all(
        isinstance(value, int) and value >= 0 for value in counts)}


def _artifact_checks(result, wav, metrics, cache):
    energy = (metrics.get("energy_balance_residual_j"),
              metrics.get("radiated_energy_j"))
    digests = wav.get("sha256", [])
    return {
        "energy_finite": all(_finite(value) for value in energy),
        "artifact_binding": bool(result.get("bindings", {}).get("valid")),
        "pcm_continuity": wav.get("samples") == metrics.get(
            "sample_count") and bool(metrics.get("pcm_sha256")),
        "pcm_determinism": bool(digests) and len(digests) == 2 and bool(
            result.get("repeat_pcm_sha256")) and result[
                "repeat_pcm_sha256"] == digests,
        "state_abi": _finite(metrics.get("window_count")) and bool(
            metrics.get("state_checksum")),
        "cache_entries": all(value for key, value in cache.items()
                             if key.endswith("entries_ok")),
        "cache_bytes": cache["bytes_ok"],
        "cache_evidence": cache["observed"] or _cache_manifest_ok(
            result.get("cache_metrics", {})),
        "streaming_bounded": result.get("bounded", {}).get("passed") is True,
    }


def cache_manifest(rendered):
    """Copy fixed cache evidence from a render manifest without arrays."""
    return {name: rendered.get(name) for name in CACHE_FIELDS}


def _cache_manifest_ok(values):
    if not all(_nonnegative(values.get(name)) for name in CACHE_FIELDS):
        return False
    count = values["cache_budget_count"]
    total = values["cache_total_limit_bytes"]
    return (count >= 1 and total == count * 64 * MIB
            and values["cache_limit_bytes"] == total
            and values["cache_entries"] <= values["cache_entry_limit"]
            and values["cache_bytes"] <= total
            and values["pair_plans"] <= 16
            and values["facet_plans"] <= 64
            and values["pair_plan_limit"] == 16
            and values["facet_plan_limit"] == 64)


def acceptance(result, friction_required=True):
    """Validate motion, source energy, channels, ABI and provenance."""
    wav = result.get("wav", {})
    events = result.get("events_summary", {})
    metrics = result.get("metrics", {})
    cache = result.get("cache_checks") or cache_checks(result.get("telemetry",
                                                                 ()))
    state = funded(metrics, friction_required)
    checks = {
        "peak_dbfs": _in_range(wav.get("peak_dbfs"), PEAK_DBFS_RANGE),
        "channels_independent": _channel_ok(wav.get("per_channel", [])),
        **_event_checks(events, metrics),
        **_friction_checks(metrics, events, friction_required),
        **_device_checks(metrics),
        **_artifact_checks(result, wav, metrics, cache),
        "friction_allowance_funded": state != "unfunded",
        "funding_state": state,
    }
    passed = all(value for key, value in checks.items()
                 if key != "funding_state")
    return {"passed": passed, "checks": checks,
            "funding_state": state, "policy": "v5_engineering_not_calibration"}


def bounded_result(short, long, processing_bytes, cache_bytes,
                   cache_limit=64 * MIB):
    """Check the 18 s versus 180 s working-set and fixed-cache limits."""
    short_peak = short.get("peak_rss_bytes")
    long_peak = long.get("peak_rss_bytes")
    warm = short.get("warmup_complete") is True and long.get(
        "warmup_complete") is True
    short_ok = warm and _nonnegative(short_peak) and _nonnegative(long_peak)
    short_ok = short_ok and short_peak <= long_peak + 256 * MIB
    arrays_ok = _fixed_processing_bytes(processing_bytes)
    cache_ok = _nonnegative(cache_bytes) and cache_bytes <= cache_limit
    return {"passed": bool(short_ok and arrays_ok and cache_ok),
            "warmup_complete": warm, "short_peak_rss_bytes": short_peak,
            "long_peak_rss_bytes": long_peak, "processing_bytes":
                 list(processing_bytes), "cache_bytes": cache_bytes}


def _nonnegative(value):
    return _finite(value) and value >= 0.0


def _fixed_processing_bytes(values):
    return bool(values) and all(_nonnegative(value) for value in values) and (
        len(set(values)) == 1)
