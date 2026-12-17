"""Scene acceptance for streaming Sonic Collide benchmark evidence."""
from __future__ import annotations

import math

from scripts.benchmark_sonic_collide_levels import (
    channels_independent, informational_levels, peak_valid,
)
from scripts.benchmark_sonic_collide_events import audit_events
from scripts.benchmark_sonic_collide_impacts import (
    impact_checks, impact_summary, physical_checks,
)
from scripts.benchmark_sonic_collide_memory import (
    ALLOCATOR_NOISE_BYTES, bounded_result,
)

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
    if not friction_required:
        return "not-applicable"
    utilization = allowance_utilization(energy)
    if not _available_ratio(utilization):
        return "unfunded"
    ratio = utilization["ratio"]
    return _funding_ratio(ratio)


def allowance_utilization(energy):
    """Compare captured friction work with its declared source allowance."""
    allowance = energy.get("allowance_work_j",
                           energy.get("friction_work_allowance_j"))
    reason = _allowance_error(allowance)
    if reason is not None:
        return _utilization(None, reason)
    captured = energy.get("captured_work_j",
                          energy.get("captured_friction_work_j"))
    if not _nonnegative(captured):
        return _utilization(None, "captured_friction_work_unavailable")
    return _utilization(captured / allowance, None)


def _allowance_error(allowance):
    if not _finite(allowance) or allowance < 0.0:
        return "invalid_friction_allowance"
    return "zero_friction_allowance" if allowance == 0.0 else None


def _utilization(ratio, reason):
    return {"available": ratio is not None, "ratio": ratio, "reason": reason}


def _funding_ratio(ratio):
    return "funded" if ratio <= 1.0 + 1e-12 else "unfunded"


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


def _event_checks(events, metrics):
    impact = events.get("impact")
    return {
        "events_present": _finite(impact) and impact > 0,
        "event_evidence_valid": not events.get("errors"),
        "push_onset_only": _event_counts_match(events, metrics),
    }


def _event_counts_match(events, metrics):
    impact, push = events.get("impact"), events.get("push_onset")
    if not (_finite(impact) and _finite(push)):
        return False
    return (push == metrics.get("push_onset_count", -1)
            and impact + push == metrics.get("event_count", -1)
            and events.get("motion_unknown", 0) == metrics.get(
                "motion_unknown_count", -1))


def _friction_checks(metrics, events, required):
    return {
        "friction_present": not required or (
            metrics.get("active_friction_samples", 0) > 0),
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
        "pcm_determinism": _pcm_deterministic(result, digests),
        "state_abi": _finite(metrics.get("window_count")) and bool(
            metrics.get("state_checksum")),
        "cache_entries": all(value for key, value in cache.items()
                             if key.endswith("entries_ok")),
        "cache_bytes": cache["bytes_ok"],
        "cache_evidence": cache["observed"] or _cache_manifest_ok(
            result.get("cache_metrics", {})),
        "streaming_bounded": result.get("bounded", {}).get("passed") is True,
    }


def valid_pcm_hashes(value):
    return isinstance(value, list) and bool(value) and all(
        isinstance(item, str) and bool(item) for item in value)


def _pcm_deterministic(result, digests):
    if not valid_pcm_hashes(digests):
        return False
    primary = result.get("per_channel_sha256")
    if primary is not None and primary != digests:
        return False
    reference = result.get("reference_pcm_sha256")
    repeat = result.get("repeat_run_sha256",
                        result.get("repeat_pcm_sha256"))
    legacy_repeat = result.get("repeat_pcm_sha256")
    if repeat is not None and legacy_repeat is not None:
        if repeat != legacy_repeat:
            return False
    if reference is None:
        return repeat is not None and repeat == digests
    return (valid_pcm_hashes(reference) and digests == reference
            and (repeat is None or repeat == digests))


def cache_manifest(rendered):
    """Copy fixed cache evidence from a render manifest without arrays."""
    metrics = rendered.get("metrics") or {}
    return {name: metrics.get(name, rendered.get(name))
            for name in CACHE_FIELDS}


def _cache_manifest_ok(values):
    if not all(_nonnegative(values.get(name)) for name in CACHE_FIELDS):
        return False
    return _cache_limits_ok(values) and _cache_plan_limits_ok(values)


def _cache_limits_ok(values):
    count = values["cache_budget_count"]
    total = values["cache_total_limit_bytes"]
    budget_ok = (count >= 1 and total == count * 64 * MIB
                 and values["cache_limit_bytes"] == total)
    usage_ok = (values["cache_entries"] <= values["cache_entry_limit"]
                and values["cache_bytes"] <= total)
    return budget_ok and usage_ok


def _cache_plan_limits_ok(values):
    return (_cache_plan_ok(values, "pair", 16)
            and _cache_plan_ok(values, "facet", 64))


def _cache_plan_ok(values, scope, limit):
    declared = values[f"{scope}_plan_limit"]
    return (type(declared) is int and declared > 0
            and values[f"{scope}_plans"] <= declared)


def acceptance(result, friction_required=True, schema="v5"):
    """Validate motion, source energy, channels, ABI and provenance."""
    wav = result.get("wav", {})
    events = result.get("events_summary", {})
    metrics = result.get("metrics", {})
    cache = result.get("cache_checks") or cache_checks(result.get("telemetry",
                                                                 ()))
    state = funded(metrics, friction_required)
    checks = {
        "pcm_peak_valid": peak_valid(wav),
        "channels_independent": channels_independent(wav),
        **_event_checks(events, metrics),
        **_friction_checks(metrics, events, friction_required),
        **_device_checks(metrics),
        **_artifact_checks(result, wav, metrics, cache),
        "friction_allowance_funded": state != "unfunded",
        "funding_state": state,
    }
    checks.update(impact_checks(metrics, events))
    policy = "v5_engineering_not_calibration"
    if schema == "v6":
        from scripts.benchmark_sonic_collide_render import provenance_checks
        checks.update(physical_checks(result, wav))
        checks.update(provenance_checks(result))
        policy = "v6_physical_acceptance_not_calibration"
    stateful = {"funding_state", "impact_radiation_state"}
    passed = all(value for key, value in checks.items()
                 if key not in stateful)
    return {"passed": passed, "checks": checks,
            "impact_radiation": impact_summary(metrics),
            "informational": informational_levels(wav, metrics),
            "funding_state": state, "policy": policy}


def _nonnegative(value):
    return _finite(value) and value >= 0.0
