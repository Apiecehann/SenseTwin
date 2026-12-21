"""Bounded acceptance and scalar summaries for direct impact radiation."""
from __future__ import annotations

import math
import sys

ENERGY_TOLERANCE = 64.0 * sys.float_info.epsilon
SUMMARY_FIELDS = ("modal_radiated_j", "modal_reserved_j",
                   "direct_radiated_j", "event_energy_j", "impact_cap_j")
ENERGY_COMPONENTS = ("input_work_j", "radiated_energy_j", "loss_energy_j",
                     "unradiated_energy_j")
CLUSTER_FIELDS = ("count", "allowance_j", "modal_work_j",
                  "direct_self_energy_j", "total_work_j", "max_utilization")


def physical_checks(result, wav):
    """Check conservation, causality, caps and final-only delivery overload."""
    metrics = result.get("metrics", {})
    events = result.get("events_summary", {})
    components = [metrics.get(name) for name in ENERGY_COMPONENTS]
    residual = _energy_residual(metrics)
    cluster = metrics.get("impact_clusters")
    causal = wav.get("causality", {})
    delivery = _delivery_values(result, wav)
    return {
        "statistical_radiation_funded": _statistical_ok(metrics),
        "energy_components_nonnegative": all(map(_valid_energy, components)),
        "energy_component_sum_consistent": _energy_sum_ok(
            components, residual, metrics.get("energy_balance_residual_j")),
        "impact_cluster_caps_ok": _cluster_cap_ok(cluster, events),
        "causal_pcm_response": _causal_ok(events, causal),
        "delivery_peak_bounded": _valid_energy(delivery[0])
                                and delivery[0] <= 1.0,
        "physical_pre_clip_peak_valid": _valid_energy(delivery[1]),
        "delivery_statistics_valid": _delivery_sanity_ok(delivery),
        "geometry_physical_realness": _geometry_ok(result),
    }


def _statistical_ok(metrics):
    available = metrics.get("statistical_captured_j", 0.)
    emitted = metrics.get("statistical_radiated_j", 0.)
    expected = metrics.get("statistical_expected_j", 0.)
    if not all(map(_valid_energy, (available, emitted, expected))):
        return False
    if not available:
        return emitted == expected == 0.
    return (metrics.get("energy_balance_scope") == "modal"
            and "statistical_radiated_j" in metrics
            and "statistical_expected_j" in metrics
            and emitted <= available + _tolerance(available, emitted))


def _energy_residual(metrics):
    values = [metrics.get(name) for name in ENERGY_COMPONENTS]
    if not all(map(_valid_energy, values)):
        return None
    return values[0] - math.fsum(values[1:])


def _energy_sum_ok(components, residual, recorded):
    if residual is None or not _number(recorded):
        return False
    tolerance = ENERGY_TOLERANCE * max(1.0, *map(abs, components))
    return abs(residual) <= tolerance and abs(residual - recorded) <= tolerance


def _cluster_cap_ok(cluster, events):
    if not isinstance(cluster, dict) or not all(
            _valid_energy(cluster.get(name)) for name in CLUSTER_FIELDS):
        return False
    if not _has_clusters(cluster, events):
        return False
    total = cluster["total_work_j"]
    return total <= cluster["allowance_j"] + ENERGY_TOLERANCE * max(
        1.0, total, cluster["allowance_j"])


def _has_clusters(cluster, events):
    if cluster.get("cap_ok") is not True:
        return False
    prescribed = cluster.get("prescribed_count", 0)
    count = cluster["count"]
    impacts = events.get("impact", 0)
    if not all(type(n) is int for n in (count, prescribed, impacts)):
        return False
    return _covers_impacts(cluster, prescribed, impacts)


def _covers_impacts(cluster, prescribed, impacts):
    if not 0 <= prescribed <= impacts:
        return False
    if prescribed == impacts:
        return not any(cluster[name] for name in CLUSTER_FIELDS)
    return 0 < cluster["count"] <= impacts - prescribed


def _causal_ok(events, causal):
    start = causal.get("event_start_s")
    latency = causal.get("response_latency_s")
    if start is None:
        return events.get("impact", 0) == 0
    return (_valid_energy(causal.get("pre_event_peak"))
            and causal["pre_event_peak"] <= 1.0e-12
            and _valid_energy(start) and _valid_energy(latency)
            and 0.0 <= latency <= 0.25)


def _delivery_sanity_ok(delivery):
    peak, pre_clip, fraction, energy = delivery
    return (all(map(_valid_energy, delivery))
           and 0.0 <= fraction <= 1.0 and 0.0 <= energy <= 1.0
           and pre_clip + 1.0 / 32768.0 >= peak)


def _delivery_values(result, wav):
    metrics = result.get("metrics", {})
    peak = wav.get("peak")
    pre_clip = metrics.get("physical_pre_clip_peak")
    if peak is None:
        peak = 10.0 ** (wav.get("peak_dbfs", -math.inf) / 20.0)
    return (peak, pre_clip, metrics.get("clipped_sample_fraction"),
            metrics.get("clipped_energy_fraction"))


def _geometry_ok(result):
    basis = result.get("geometry_basis")
    note = result.get("geometry_note", "")
    if not isinstance(basis, str) or not basis or not isinstance(note, str):
        return False
    marker = "usd_collider_descriptors:approximated"
    return marker not in basis and marker not in note


def _number(value):
    return (isinstance(value, (int, float))
            and not isinstance(value, bool) and math.isfinite(value))


def _valid_energy(value):
    return _number(value) and value >= 0.0


def _row_values(row):
    if not isinstance(row, dict):
        return None
    values = tuple(row.get(name) for name in SUMMARY_FIELDS)
    if not all(map(_valid_energy, values)):
        return None
    return _reservation(values)


def _reservation(values):
    modal, reserved = values[:2]
    return values if reserved <= modal + _tolerance(modal, reserved) else None


def _tolerance(*values):
    return ENERGY_TOLERANCE * max(values)


def _ratio(value, energy):
    return value / energy if energy > 0.0 else None


def impact_summary(metrics):
    """Aggregate impact owners without retaining their event history."""
    ledger = metrics.get("impact_direct")
    if not isinstance(ledger, dict) or not ledger:
        return None
    rows = [row for row in ledger.values() if isinstance(row, dict)]
    if len(rows) != len(ledger) or not all(map(_row_values, rows)):
        return None
    totals = {name: math.fsum(row[name] for row in rows)
              for name in SUMMARY_FIELDS}
    return {"owners": len(rows), **totals,
            "efficiency": _ratio(_radiated(totals), totals["event_energy_j"])}


def _radiated(totals):
    return totals["modal_reserved_j"] + totals["direct_radiated_j"]


def _positive_direct(row):
    values = _row_values(row)
    if values is None:
        return False
    _modal, _reserved, direct, _energy, cap = values
    return direct > _tolerance(cap)


def _cap_ok(row):
    values = _row_values(row)
    if values is None:
        return False
    _modal, reserved, direct, _energy, cap = values
    total = reserved + direct
    return total <= cap + _tolerance(cap, total)


def impact_checks(metrics, events):
    """Return three-state radiation gates without zero-impact vacuous truth."""
    state = impact_state(metrics, events)
    if state != "applicable":
        return {"impact_radiation_present": state == "not-applicable",
                "impact_radiation_cap_ok": state == "not-applicable",
                "impact_radiation_state": state}
    rows = tuple(metrics["impact_direct"].values())
    return {"impact_radiation_present": any(
                _positive_direct(row) for row in rows),
            "impact_radiation_cap_ok": all(map(_cap_ok, rows)),
            "impact_radiation_state": state}


def impact_state(metrics, events):
    """Separate applicability from missing or contradictory ledger evidence."""
    impact = events.get("impact")
    if not _valid_count(impact):
        return "unavailable"
    if impact == 0:
        return _zero_impact_state(metrics)
    return _positive_impact_state(metrics)


def _positive_impact_state(metrics):
    if impact_summary(metrics) is None:
        return "unavailable"
    return "applicable"


def _valid_count(value):
    return _number(value) and value >= 0.0


def _zero_impact_state(metrics):
    ledger = metrics.get("impact_direct")
    if ledger in (None, {}):
        return "not-applicable"
    return _zero_ledger_state(impact_summary(metrics))


def _zero_ledger_state(summary):
    if summary is None:
        return "invalid"
    if summary["event_energy_j"] == 0.0:
        return "not-applicable"
    return "invalid"
