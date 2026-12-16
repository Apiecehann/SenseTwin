"""Bounded acceptance and scalar summaries for direct impact radiation."""
from __future__ import annotations

import math
import sys

ENERGY_TOLERANCE = 64.0 * sys.float_info.epsilon
SUMMARY_FIELDS = ("modal_radiated_j", "modal_reserved_j",
                  "direct_radiated_j", "event_energy_j", "impact_cap_j")


def _causal_ok(events, causal):
    start = causal.get("event_start_s")
    latency = causal.get("response_latency_s")
    if start is None:
        return events.get("impact", 0) == 0
    return (_valid_energy(causal.get("pre_event_peak"))
            and causal["pre_event_peak"] <= 1.0e-12
            and _valid_energy(start) and _valid_energy(latency)
            and 0.0 <= latency <= 0.25)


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
    modal, reserved, _direct, _energy, _cap = values
    if reserved > modal + _tolerance(modal, reserved):
        return None
    return values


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
