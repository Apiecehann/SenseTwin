"""Bounded acceptance and scalar summaries for direct impact radiation."""
from __future__ import annotations

import math

IMPACT_ETA = 0.1
IMPACT_TOLERANCE = 1e-6
IMPACT_MIN_EFFICIENCY = 0.05
SUMMARY_FIELDS = ("modal_radiated_j", "modal_reserved_j",
                  "direct_radiated_j", "event_energy_j")


def _number(value):
    return (isinstance(value, (int, float))
            and not isinstance(value, bool) and math.isfinite(value))


def _valid_energy(value):
    return _number(value) and value >= 0.0


def _row_values(row):
    values = tuple(row.get(name) for name in SUMMARY_FIELDS)
    if not isinstance(row, dict) or not all(map(_valid_energy, values)):
        return None
    modal, reserved, direct, energy = values
    cap = (IMPACT_ETA + IMPACT_TOLERANCE) * energy
    if reserved > modal + IMPACT_TOLERANCE or direct > cap:
        return None
    return values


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


def _owner_efficiency(row):
    values = _row_values(row)
    if values is None:
        return None
    _modal, reserved, direct, energy = values
    return _ratio(reserved + direct, energy)


def _positive_direct(row):
    return _number(row.get("direct_radiated_j")) and row[
        "direct_radiated_j"] > 0.0


def _calibrated(row):
    efficiency = _owner_efficiency(row)
    return (efficiency is not None
            and IMPACT_MIN_EFFICIENCY <= efficiency
            <= IMPACT_ETA + IMPACT_TOLERANCE)


def _cap_ok(row):
    efficiency = _owner_efficiency(row)
    limit = IMPACT_ETA + IMPACT_TOLERANCE
    return efficiency is not None and efficiency <= limit


def impact_checks(metrics, events):
    """Return three-state radiation gates without zero-impact vacuous truth."""
    state = impact_state(metrics, events)
    if state != "applicable":
        return {"impact_radiation_present": state == "not-applicable",
                "impact_radiation_cap_ok": state == "not-applicable",
                "impact_radiation_state": state}
    rows = tuple(metrics["impact_direct"].values())
    return {"impact_radiation_present": any(
                _positive_direct(row) and _calibrated(row) for row in rows),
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
