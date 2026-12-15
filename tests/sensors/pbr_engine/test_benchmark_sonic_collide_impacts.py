"""Acceptance of calibrated direct radiation without historical arrays."""
import math

import pytest

from scripts.benchmark_sonic_collide_checks import acceptance
from scripts.benchmark_sonic_collide_impacts import impact_checks


def _row(direct=.06, reserved=.04, energy=1., modal=.04):
    return {"modal_radiated_j": modal, "modal_reserved_j": reserved,
            "direct_radiated_j": direct, "event_energy_j": energy,
            "events": [{"energy_j": energy}]}


def _checks(rows, impact=1):
    metrics = {} if rows is None else {"impact_direct": {
        f"owner-{index}": row for index, row in enumerate(rows)}}
    return impact_checks(metrics, {"impact": impact})


def test_new_calibrated_ledger_passes_and_summary_is_bounded():
    report = _checks([_row(), _row(direct=.01, reserved=.01, energy=.2,
                                  modal=.01)])
    assert report["impact_radiation_present"]
    assert report["impact_radiation_cap_ok"]


def test_attenuated_support_table_efficiency_passes():
    report = _checks([_row(direct=.079555, reserved=.02, modal=.02)])
    assert report["impact_radiation_present"]
    assert report["impact_radiation_cap_ok"]


@pytest.mark.parametrize("direct", [0.0, 1e-12])
def test_near_zero_direct_radiation_fails(direct):
    report = _checks([_row(direct=direct, reserved=.04, modal=.04)])
    assert not report["impact_radiation_present"]


@pytest.mark.parametrize("row", [
    _row(direct=.07), _row(reserved=.05, modal=.05),
    _row(direct=float("nan")), _row(energy=0.),
    {"direct_radiated_j": .06, "event_energy_j": 1.},
])
def test_double_count_over_cap_and_invalid_energy_fail(row):
    assert not all(value for key, value in _checks([row]).items()
                   if key != "impact_radiation_state")


def test_missing_or_empty_ledger_fails_when_impacts_exist():
    assert _checks(None)["impact_radiation_state"] == "unavailable"
    assert _checks([])["impact_radiation_state"] == "unavailable"


def test_zero_impact_is_explicitly_not_applicable():
    assert _checks(None, 0) == {
        "impact_radiation_present": True,
        "impact_radiation_cap_ok": True,
        "impact_radiation_state": "not-applicable"}
    assert _checks([_row(direct=0., reserved=0., energy=0., modal=0.)],
                   0)["impact_radiation_state"] == "not-applicable"


def test_zero_impact_with_positive_ledger_is_contradictory():
    report = _checks([_row()], 0)
    assert report["impact_radiation_state"] == "invalid"
    assert not report["impact_radiation_cap_ok"]
    assert _checks([{}], 0)["impact_radiation_state"] == "invalid"


def test_acceptance_fails_when_calibrated_radiation_is_missing():
    result = acceptance({"events_summary": {"impact": 1},
                         "metrics": {"impact_direct": {
                             "owner": _row(direct=0., reserved=.1)}}})
    assert not result["passed"]
    assert not result["checks"]["impact_radiation_present"]


def test_acceptance_report_contains_only_scalar_impact_totals():
    report = acceptance({"events_summary": {"impact": 1},
                         "metrics": {"impact_direct": {"owner": _row()}}})
    assert report["impact_radiation"]["owners"] == 1
    assert report["impact_radiation"]["efficiency"] == pytest.approx(.1)
    assert "events" not in report["impact_radiation"]


def test_summary_finite_aggregation_has_no_owner_or_event_history():
    from scripts.benchmark_sonic_collide_impacts import impact_summary

    rows = {"a": _row(), "b": _row()}
    summary = impact_summary({"impact_direct": rows})
    assert summary == {"owners": 2, "modal_radiated_j": .08,
                       "modal_reserved_j": .08, "direct_radiated_j": .12,
                       "event_energy_j": 2., "efficiency": .1}
    assert math.isfinite(summary["efficiency"])
