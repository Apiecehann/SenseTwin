"""Bounded owner aggregation for streaming direct-impact metrics."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.benchmark_sonic_collide_impacts import (
    ENERGY_TOLERANCE, impact_checks, impact_summary,
)
from sensetwin.sensors.audio.pbr_engine.render.metrics import MetricsReducer
from sensetwin.sensors.audio.pbr_engine.render.session import RenderSession


def _row(modal=4.0, reserved=1.0, direct=2.0, energy=10.0, cap=10.0):
    return {"modal_radiated_j": modal, "modal_reserved_j": reserved,
            "direct_radiated_j": direct, "event_energy_j": energy,
            "impact_cap_j": cap, "events": [{"energy_j": energy}]}


def _add(reducer, ledger=None, *, residual=0.0, impact=0.0):
    energy = {"energy_balance_residual_j": residual,
              "impact_input_work_j": impact}
    if ledger is not None:
        energy["impact_direct"] = ledger
    reducer.add(np.zeros((1, 1), dtype=np.float32), reducer.sample_count,
                energy=energy)


def test_single_window_keeps_only_fixed_owner_scalars():
    reducer = MetricsReducer()
    _add(reducer, {"A": _row()}, impact=10.0)
    report = reducer.as_dict()
    assert report["impact_direct"] == {"A": {
        "modal_radiated_j": 4.0, "modal_reserved_j": 1.0,
        "direct_radiated_j": 2.0, "event_energy_j": 10.0,
        "impact_cap_j": 10.0}}
    assert "events" not in report["impact_direct"]["A"]


def test_multiple_windows_sum_same_owner_without_event_history():
    reducer = MetricsReducer()
    _add(reducer, {"A": _row()}, impact=10.0)
    _add(reducer, {"A": _row(modal=2.0, reserved=.5, direct=1.0,
                            energy=5.0, cap=5.0)}, impact=5.0)
    row = reducer.as_dict()["impact_direct"]["A"]
    assert row == {"modal_radiated_j": 6.0, "modal_reserved_j": 1.5,
                   "direct_radiated_j": 3.0, "event_energy_j": 15.0,
                   "impact_cap_j": 15.0}
    assert reducer.impact_input_work_j == 15.0


def test_different_owners_remain_separate_and_summary_is_bounded():
    reducer = MetricsReducer(impact_owner_limit=2)
    _add(reducer, {"A": _row(), "B": _row(modal=2.0, reserved=.5,
                                        direct=1.0, energy=5.0, cap=5.0)})
    report = reducer.as_dict()
    assert set(report["impact_direct"]) == {"A", "B"}
    summary = impact_summary(report)
    assert summary["owners"] == 2
    assert summary["modal_radiated_j"] == 6.0
    assert summary["modal_reserved_j"] == 1.5
    assert summary["direct_radiated_j"] == 3.0
    assert summary["event_energy_j"] == 15.0
    assert summary["impact_cap_j"] == 15.0


def test_energy_residual_is_recomputed_with_impact_ledger():
    reducer = MetricsReducer()
    reducer.add(np.zeros((1, 1), dtype=np.float32), 0, energy={
        "input_work_j": 1.0, "radiated_energy_j": .5,
        "loss_energy_j": .25, "unradiated_energy_j": 0.0,
        "impact_direct": {"A": _row()}})
    reducer.add(np.zeros((1, 1), dtype=np.float32), 1, energy={
        "input_work_j": 1.0, "radiated_energy_j": .5,
        "loss_energy_j": .6, "unradiated_energy_j": 0.0,
        "impact_direct": {"A": _row()}})
    report = reducer.as_dict()
    assert report["energy_balance_residual_j"] == pytest.approx(.15)
    assert report["impact_direct"]["A"]["event_energy_j"] == 20.0


def test_modal_reservation_at_relative_tolerance_is_accepted():
    modal = 4.0
    reserved = modal + ENERGY_TOLERANCE * modal
    reducer = MetricsReducer()
    _add(reducer, {"A": _row(modal=modal, reserved=reserved)})
    row = reducer.as_dict()["impact_direct"]["A"]
    assert row["modal_radiated_j"] == modal
    assert row["modal_reserved_j"] == reserved


def test_modal_reservation_above_relative_tolerance_is_rejected():
    modal = 4.0
    boundary = modal + ENERGY_TOLERANCE * modal
    reserved = float(np.nextafter(boundary, np.inf))
    reducer = MetricsReducer()
    with pytest.raises(ValueError, match="modal reservation exceeds"):
        _add(reducer, {"A": _row(modal=modal, reserved=reserved)})


def test_real_scale_modal_reservation_roundoff_is_accepted():
    modal = 0.032417237708091736
    reserved = float(np.nextafter(modal, np.inf))
    assert reserved > modal
    ledger = {"A": _row(modal=modal, reserved=reserved,
                        direct=0.005, energy=0.5, cap=0.5)}
    reducer = MetricsReducer()
    _add(reducer, ledger)
    report = reducer.as_dict()
    assert report["impact_direct"]["A"]["modal_reserved_j"] == reserved
    assert impact_summary(report) is not None


def test_no_impact_does_not_create_empty_ledger_or_applicable_state():
    reducer = MetricsReducer()
    _add(reducer)
    report = reducer.as_dict()
    assert "impact_direct" not in report
    assert impact_checks(report, {"impact": 0}) == {
        "impact_radiation_present": True,
        "impact_radiation_cap_ok": True,
        "impact_radiation_state": "not-applicable"}


def test_missing_ledger_with_impact_fails_closed():
    reducer = MetricsReducer()
    _add(reducer, impact=1.0)
    checks = impact_checks(reducer.as_dict(), {"impact": 1})
    assert checks == {"impact_radiation_present": False,
                      "impact_radiation_cap_ok": False,
                      "impact_radiation_state": "unavailable"}


@pytest.mark.parametrize("ledger", [
    [], {"A": {}}, {"A": _row(direct=float("nan"))},
    {"A": _row(energy=-1.0)}, {"A": _row(reserved=5.0)},
    {"A": _row(cap=True)},
])
def test_invalid_present_ledger_is_rejected(ledger):
    reducer = MetricsReducer()
    with pytest.raises(ValueError, match="impact"):
        _add(reducer, ledger)


def test_owner_count_is_bounded_by_fixed_scene():
    reducer = MetricsReducer(impact_owner_limit=1)
    _add(reducer, {"A": _row()})
    with pytest.raises(ValueError, match="owner count"):
        _add(reducer, {"B": _row()})
    assert set(reducer.as_dict()["impact_direct"]) == {"A"}


def test_session_freezes_owner_bound_from_scene_objects(tmp_path):
    class Renderer:
        def render_stream_window(self, observation):
            return np.zeros((1, 1), dtype=np.float32), {
                "impact_direct": {"A": _row()}}

    session = RenderSession(Renderer(), tmp_path / "out.wav", channels=1)
    first = SimpleNamespace(n_samples=1, events=(),
                            group_objects=(object(),))
    session.render_window(first, 0)
    session.position = 1
    changed = SimpleNamespace(n_samples=1, events=(),
                              group_objects=(object(), object()))
    with pytest.raises(ValueError, match="owner count changed"):
        session.render_window(changed, 1)
