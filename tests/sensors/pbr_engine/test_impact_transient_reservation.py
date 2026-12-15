"""Shared modal reservation budgets across same-owner impact events."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from test_impact_transient import _input
from sensetwin.sensors.audio.pbr_engine.render.impact_transient import (
    build_impact_transient,
)
from sensetwin.sensors.audio.pbr_engine.render.impact_transient_audit import (
    calibrate_transients, transient_ledger,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy_objects import (
    OwnerMap,
)


def _prepared(energy=0.001, pickup=1.0):
    member = SimpleNamespace(id="A")
    compiled = SimpleNamespace(group=SimpleNamespace(members=(member,)))
    bank = SimpleNamespace(
        per_event_pickup_gains=np.full((1, 1), pickup))
    contact = SimpleNamespace(port_b="A.element.p")
    event = SimpleNamespace(energy_j=energy, contact=contact)
    transient = build_impact_transient((_input(energy=energy),))
    return SimpleNamespace(
        plan=SimpleNamespace(groups=(compiled,), events=(event,)),
        banks=(bank,), direct_transient=transient)


def _owners():
    owners = OwnerMap(())
    owners.register(("A",))
    return owners


def _reserved(items):
    return [item.direct_transient.events[0].reserved_j for item in items]


def test_same_owner_events_share_one_modal_reservation_budget():
    owners = _owners()
    calibrated = calibrate_transients(
        (_prepared(), _prepared()),
        {"A": SimpleNamespace(radiated=0.0003)}, owners)
    reserved = _reserved(calibrated)
    assert reserved == pytest.approx([0.00015, 0.00015])
    assert sum(reserved) == pytest.approx(0.0003)
    direct = tuple(
        (0, ((index, 0),), "A", SimpleNamespace(
            radiated=item.direct_transient.events[0].radiated_j), 0.0)
        for index, item in enumerate(calibrated))
    row = transient_ledger(
        calibrated, direct, {"A": SimpleNamespace(radiated=0.0003)},
        owners)["A"]
    assert row["modal_reserved_j"] == pytest.approx(0.0003)
    assert row["modal_reserved_j"] + row["direct_radiated_j"] <= (
        row["impact_cap_j"] + 64.0 * np.finfo(float).eps
        * row["impact_cap_j"])


def test_real_scale_events_share_tiny_modal_budget_without_double_counting():
    energies = (0.006818554321985666, 0.00267826908933992)
    modal = 3.0282622806854684e-39
    calibrated = calibrate_transients(
        tuple(_prepared(energy) for energy in energies),
        {"A": SimpleNamespace(radiated=modal)}, _owners())
    reserved = _reserved(calibrated)
    expected = [modal * energy / sum(energies) for energy in energies]
    np.testing.assert_allclose(reserved, expected, rtol=1.0e-12, atol=0.0)
    assert sum(reserved) <= modal


def test_nonmodal_event_does_not_share_modal_reservation():
    calibrated = calibrate_transients(
        (_prepared(pickup=1.0), _prepared(pickup=0.0)),
        {"A": SimpleNamespace(radiated=0.0003)}, _owners())
    assert _reserved(calibrated) == pytest.approx([0.0003, 0.0])
