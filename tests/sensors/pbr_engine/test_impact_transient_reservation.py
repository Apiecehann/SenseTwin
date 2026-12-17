"""Direct impact transients remain independent of modal reservation."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from test_impact_transient import _input
from sensetwin.sensors.audio.pbr_engine.render.impact_transient import (
    build_impact_transient,
)
from sensetwin.sensors.audio.pbr_engine.render.impact_transient_audit import (
    calibrate_transients,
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


def _assert_unchanged(items, calibrated):
    assert calibrated is items
    for original, returned in zip(items, calibrated):
        assert returned is original
        event = returned.direct_transient.events[0]
        assert event.reserved_j == 0.0
        np.testing.assert_array_equal(
            event.pressure, original.direct_transient.events[0].pressure)


def test_modal_reservation_never_attenuates_direct_transients():
    items = (_prepared(), _prepared())
    calibrated = calibrate_transients(
        items, {"A": SimpleNamespace(radiated=0.0003)}, _owners())
    _assert_unchanged(items, calibrated)


def test_real_scale_modal_budget_does_not_change_direct_pressure():
    energies = (0.006818554321985666, 0.00267826908933992)
    items = tuple(_prepared(energy) for energy in energies)
    calibrated = calibrate_transients(
        items, {"A": SimpleNamespace(radiated=3.0282622806854684e-39)},
        _owners())
    _assert_unchanged(items, calibrated)


def test_nonmodal_event_uses_the_same_uncalibrated_direct_path():
    items = (_prepared(pickup=1.0), _prepared(pickup=0.0))
    calibrated = calibrate_transients(
        items, {"A": SimpleNamespace(radiated=0.0003)}, _owners())
    _assert_unchanged(items, calibrated)
