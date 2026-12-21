"""Shared mechanical motion with collision-local allowances."""
from dataclasses import replace

import numpy as np
import pytest

from test_friction_render import _bank, _renderer
from test_modal_energy_impact_locality import _prepared
from test_native_parity import native_lib  # noqa: F401

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.render import modal_energy_impacts
from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
    ModalEnergyError,
)
from sensetwin.sensors.audio.pbr_engine.render.impact_transient import (
    _FULL_FIELD_SCALE, build_impact_transient, ImpactTransientInput,
)


def _item(samples, *, owner="A", gain=1., shared=None, collision=None,
          measured=False, energy=100., time=0):
    bank = replace(_bank(), per_event_pickup_gains=np.array([[gain]]),
                   radiation_source=shared)
    item = _prepared(owner, energy=energy, collision=collision, bank=bank)
    item.pulses = np.array([samples], dtype=float) * SR
    item.n = time + len(samples)
    contact = item.impact.contacts[0]
    contact.time_s = time / SR
    contact.port_b = f"{owner}.element.p"
    contact.measured_load = (1., .01, 200.) if measured else None
    return item


def _audit(renderer, *items):
    return modal_energy_impacts.audit_impacts(
        renderer, items, max(item.n for item in items))


def _summary(renderer, *items):
    return _audit(renderer, *items)["impact_clusters"]


def _source(item, joules):
    contact = item.impact.contacts[0]
    source = ImpactTransientInput(
        item.plan.events[0].energy_j, ("steel",), (0., 0., 1.),
        (0., 0., 0.), contact.time_s,
        np.array([np.sqrt(joules / _FULL_FIELD_SCALE)]),
        prescribed=contact.measured_load is not None)
    item.direct_transient = build_impact_transient((source,))
    item.direct = True


@pytest.mark.parametrize("measured", [True, False])
def test_direct_emission_keeps_modal_balance_unchanged(native_lib, measured):
    renderer = _renderer(native_lib)
    item = _item([1.], measured=measured)
    baseline = _audit(renderer, item)
    _source(item, .2)
    report = _audit(renderer, item)
    assert report["modal_energy"] == baseline["modal_energy"]
    direct = report["impact_direct"]["A"]
    assert direct["direct_radiated_j"] == pytest.approx(.2)
    summary = report["impact_clusters"]
    assert summary["prescribed_count"] == int(measured)
    assert summary["count"] == int(not measured)
    expected = 0. if measured else .2
    assert summary["direct_self_energy_j"] == pytest.approx(expected)
    total = baseline["impact_clusters"]["total_work_j"] + expected
    assert summary["total_work_j"] == pytest.approx(total)


def test_shared_owner_map_uses_union_of_unequal_extents():
    shared = {"A": {0: 0., 1: 1., 3: 4., 4: 5.}}
    records = [modal_energy_impacts._ModalRecord(item, work=shared)
               for item in (_item([1.]), _item([1., 1., 1.]))]
    entries = ((0, 0), (1, 0))
    for order in (entries, entries[::-1]):
        work = modal_energy_impacts._modal_cluster_work(
            records, order, 0, 4, "A")
        assert work == 4.


@pytest.mark.parametrize("owner", ["A", "B"])
def test_same_collision_debits_two_unequal_banks_once(native_lib, owner):
    renderer = _renderer(native_lib)
    first = _item([1.], collision="hit")
    second = _item([1., 1., 1.], collision="hit", owner=owner)
    expected = sum(_summary(renderer, item)["modal_work_j"]
                   for item in (first, second))
    _source(first, .2)
    for pair in ((first, second), (second, first)):
        result = _summary(renderer, *pair)
        assert result["count"] == 1
        assert result["allowance_j"] == 100.
        assert result["direct_self_energy_j"] == pytest.approx(.2)
        assert result["modal_work_j"] == pytest.approx(expected)
        assert result["total_work_j"] == pytest.approx(expected + .2)


def test_overlapping_ports_use_their_own_pickups(native_lib):
    renderer = _renderer(native_lib)
    shared = object()
    first = _item([1.], shared=shared, gain=1., energy=1.6)
    second = _item([1.], shared=shared, gain=2., energy=3.1)
    expected = _summary(renderer, _item([3.]))["modal_work_j"]
    for pair in ((first, second), (second, first)):
        result = _summary(renderer, *pair)
        assert result["count"] == 2
        assert result["modal_work_j"] == pytest.approx(expected)
        # A rich unrelated strike cannot fund the weaker port.
        pair[0].plan.events[0].energy_j = .1
        pair[1].plan.events[0].energy_j = 100.
        with pytest.raises(ModalEnergyError, match="allowance"):
            _summary(renderer, *pair)
        first.plan.events[0].energy_j = 1.6
        second.plan.events[0].energy_j = 3.1


def test_opposed_ports_keep_signed_contributions(native_lib):
    renderer = _renderer(native_lib)
    shared = object()
    outgoing = _item([1.], shared=shared, gain=-1., energy=.01)
    incoming = _item([2.], shared=shared)
    unit = _summary(renderer, _item([1.]))["modal_work_j"]
    data = _audit(renderer, outgoing, incoming)
    assert data["modal_energy"]["A"]["input_work_j"] == pytest.approx(unit)
    used = data["impact_clusters"]["modal_work_j"]
    assert used == pytest.approx(2 * unit)


def test_measured_pulse_changes_motion_without_debit(native_lib):
    renderer = _renderer(native_lib)
    shared = object()
    measured = _item([2.], measured=True, shared=shared, collision="hit")
    generated = _item([1.], shared=shared, collision="hit", energy=2.)
    _source(measured, 10.)
    _source(generated, .2)
    unit = _summary(renderer, _item([1.]))["modal_work_j"]
    for pair in ((measured, generated), (generated, measured)):
        summary = _summary(renderer, *pair)
        assert summary["allowance_j"] == 2.
        assert summary["total_work_j"] == pytest.approx(3 * unit + .2)
    before = generated.direct_transient.events[0].pressure.copy()
    pulse = generated.pulses.copy()
    generated.plan.events[0].energy_j = 1.6
    with pytest.raises(ModalEnergyError, match="allowance"):
        _summary(renderer, measured, generated)
    np.testing.assert_array_equal(generated.pulses, pulse)
    np.testing.assert_array_equal(
        generated.direct_transient.events[0].pressure, before)


def test_malformed_pulse_does_not_enter_force_or_direct_audit(native_lib):
    renderer = _renderer(native_lib)
    faulty = _item([np.nan])
    _source(faulty, 5.)
    good = _item([1.])
    data = _audit(renderer, faulty, good)
    assert data["impact_diagnostics"][0]["prepared_index"] == 0
    assert data["impact_clusters"] == _summary(renderer, good)


def test_offset_pulse_spans_match_the_combined_drive(native_lib):
    renderer = _renderer(native_lib)
    shared = object()
    first = _item([1., 1.], shared=shared, collision="hit")
    second = _item([2., 2., 2.], time=1, shared=shared, collision="hit")
    reference = _summary(renderer, _item([1., 3., 2., 2.]))
    for pair in ((first, second), (second, first)):
        work = _summary(renderer, *pair)["modal_work_j"]
        assert work == pytest.approx(reference["modal_work_j"])
