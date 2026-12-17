"""Collision-local allowance, isolation, identity and checkpoint contracts."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from test_friction_render import _bank, _cross_plan, _renderer
from test_native_parity import native_lib  # noqa: F401
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)
from sensetwin.sensors.audio.pbr_engine.render import modal_energy_impacts
from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
    ModalEnergyError, empty_audit,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy_objects import (
    OwnerMap,
)


def _prepared(owner="A", *, energy=1.0, amplitude=None, collision=None,
              bank=None):
    plan = _cross_plan()
    index = 0 if owner == "A" else 1
    plan = replace(plan, groups=plan.groups[index:index + 1])
    contact = SimpleNamespace(time_s=0.0, collision_id=collision)
    event = SimpleNamespace(energy_j=energy, contact=contact)
    plan = replace(plan, events=(event,))
    bank = bank or replace(_bank(), per_event_pickup_gains=np.ones((1, 1)))
    amplitude = 4.0 * SR if amplitude is None else amplitude
    return SimpleNamespace(
        direct=False, radiation=None, seating=np.ones(1), banks=(bank,),
        plan=plan, pulses=np.array([[amplitude]]), n=1,
        impact=SimpleNamespace(contacts=(contact,)))


def _diagnostics(prepared):
    return modal_energy_impacts.audit_impacts(
        None, (prepared,), 1)["impact_diagnostics"]


def test_unrelated_overlap_cannot_fund_another_owner(native_lib):
    renderer = _renderer(native_lib)
    first, second = _prepared(), _prepared("B", amplitude=0.0)
    alone = modal_energy_impacts.audit_impacts(renderer, (first,), 1)
    combined = modal_energy_impacts.audit_impacts(renderer, (first, second), 1)
    for result in (alone, combined):
        cluster = result["impact_clusters"]
        assert cluster["cap_ok"]
        assert cluster["total_work_j"] <= (
            cluster["allowance_j"]
            + 64.0 * np.finfo(float).eps * cluster["allowance_j"])
    assert alone["impact_clusters"]["allowance_j"] == pytest.approx(1.0)
    assert combined["impact_clusters"]["allowance_j"] == pytest.approx(2.0)
    assert combined["impact_clusters"]["modal_work_j"] == pytest.approx(2.0)


def test_invalid_event_is_diagnosed_without_changing_valid_budget(native_lib):
    renderer = _renderer(native_lib)
    first = _prepared(amplitude=np.sqrt(2.0) * SR)
    second = _prepared("B", energy=np.nan, amplitude=3.0)
    alone = modal_energy_impacts.audit_impacts(renderer, (first,), 1)
    combined = modal_energy_impacts.audit_impacts(renderer, (first, second), 1)
    assert alone["modal_energy"] == combined["modal_energy"]
    assert combined["impact_diagnostics"] == [{
        "prepared_index": 1, "event_index": 0,
        "reason": "Impact event energy must be finite and nonnegative"}]


def test_same_collision_across_groups_has_one_allowance():
    first = _prepared(collision="c", amplitude=0.0)
    second = _prepared("B", collision="c", amplitude=0.0)
    records = tuple(modal_energy_impacts._ModalRecord(item, valid={0: 1.0})
                    for item in (first, second))
    entries = ((0, 0), (1, 0))
    assert modal_energy_impacts._cluster_allowance(records, entries) == 1.0
    second.plan.events[0].contact.collision_id = None
    assert modal_energy_impacts._cluster_allowance(records, entries) == 2.0


def test_checkpoint_specs_are_local_to_each_bank():
    items = tuple(_prepared(owner, amplitude=0.5) for owner in ("A", "B"))
    records = tuple(modal_energy_impacts._ModalRecord(item, valid={0: 1.0})
                    for item in items)
    groups = modal_energy_impacts._impact_groups(items, records, OwnerMap(()))
    specs = [modal_energy_impacts._group_spec(bank, segments, records)
             for _owner, bank, segments in groups]
    assert len(specs) == 2
    assert all(len(spec[4]) == 2 for spec in specs)


def test_owner_history_does_not_expand_current_component():
    first = SimpleNamespace(banks=(SimpleNamespace(
        owner="AB", members=("A", "B")),))
    second = SimpleNamespace(banks=(SimpleNamespace(
        owner="AC", members=("A", "C")),))
    owners = OwnerMap((first, second))
    assert owners.current_label(("B",)) == "B"
    assert owners.stable_label(("B",)) == "A|B|C"
    assert owners.label(("B",)) == "A|B|C"


def test_historical_connections_do_not_merge_current_budget_groups():
    items = (_prepared(), _prepared("B", amplitude=0.5))
    records = tuple(modal_energy_impacts._ModalRecord(item, valid={0: 1.0})
                    for item in items)
    owners = OwnerMap(())
    owners.register(("A", "B"))
    owners.register(("A", "C"))
    groups = modal_energy_impacts._impact_groups(items, records, owners)
    assert {group[0] for group in groups} == {"A", "B"}
    assert owners.stable_label(("A",)) == "A|B|C"


def test_render_owner_follows_transitive_current_connectivity():
    items = tuple(SimpleNamespace(banks=(SimpleNamespace(
        owner=members, members=members),)) for members in ("AB", "BC", "CD"))
    owners = OwnerMap(items)
    assert owners.current_label(("A",)) == "A"
    assert owners.label(("A",)) == "A|B|C|D"
    assert owners.label(("D",)) == "A|B|C|D"


def test_collision_id_is_optional_but_validated():
    ContactRecord.measured(0.0, None, collision_id="c")
    with pytest.raises(ValueError, match="collision_id"):
        ContactRecord.measured(0.0, None, collision_id="")


def test_native_descriptor_failure_remains_atomic(native_lib):
    renderer = _renderer(native_lib)
    bank = replace(_bank(), per_event_pickup_gains=np.ones((1, 1)))
    groups = (("A", bank, [(0, {0: (0, 1)})]),
              ("B", bank, [(1, {0: (0, 1)})]))
    records = tuple(modal_energy_impacts._ModalRecord(
        _prepared(owner, bank=bank), valid={0: 1.0})
        for owner in ("A", "B"))
    work, totals = {}, {}
    with patch.object(renderer.native_batch, "run",
                      side_effect=ValueError("native failure")):
        with pytest.raises(ModalEnergyError, match="native failure"):
            modal_energy_impacts._audit_modal_groups(
                renderer, groups, records, work, totals, OwnerMap(()))
    assert work == totals == {}
