"""Impact checkpoint, transfer, and direct-energy contracts."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from test_friction_render import _bank, _cross_plan, _renderer
from test_native_parity import native_lib  # noqa: F401
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.contact_record import ContactRecord
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.render import modal_energy_impacts
from sensetwin.sensors.audio.pbr_engine.render.friction_prepared import (
    _owner_map,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
    ModalEnergyError, empty_audit,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy_impacts import (
    _ModalRecord, _event_energy, _forcing_clusters, _pulse_drive, _pulse_span,
    _require_global_cluster,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy_objects import (
    OwnerMap,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import PbrJobKind


def test_impact_pulse_drive_uses_pickup_gains_with_distinct_mode_count():
    bank = ModalBank(
        np.array([1000.0, 2000.0]), np.array([0.2, 0.2]), np.ones(2),
        np.array([1.0, 1.0]), np.array([[2.0, 3.0]]), ("mode_a", "mode_b"),
        np.array([0.01, 0.01]), radiation_resistance=np.array([0.1, 0.1]),
    )
    prepared = SimpleNamespace(
        pulses=np.array([[0.0, 3.0, 0.0, 0.0]]), n=4800, seating=np.ones(4800),
        impact=SimpleNamespace(contacts=(SimpleNamespace(time_s=0.001),)),
    )
    drive = _pulse_drive(bank, prepared)
    at = int(np.floor(0.001 * SR)) + 1
    assert drive.shape == (2, 4800)
    assert np.all(drive[:, :at] == 0.0)
    np.testing.assert_array_equal(drive[:, at], [6.0, 9.0])
    assert np.all(drive[:, at + 1:] == 0.0)
    start, sparse = _pulse_span(bank, ((at, at + 1),), prepared)
    assert start == at and sparse.shape == (2, 1)


def test_event_clusters_merge_only_genuinely_overlapping_forcing():
    prepared = SimpleNamespace(
        pulses=np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]]), n=10,
        impact=SimpleNamespace(contacts=(
            SimpleNamespace(time_s=0.0), SimpleNamespace(time_s=1.0 / SR))),
    )
    assert _forcing_clusters((prepared,), 10) == [(((0, 0), (0, 1)), 0, 2)]


def test_event_clusters_merge_same_onset_with_zero_first_extent():
    prepared = SimpleNamespace(
        pulses=np.array([[0.0, 0.0], [0.0, 1.0]]), n=10,
        impact=SimpleNamespace(contacts=(
            SimpleNamespace(time_s=0.0), SimpleNamespace(time_s=0.0))),
    )
    assert _forcing_clusters((prepared,), 10) == [(((0, 0), (0, 1)), 0, 2)]


def test_owner_map_reads_real_compiled_group_payload():
    impact = SimpleNamespace(plan=_cross_plan())
    owners = _owner_map((), (impact,))
    assert owners.label(("A",)) == "A"
    assert owners.label(("B",)) == "B"


def test_direct_contact_cluster_allowance_uses_compiled_energy():
    record = ContactRecord(
        0.0, "A.plate.p0", "B.plate.p0", (0.0, 0.0, 1.0),
        impulse_ns=2.0, duration_s=0.001, peak_force_n=2000.0)
    compiled = SimpleNamespace(
        time_s=0.0, mass_eff_kg=0.5, velocity_m_s=4.0)
    prepared = SimpleNamespace(
        plan=replace(_cross_plan(), events=(record,)),
        impact=SimpleNamespace(contacts=(compiled,)),
        pulses=np.array([[1.0, 1.0]]), n=2,
    )
    modal = _ModalRecord(prepared, work={"A": {0: 0.0, 2: 4.0}},
                         event_owners={0: {"A"}})
    _require_global_cluster((modal,), ((0, 0),), 0, 2, {})


def test_collision_work_includes_prior_impact_checkpoints():
    contact = SimpleNamespace(time_s=0.0, mass_eff_kg=1.0, velocity_m_s=2.0)
    prepared = SimpleNamespace(
        plan=SimpleNamespace(events=(SimpleNamespace(energy_j=1.0),)),
        impact=SimpleNamespace(contacts=(contact,)),
        pulses=np.array([[1.0, 1.0]]), n=2,
    )
    modal = _ModalRecord(prepared, work={"A": {0: 0.0, 1: 4.0, 2: 6.0}},
                         event_owners={0: {"A"}})
    with pytest.raises(ModalEnergyError, match="allowance"):
        _require_global_cluster((modal,), ((0, 0),), 1, 2, {})


def test_opposite_owner_work_cannot_cancel_allowance_use():
    contact = SimpleNamespace(time_s=0.0, mass_eff_kg=1.0, velocity_m_s=2.0)
    prepared = SimpleNamespace(
        plan=SimpleNamespace(events=(SimpleNamespace(energy_j=1.0),)),
        impact=SimpleNamespace(contacts=(contact,)),
        pulses=np.array([[1.0, 1.0]]), n=2,
    )
    modal = _ModalRecord(
        prepared, work={"A": {0: 0.0, 2: 2.0}, "B": {0: 0.0, 2: -2.0}},
        event_owners={0: {"A", "B"}})
    with pytest.raises(ModalEnergyError, match="allowance"):
        _require_global_cluster((modal,), ((0, 0),), 0, 2, {})


def test_same_sign_owner_work_is_counted_once_per_owner():
    contact = SimpleNamespace(time_s=0.0, mass_eff_kg=1.0, velocity_m_s=2.0)
    prepared = SimpleNamespace(
        plan=SimpleNamespace(events=(SimpleNamespace(energy_j=1.0),)),
        impact=SimpleNamespace(contacts=(contact,)),
        pulses=np.array([[1.0, 1.0]]), n=2,
    )
    modal = _ModalRecord(
        prepared, work={"A": {0: 0.0, 2: 0.75}, "B": {0: 0.0, 2: 0.75}},
        event_owners={0: {"A", "B"}})
    with pytest.raises(ModalEnergyError, match="allowance"):
        _require_global_cluster((modal,), ((0, 0),), 0, 2, {})


def test_disjoint_impact_checkpoints_do_not_leak_across_spans():
    bank = SimpleNamespace(frequency_hz=np.array([1.0]),
                           per_event_pickup_gains=np.ones((1, 1)))
    prepared = SimpleNamespace(
        plan=SimpleNamespace(events=(SimpleNamespace(energy_j=10.0),)),
        impact=SimpleNamespace(contacts=(SimpleNamespace(time_s=0.0),)))
    records = [_ModalRecord(prepared)]
    totals = {}
    summaries = ((empty_audit(), np.array([0.0, 3.0, 3.0, 3.0])),
                 (empty_audit(), np.array([0.0, 0.0, 0.0, 7.0])))
    with patch.object(modal_energy_impacts, "run_audits",
                      side_effect=[[result] for result in summaries]):
        for start in (0, 5):
            modal_energy_impacts._audit_group(
                None, "A", bank, [(0, start, np.ones((1, 2)))],
                (0, 2, 5, 7), totals, records[0].work)
    assert records[0].work["A"] == {0: 0.0, 2: 3.0, 5: 3.0, 7: 10.0}


def test_direct_row_merges_disjoint_forcing_allowances_and_debits_once():
    contacts = (SimpleNamespace(time_s=0.0),
                SimpleNamespace(time_s=10.5 / SR))
    pulses = np.zeros((2, 20))
    pulses[0, 0] = 1.0
    pulses[1, 0] = 1.0
    prepared = SimpleNamespace(
        plan=SimpleNamespace(events=tuple(
            SimpleNamespace(energy_j=6.0) for _contact in contacts)),
        impact=SimpleNamespace(contacts=contacts), pulses=pulses, n=20)
    record = _ModalRecord(
        prepared, work={"A": {0: 0.0, 1: 0.0, 10: 0.0, 11: 0.0}},
        event_owners={0: {"A"}, 1: {"A"}})
    row = (0, ((0, 0), (0, 1)), "A", None, 5.0)
    with patch.object(modal_energy_impacts, "_require_cluster_work") as check:
        modal_energy_impacts._require_global_clusters((record,), (row,), 20)
    check.assert_called_once_with(5.0, 12.0)


def test_none_seating_is_unit_but_nonunit_seating_is_rejected():
    from sensetwin.sensors.audio.pbr_engine.render import (
        modal_energy_impact_drives as drives,
    )
    drives._require_seating(SimpleNamespace(seating=None))
    drives._require_seating(SimpleNamespace(seating=np.ones(4)))
    with pytest.raises(ModalEnergyError, match="unit seating"):
        drives._require_seating(SimpleNamespace(seating=np.zeros(4)))


def test_overlapping_bank_checkpoints_hold_final_work_after_each_end():
    bank = SimpleNamespace(frequency_hz=np.array([1.0]),
                           per_event_pickup_gains=np.ones((1, 1)))
    prepared = SimpleNamespace(
        plan=SimpleNamespace(events=(SimpleNamespace(energy_j=10.0),)),
        impact=SimpleNamespace(contacts=(SimpleNamespace(time_s=0.0),)))
    record = _ModalRecord(prepared)
    summaries = ((empty_audit(), np.array([0.0, 1.0, 2.0, 2.0])),
                 (empty_audit(), np.array([0.0, 0.0, 3.0, 6.0])))
    with patch.object(modal_energy_impacts, "run_audits",
                      side_effect=[[result] for result in summaries]):
        for start in (0, 5):
            modal_energy_impacts._audit_group(
                None, "A", bank, [(0, start, np.ones((1, 10)))],
                (0, 5, 10, 15), {}, record.work)
    assert record.work["A"] == {0: 0.0, 5: 1.0, 10: 5.0, 15: 8.0}


def test_shared_work_map_is_read_once_for_later_prepared_cluster():
    shared = {"A": {0: 0.0, 2: 3.0, 5: 0.0, 7: 7.0}}
    first = SimpleNamespace(pulses=np.ones((1, 2)), n=7,
                            impact=SimpleNamespace(contacts=(
                                SimpleNamespace(time_s=0.0),)))
    second = SimpleNamespace(pulses=np.ones((1, 2)), n=7,
                             impact=SimpleNamespace(contacts=(
                                 SimpleNamespace(time_s=5.0 / SR),)))
    records = [_ModalRecord(first, work=shared), _ModalRecord(second,
                                                               work=shared)]
    used = modal_energy_impacts._modal_cluster_work(
        records, ((1, 0),), 5, 7, "A")
    assert used == 7.0


def test_short_measured_load_uses_bounded_local_tail():
    from sensetwin.sensors.audio.pbr_engine.render import (
        modal_energy_impact_direct as direct,
    )
    contact = SimpleNamespace(time_s=0.0, measured_load=(1.0, 0.001, 1.0),
                              law=SimpleNamespace(tau_c_s=0.0))
    radiation = SimpleNamespace(event_index=0, contact=contact,
                                sources=(), force=np.ones(1))
    prepared = SimpleNamespace(
        direct=True, radiation=(SimpleNamespace(punch_mass_kg=0.0),
                                (radiation,)),
        impact=SimpleNamespace(contacts=(contact,)))
    bank = SimpleNamespace(rt60_s=np.array([0.2]))
    with patch.object(direct, "_driven_info",
                      return_value=(contact, bank, 0.001)):
        spans = direct._direct_event_spans((prepared,), 100000)
    assert spans[0][1] == 48 + 48 + 9600
    assert spans[0][1] < 100000


def test_shared_bank_across_prepared_is_audited_once_coherently():
    bank = _bank()
    items = []
    for _index in range(2):
        contact = SimpleNamespace(time_s=0.0)
        items.append(SimpleNamespace(
            direct=False, radiation=None, seating=np.ones(1),
            pulses=np.ones((1, 1)), n=1,
            plan=SimpleNamespace(events=(SimpleNamespace(energy_j=10.0),)),
            impact=SimpleNamespace(contacts=(contact,))))
    group = ("A", bank, [(0, 0, np.ones((1, 1))),
                         (1, 0, np.ones((1, 1)))])
    with patch.object(modal_energy_impacts, "_global_impact_groups",
                      return_value=(group,)), patch.object(
                          modal_energy_impacts, "_register_events"
                      ), patch.object(
                          modal_energy_impacts, "run_audits",
                          return_value=[(empty_audit(),
                                         np.zeros(2))]) as audit:
        metadata = modal_energy_impacts.audit_impacts(None, items, 1)
    assert audit.call_count == 1
    np.testing.assert_array_equal(audit.call_args.args[1][0][1], [[2.0]])
    assert metadata["modal_energy"]["A"]["input_work_j"] == 0.0


def test_impact_checkpoint_groups_submit_one_ordered_native_batch(native_lib):
    renderer = _renderer(native_lib)
    bank = _bank()
    groups = (("A", bank, [(0, 0, np.ones((1, 2)))]),
              ("B", bank, [(0, 1, np.full((1, 2), 2.0))]))
    totals, work = {}, {}
    with patch.object(renderer.native_batch, "run",
                      wraps=renderer.native_batch.run) as run:
        modal_energy_impacts._audit_modal_groups(
            renderer, groups, (0, 2), totals, work)
    assert run.call_count == 1
    jobs = run.call_args.args[0]
    assert [job.kind for job in jobs] == [
        int(PbrJobKind.FORCED_CHECKPOINTS)] * 2
    assert list(totals) == ["A", "B"]
    assert list(work) == ["A", "B"]


def test_event_energy_prefers_declared_wrapper_energy():
    record = ContactRecord.measured(0.0, (2.0, 0.001, 2000.0))
    event = SimpleNamespace(energy_j=0.125, contact=record)
    prepared = SimpleNamespace(
        plan=SimpleNamespace(events=(event,)),
        impact=SimpleNamespace(contacts=(SimpleNamespace(
            mass_eff_kg=1.0, velocity_m_s=10.0),)),
    )
    assert _event_energy(prepared, 0) == 0.125
