"""Prescribed and generated forces coexist without shared allowances."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from sensetwin.sensors.audio.pbr_engine.render import modal_energy_impacts
from sensetwin.sensors.audio.pbr_engine.render.friction import (
    render_prepared_raw,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
    ModalEnergyError, empty_audit,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy_objects import (
    OwnerMap, source_key,
)

import numpy as np
import pytest

from test_friction_render import _renderer, _source, _prepare, _observation
from test_group_contact_law import _single
from test_native_parity import native_lib
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.physics.group.contact_law import (
    compile_group_contact_law,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.drive import (
    driven_pickups,
)
from sensetwin.sensors.audio.pbr_engine.render.group_prepared import (
    prepare_group_render,
)


@pytest.mark.parametrize("impulse", [0., .02])
def test_measured_group_impulse_ignores_rigid_energy(native_lib, impulse):
    plan, events, _, strike = _single()
    record = replace(strike, impulse_ns=impulse, duration_s=.002,
                     peak_force_n=1000. * impulse)
    plan = replace(plan, events=(record,))
    event = replace(events[0], energy_j=0., contact=record)
    impact = compile_group_contact_law(plan, (event,))
    renderer = _renderer(native_lib)
    prepared = prepare_group_render(renderer, plan, impact, 4096, seed=1)
    assert prepared.pulses.sum() / SR == pytest.approx(impulse)
    for group, bank in zip(plan.groups, prepared.banks):
        np.testing.assert_array_equal(bank.per_event_pickup_gains,
                                      group.pickups)
    pcm, _ = prepared.render_raw(renderer)
    assert bool(np.any(pcm)) == bool(impulse)


def test_simultaneous_pickups_preserve_full_amplitude():
    contact = replace(_single()[2].contacts[0], drive_scale=1.)
    measured = replace(contact, measured_load=(1., .01, 200.))
    gains = np.full((2, 1), 100.)
    group = SimpleNamespace(group=SimpleNamespace(id="a"), pickups=gains)
    plan = SimpleNamespace(groups=(group,))
    impact = SimpleNamespace(contacts=(measured, contact))
    rows = driven_pickups(plan, impact)["a"]
    np.testing.assert_array_equal(rows, np.full((2, 1), 100.))


@pytest.mark.parametrize("signed", [True, False])
def test_spin_keeps_zero_sliding_power_traction(native_lib, signed):
    source = _source(force=3., power=0.)
    if signed:
        source = replace(source, signed_traction_n=
                         source.tangential_force_world_n,
                         tangential_force_world_n=None)
    renderer = _renderer(native_lib)
    pure = _prepare(renderer, _observation((source,))).sources[0]
    spin = np.full(2, 1.e-4)
    mixed = replace(source, power_w=spin, spin_power_w=spin,
                    rolling_power_w=np.zeros(2),
                    rolling_speed_rad_s=np.zeros(2),
                    spin_speed_rad_s=np.full(2, 15.))
    item = _prepare(renderer, _observation((mixed,))).sources[0]
    assert item.scale == 1.
    for bank, baseline in zip(item.banks, pure.banks):
        texture = bank.drive - baseline.drive
        assert 0 < np.linalg.norm(texture) < np.linalg.norm(baseline.drive)


def test_prescribed_load_cannot_cover_generated_overdraw():
    from types import SimpleNamespace as Row
    from sensetwin.sensors.audio.pbr_engine.render.impact_work import (
        generated_clusters,
    )
    _ModalRecord = modal_energy_impacts._ModalRecord

    events = (Row(time_s=0., measured_load=(1., .01, 200.)),
              Row(time_s=0., measured_load=None, energy_j=.01))
    prepared = Row(impact=Row(contacts=events), pulses=np.ones((2, 2)),
                   n=2, plan=Row(events=events))
    record = _ModalRecord(prepared, valid={0: 100., 1: .01})
    external = (0, ((0, 0),), "A", None, 1000.)
    generated = (0, ((0, 1),), "A", None, .02)
    summary = generated_clusters((), [record], [external], 2)
    assert summary["allowance_j"] == pytest.approx(.01)
    with pytest.raises(ModalEnergyError, match="allowance"):
        generated_clusters((), [record], [external, generated], 2)


def test_opposed_traction_uses_shared_motion(native_lib):
    a = _source("a", force=3., power=0.)
    b = _source("b", force=-1., power=0.)
    plan = _prepare(_renderer(native_lib), _observation((a, b)))
    work = sorted(row["input_work_j"]
                  for row in plan.meta["source_energy"].values())
    assert work[0] < 0. < work[1]
    assert work[1] == pytest.approx(-3 * work[0])


def test_audit_rejects_excess_without_touching_direct_pressure():
    from sensetwin.sensors.audio.pbr_engine.render.impact_transient import (
        ImpactTransientInput, build_impact_transient,
    )
    from sensetwin.sensors.audio.pbr_engine.render.impact_transient import (
        _FULL_FIELD_SCALE,
    )

    pressure = np.array([0.0, 1.0, 0.0])
    pressure *= np.sqrt(0.3 / (_FULL_FIELD_SCALE*np.sum(pressure**2)))
    transient = build_impact_transient((ImpactTransientInput(
        1.0, ("steel",), (0., 0., 1.), (0., 0., 0.), 0., pressure),))
    contact = SimpleNamespace(time_s=0.0, port_b="A.element.p",
                              collision_id="shared")
    bank = SimpleNamespace(
        frequency_hz=np.array([100.0]), mass_kg=np.ones(1),
        rt60_s=np.ones(1), radiation_gain=np.ones(1),
        radiation_resistance=np.ones(1),
        per_event_pickup_gains=np.ones((1, 1)))
    compiled = SimpleNamespace(group=SimpleNamespace(
        members=(SimpleNamespace(id="A"),)))
    prepared = SimpleNamespace(
        plan=SimpleNamespace(groups=(compiled,),
                             events=(SimpleNamespace(energy_j=1.0,
                                                     contact=contact),)),
        banks=(bank,), direct_transient=transient, direct=True,
        pulses=np.ones((1, 2)), n=2, seating=np.ones(2),
        impact=SimpleNamespace(contacts=(contact,)))
    direct_audit = replace(
        empty_audit(), input_work=0.3, radiated=0.3,
        max_work=0.3, max_radiated=0.3)
    modal_audit = replace(
        empty_audit(), input_work=0.8, radiated=0.8,
        max_work=0.8, max_radiated=0.8)
    direct = ((0, ((0, 0),), "A", direct_audit, 0.3),)
    results = [(modal_audit, np.array([0.0, 0.8])),
               (empty_audit(), np.array([0.0, 0.0]))]
    owners = OwnerMap(())
    records = modal_energy_impacts._prepare_records((prepared,), owners)
    groups = modal_energy_impacts._impact_groups((prepared,), records, owners)
    work, totals = {}, {}
    with patch.object(modal_energy_impacts, "run_audits",
                      return_value=results[:1]):
        modal_energy_impacts._audit_modal_groups(
            None, groups, records, work, totals, owners)
    for record in records:
        record.work = work
    clusters = modal_energy_impacts._physical_clusters(records, 2, direct)
    debits = [{} for _cluster in clusters]
    for row in direct:
        modal_energy_impacts._debit_direct(row, clusters, debits, records)
    entries, start, stop, _pools = clusters[0]
    assert records[0].event_owners == {0: {"A"}}
    assert work == {"A": {0: 0.0, 2: 0.8}}
    assert debits == [{"A": 0.3}]
    assert modal_energy_impacts._positive_cluster_work(
        records, entries, start, stop) == pytest.approx(0.8)
    with patch.object(modal_energy_impacts, "_direct_audits_many",
        return_value=direct), patch.object(
                              modal_energy_impacts, "run_audits",
            return_value=results[:1]) as audit:
        with pytest.raises(ModalEnergyError, match="allowance"):
            modal_energy_impacts.audit_impacts(None, (prepared,), 2)
    assert audit.call_count == 1
    np.testing.assert_array_equal(prepared.direct_transient.events[0].pressure,
                                  pressure)


def test_short_measured_load_does_not_add_a_second_tail():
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
    assert not direct._direct_event_spans((prepared,), 100000)


def test_traction_is_independent_of_reported_power(native_lib):
    renderer = _renderer(native_lib)
    obs = _observation((_source(force=1.e6, power=1.e-6),))
    prepared = _prepare(renderer, obs)
    audio, meta = render_prepared_raw(renderer, prepared, False)
    source = meta["source_energy"][source_key(prepared.sources[0])]
    allowance = float(np.sum(prepared.sources[0].power_w)) / SR
    assert source["input_work_j"] > allowance
    assert source["scale"] == 1.0
    assert np.all(np.isfinite(audio))
