"""The authored ``assembly_impact`` entry and the plan it renders.

An authored assembly is one object with no sustained contact, so its plan is
the degenerate group: one member, one bank, and each event drives the port it
names. This module states that plan and its entry; the group renderer owns
the pressure, the empty second bank and the once-per-clip direct radiation.

One difference stays on purpose: this entry renders its modes and no direct
term, which is the pressure it has always stated. An authored assembly names
one body's faces, so the direct terms have no second contact to be coherent
with; the entry that gives them to every group is ``group_impact``.
"""
from __future__ import annotations

import math

import numpy as np

from ..material.si.catalog import resolve_si_material
from ..physics.graph.cache import compile_assembly
from ..physics.graph.port_signal import contact_row
from ..physics.group import (
    CompiledGroup,
    CompiledGroupPlan,
    Group,
    GroupDiagnostics,
    GroupObject,
    RoutedStrike,
)
from ..physics.impact import (
    CompiledImpactPlan,
    ImpactEvent,
    compile_two_body_impact_plan,
)


class AssemblyMixin:
    """Mechanism entry point for ``assembly_impact`` observations."""

    def _render_assembly_impact(self, obs):
        """Render the spec as its one degenerate group, modes alone."""
        return self._render_group_impact(obs, direct=False)


def group_plan(obs, events) -> CompiledGroupPlan:
    """The single group an authored assembly-spec observation states."""
    spec = obs.assembly_spec
    if spec is None:
        raise ValueError("group_impact requires an assembly_spec")
    compiled = compile_assembly(spec)
    member = GroupObject(spec.name or "body", spec, obs.mass_kg)
    records = tuple(_contact(event) for event in events)
    pickups, routed = _drives(compiled, member.id, records)
    group = Group(member.id, (member,))
    return CompiledGroupPlan(
        (CompiledGroup(group, compiled, pickups),),
        records,
        routed,
        GroupDiagnostics(1, 0, len(records), (), ()),
    )


def impact_plan(renderer, obs, events) -> CompiledImpactPlan:
    """The per-event contact law of an authored observation's strikes."""
    a, b, _ = renderer._contact_geometry(obs)
    mat_a = a.material_prior or resolve_si_material(a.material)
    mat_b = b.material_prior or resolve_si_material(b.material)
    impacts = [_impact_event(event, obs.mass_kg) for event in events]
    return compile_two_body_impact_plan(
        mat_a,
        mat_b,
        a,
        b,
        impacts,
        contact_kd=obs.contact_kd,
        pair_contact_radius_m=obs.reduced_contact_radius_m,
        pair_damping_scale=obs.source_damping_scale,
    )


def _contact(event) -> object:
    if event.contact is None:
        raise ValueError("Every group event needs a contact record")
    return event.contact


def _drives(compiled, group_id: str, records) -> tuple:
    """The rows each event drives and the group's per-event pickups."""
    pickups = np.zeros((len(records), compiled.bank.frequency_hz.size))
    routed = []
    for index, record in enumerate(records):
        row, sign = contact_row(compiled, record)
        pickups[index] = sign * compiled.bank.per_event_pickup_gains[row]
        routed.append(
            RoutedStrike(index, group_id, ((row, sign),))
        )
    return pickups, tuple(routed)


def _impact_event(event, mass_kg: float) -> ImpactEvent:
    speed = event.v_impact_m_s or 0.0
    if speed <= 0.0 and event.energy_j > 0.0:
        speed = _approach_speed(event.energy_j, mass_kg)
    return ImpactEvent(
        event.time_s,
        speed,
        (event.rel_dx_m, event.rel_dy_m, event.rel_dz_m),
        event.energy_j,
        contact_kd=event.contact_kd,
        measured_load=event.measured_load,
        load_intervals=event.load_intervals,
        position_m=event.position_m,
    )


def _approach_speed(energy_j, mass_kg: float) -> float:
    if energy_j <= 0.0 or mass_kg <= 0.0:
        return 0.0
    return math.sqrt(2.0 * energy_j / mass_kg)
