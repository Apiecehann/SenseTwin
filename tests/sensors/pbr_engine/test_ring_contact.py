"""A vessel rim can meet a scalar table face as one distributed contact."""
from __future__ import annotations

import numpy as np
import pytest

import group_cases as cases
from sensetwin.sensors.audio.pbr_engine.core.contact_record import ContactRecord
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    JunctionSpec,
    PortSpec,
    compile_assembly,
    vessel_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import compile_group_plan
from sensetwin.sensors.audio.pbr_engine.physics.group.model import GroupObject


def _table():
    element = ElementSpec(
        "top", "plate", "hardwood", (0.30, 0.30, 0.004),
        thickness_m=0.004,
        ports=(PortSpec("hit", "point", radius_m=0.01),),
    )
    return AssemblySpec((element,), (), contact_ports=("top.hit",),
                        support_ports=("top.hit",))


def test_ring_contact_compiles_and_stays_passive():
    vessel = vessel_scene()
    table = _table()
    joint = JunctionSpec(
        "rim", "ring_contact", ("floor.ring", "top.hit"),
        stiffness_n_m=1.0e6, damping_ns_m=10.0,
    )
    spec = AssemblySpec(vessel.elements + table.elements,
                        vessel.junctions + (joint,),
                        contact_ports=vessel.contact_ports)
    bank = compile_assembly(spec).bank
    assert np.all(np.isfinite(bank.frequency_hz))
    assert np.all(bank.frequency_hz > 0.0)
    assert np.all(np.isfinite(bank.radiation_gain))


def test_group_compose_selects_ring_contact_for_a_rim_hold():
    vessel = GroupObject("vessel", vessel_scene(), 0.14)
    table = GroupObject("table", _table(), 1.0)
    hold = ContactRecord.sustained(
        0.0, 1.0, vessel.weight_n, port_a="vessel.floor.ring",
        port_b="table.top.hit", normal=(0.0, 0.0, -1.0),
    )
    objects = (vessel, table)
    plan = compile_group_plan(
        objects, (hold,), preloads=cases.measured_preloads(objects, (hold,)),
    )
    junctions = plan.groups[0].compiled.spec.junctions
    assert any(junction.kind == "ring_contact" for junction in junctions)
    assert np.all(np.isfinite(plan.groups[0].compiled.bank.frequency_hz))


def test_two_rings_are_not_a_scalar_contact():
    vessel = vessel_scene()
    table = _table()
    ring = PortSpec("ring", "ring", radius_m=0.10)
    table = AssemblySpec(
        table.elements + (ElementSpec(
            "other", "plate", "hardwood", (0.20, 0.20, 0.004),
            thickness_m=0.004, ports=(ring,)),),
        table.junctions,
    )
    joint = JunctionSpec("bad", "ring_contact",
                         ("floor.ring", "other.ring"),
                         stiffness_n_m=1.0e6)
    with pytest.raises(AssemblySpecError, match="one ring"):
        AssemblySpec(vessel.elements + table.elements,
                     vessel.junctions + (joint,))
