"""Vector-traction face ports retain the family's radiating modal pickup."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    JunctionSpec,
    PortSpec,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.traction import (
    oriented_normal_column,
)


@pytest.mark.parametrize(("normal", "axis"), [
    ((1.0, 0.0, 0.0), 0),
    ((-1.0, 0.0, 0.0), 0),
    ((0.0, 1.0, 0.0), 1),
    ((0.0, -1.0, 0.0), 1),
    ((0.0, 0.0, 1.0), 2),
    ((0.0, 0.0, -1.0), 2),
])
def test_normal_column_keeps_bulk_on_every_physical_face(normal, axis):
    port = PortSpec("p", "point", normal=normal)
    base = np.arange(1.0, 5.0)[:, None]
    expected = base * normal[axis]
    np.testing.assert_array_equal(
        oriented_normal_column(port, base), expected)
    np.testing.assert_array_equal(
        oriented_normal_column(port, base, include_bulk=False),
        np.zeros_like(base))


def _face_port(axis, sign):
    position = tuple(sign * extent if index == axis else 0.0
                     for index, extent in enumerate((0.025, 0.025, 0.02)))
    normal = tuple(float(sign if index == axis else 0.0)
                   for index in range(3))
    direction = tuple(float(index == (axis + 1) % 3)
                      for index in range(3))
    return PortSpec(
        f"face_{sign}{axis}", "point", position=position, normal=normal,
        direction=direction, radius_m=0.001)


def _face_ports():
    return tuple(_face_port(axis, sign)
                 for axis in range(3) for sign in (-1, 1))


def test_y_face_impact_drives_a_radiating_block_mode():
    ports = _face_ports()
    element = ElementSpec(
        "support.block", "solid", "hardwood", (0.05, 0.05, 0.04),
        boundary="free", ports=ports, max_modes=42,
        rigid_body=True, vector_traction=True,
    )
    spec = AssemblySpec(
        (element,), (),
        contact_ports=tuple(f"support.block.{port.id}" for port in ports),
        support_ports=tuple(f"support.block.{port.id}" for port in ports),
    )
    bank = compile_assembly(spec).bank
    pickup = bank.per_event_pickup_gains[2]
    readout = bank.radiation_source.gain((0.22, -0.38, 0.28))
    radiating = (pickup != 0.0) & (np.abs(readout) > 1.0e-12)
    assert np.count_nonzero(radiating) >= 10


@pytest.mark.parametrize("axis", [0, 1])
def test_side_face_contact_excites_radiating_rigid_translation(axis):
    def block(name, sign):
        position = tuple(sign * 0.01 if index == axis else 0.0
                         for index in range(3))
        normal = tuple(float(sign if index == axis else 0.0)
                       for index in range(3))
        direction = tuple(float(index == (axis + 1) % 3)
                          for index in range(3))
        port = PortSpec(
            "p", "point", position=position, normal=normal,
            direction=direction, radius_m=0.001)
        return ElementSpec(
            name, "solid", "steel", (0.02, 0.02, 0.02),
            boundary="free", ports=(port,), max_modes=1,
            rigid_body=True, vector_traction=True)

    contact = JunctionSpec(
        "contact", "contact", ("a.block.p", "b.block.p"),
        stiffness_n_m=1.0e6, damping_ns_m=10.0,
        tangential_stiffness_n_m=1.0e5, tangential_damping_ns_m=2.0)
    spec = AssemblySpec(
        (block("a.block", 1), block("b.block", -1)), (contact,),
        contact_ports=("a.block.p", "b.block.p"))
    bank = compile_assembly(spec).bank
    driven = np.any(bank.per_event_pickup_gains != 0.0, axis=0)
    radiating = driven & (np.abs(bank.radiation_gain) > 1.0e-12)
    assert np.any(radiating)
    assert np.all(bank.radiation_resistance[radiating] > 0.0)
