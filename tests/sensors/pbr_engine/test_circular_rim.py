"""Circular rim harmonics are lazy, regular and independently sampled."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    PortSpec,
    compile_assembly,
    vessel_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import circular_boundary
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)


def _disk(boundary="simply_supported", named=False):
    spec = ElementSpec(
        "floor", "plate", "aluminum", (0.036, 0.036, 0.0005),
        boundary=boundary, thickness_m=0.0005, planform="circular",
        ports=(PortSpec("ring", "ring", radius_m=0.036, samples=16),
               PortSpec("rim", "point", position=(0.036, 0.0, 0.0))),
        max_modes=2, rim_orders=(2, 3, 4, 5, 6),
    )
    return spec, build_component(spec, frozenset({"ring"}) if named else ())


@pytest.mark.parametrize("boundary", ["simply_supported", "clamped"])
def test_radial_lift_satisfies_its_rim_condition(boundary):
    mat = resolve_si_material("aluminum")
    radius = 0.036
    for order in range(2, 7):
        value = circular_boundary.radial_lift(
            order, boundary, mat.poisson, 1.0)
        assert value == pytest.approx(1.)
        first, second = circular_boundary._radial_derivatives(
            order, boundary, mat.poisson, radius, 1.0
        )
        if boundary == "clamped":
            assert float(first) == pytest.approx(0.0, abs=1.0e-12)
        else:
            moment = float(second + mat.poisson * (
                first / radius - order ** 2 / radius ** 2
            ))
            assert moment == pytest.approx(0.0, abs=1.0e-9)


def test_a_named_ring_adds_five_positive_independent_coordinates():
    _, bare = _disk()
    _, named = _disk(named=True)
    assert named.M.shape[0] == bare.M.shape[0] + 5
    assert np.all(np.diag(named.M) > 0.0)
    assert np.all(np.diag(named.K) > 0.0)
    assert np.linalg.matrix_rank(named.port_maps["ring"][-5:]) == 5
    np.testing.assert_allclose(named.port_maps["rim"][-5:, 0],
                               named.port_maps["ring"][-5:, 0])


def test_an_unnamed_circular_plate_keeps_its_bank():
    spec, bare = _disk()
    scene = AssemblySpec((spec,), ())
    bank = compile_assembly(scene).bank
    assert bank.frequency_hz.size == bare.M.shape[0]
    assert np.all(np.isfinite(bank.radiation_gain))


def test_vessel_rings_use_enough_samples_to_avoid_aliasing():
    spec = vessel_scene()
    wall = spec.elements[0]
    floor = spec.elements[1]
    orders = floor.rim_orders
    assert orders == tuple(range(2, max(orders) + 1))
    samples = wall.ports[0].samples
    assert samples == floor.ports[0].samples
    assert samples > 2 * max(orders)
    theta = np.arange(samples) * (2 * np.pi / samples)
    basis = np.cos(np.outer(orders, theta))
    np.testing.assert_allclose(
        2 * basis @ basis.T / samples, np.eye(len(orders)), atol=1.e-12)
    joint = spec.junctions[0]
    assert joint.kind == "glue"
    assert joint.ports == ("floor.ring", "wall.bottom")
