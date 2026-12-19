"""Solid cylinder spectrum, surface work and point relocation."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec, AssemblySpecError, ElementSpec, JunctionSpec, PortSpec,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.element_rod import (
    build_rod,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.rod_ritz import solve
from sensetwin.sensors.audio.pbr_engine.physics.graph.rod_vector import (
    _field, _masses,
)
from sensetwin.sensors.audio.pbr_engine.render import point_wrench

L = .06
R = .025
WALL = PortSpec("p", "point", (.012, 0., R))
END = PortSpec("e", "point", (L/2, .015, 0.), (1., 0., 0.),
               direction=(0., 1., 0.))


def _rod(**changes):
    rod = ElementSpec(
        "r", "rod", "aluminum", (L, 2*R, 2*R), boundary="free",
        rigid_body=True, vector_traction=True, ports=(WALL, END),
    )
    return replace(rod, **changes)


def test_free_torsion_and_convergence():
    low = solve(L, R, .33, 12)[0]
    high = solve(L, R, .33, 12, 10)[0]
    np.testing.assert_allclose(np.sqrt(low / high), 1, rtol=.0004)
    # Exact SH solution u_theta = r sin(pi*x/L) at shear speed.
    expected = np.pi / L / np.sqrt(2 * (1 + .33))
    assert np.sqrt(low[0]) == pytest.approx(expected, rel=1e-8)
    assert solve(L, R, .33, 2)[0].size == 1


def _matrix(model, key):
    port = model.vector_port_maps[key]
    return port.columns @ port.frame.T


def test_mass_orthogonality_by_independent_volume_quadrature():
    waves, basis = solve(L, R, .33, 12)
    nodes, weights = np.polynomial.legendre.leggauss(10)
    angles = np.arange(20) * np.pi / 10
    x, r, a = np.meshgrid(nodes * L/2, (nodes + 1) * R/2, angles)
    xyz = np.array([x, r*np.cos(a), r*np.sin(a)]).reshape(3, -1).T
    weight = np.outer(weights, weights)[:, :, None] * r
    mass = np.pi * R**2 * L * 2700
    cell_mass = weight.ravel() * mass / weight.sum()
    masses = _masses(L, R, mass, len(waves))
    field = _field(basis, xyz) / np.sqrt(masses[:, None])
    gram = np.einsum("n,nic,njc->ij", cell_mass, field, field)
    np.testing.assert_allclose(gram, np.eye(len(masses)), atol=1e-9)


def test_surface_mass_and_rigid_energy():
    model = build_rod(_rod())
    mass = np.pi * R**2 * L * 2700
    assert model.total_mass_kg == pytest.approx(mass)
    aperture = model.aperture
    area = 2 * np.pi * R * (R + L)
    assert aperture.weights.sum() == pytest.approx(area)
    assert np.max(np.abs(aperture.shape(6, aperture.points))) < 1e-7
    impulse = np.array([.1, 1., .3])
    speed = _matrix(model, "p")[:6] @ impulse
    moment = np.cross(WALL.position, impulse)
    tilt = mass * (3 * R**2 + L**2) / 12
    inertia = np.array([mass * R**2 / 2, tilt, tilt])
    kinetic = impulse @ impulse / mass + moment @ (moment / inertia)
    assert speed @ speed == pytest.approx(kinetic)


def test_supported_moving_work():
    spec = _rod(max_modes=6)
    spring = JunctionSpec("s", "support", ("r.e",),
                          stiffness_n_m=1e5, damping_ns_m=1.)
    scene = AssemblySpec((spec,), (spring,), contact_ports=("r.p",))
    bank = compile_assembly(scene)
    base, sample = point_wrench._resolve(bank, "r.p", None)
    point = (-.011, .015, .02)
    side = point_wrench._located(base, sample, point)
    pickup = point_wrench.point_pickup(point, *side)
    moved = replace(WALL, position=point, normal=(0., .6, .8))
    model = build_rod(_rod(ports=(moved, END), max_modes=6))
    rows = bank.radiation_source.blocks[0]
    expected = rows.T @ _matrix(model, "p")
    np.testing.assert_allclose(pickup, expected, atol=1e-11)
    force = np.array([.1, .3, .7])
    rates = np.arange(len(pickup)) + 1
    assert rates @ pickup @ force == pytest.approx(force @ expected.T @ rates)
    with pytest.raises(AssemblySpecError):
        point_wrench._located(base, sample, (0., 0., 0.))


@pytest.mark.parametrize("changes", [
    dict(boundary="clamped"), dict(rigid_body=False),
    dict(dims_m=(.4, .05, .05)), dict(dims_m=(L, .05, .04)),
    dict(ports=(replace(WALL, position=(0., 0., 0.)),)),
    dict(ports=(replace(WALL, normal=(0., 1., 0.)),)),
    dict(ports=(replace(WALL, area_m2=.001),)),
])
def test_invalid_rod(changes):
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_rod(**changes),), ())
