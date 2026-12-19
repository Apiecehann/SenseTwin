"""Work, surface motion and frame checks for the affine ball."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_warp,
)
from sensetwin.sensors.audio.pbr_engine.physics.face_value import value
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec, AssemblySpecError, ElementSpec, JunctionSpec, PortSpec,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.element_solid import (
    build_solid,
)
from sensetwin.sensors.audio.pbr_engine.render.point_wrench import (
    Projection, _located, _resolve, point_pickup,
)

R = .2
X, Y, Z = np.eye(3)
PORT = PortSpec("p", "point", (0., 0., R))
BALL = ElementSpec(
    "ball", "solid", "steel", (R,) * 3, boundary="free",
    solid_basis="sphere", rigid_body=True, vector_traction=True,
    ports=(PORT,),
)


def _pickup(model):
    mapping = model.vector_port_maps["p"]
    return mapping.columns @ mapping.frame.T


def test_line_of_centres_and_glancing_impacts():
    model = build_solid(BALL)
    pickup = _pickup(model)
    mass = model.total_mass_kg
    inertia = .4 * mass * R**2
    for force in (-Z, X - Z):
        drive = pickup @ force
        np.testing.assert_allclose(drive[:3] * np.sqrt(mass), force)
        moment = np.cross(R * Z, force)
        np.testing.assert_allclose(drive[3:6] * np.sqrt(inertia), moment)
        assert np.linalg.norm(drive[6:]) > 0.
    assert np.linalg.norm(pickup[6:] @ X) > 0.
    assert not np.any(model.K[:6])


def test_rolling_sliding_and_spin():
    model = build_solid(BALL)
    pickup = _pickup(model)
    mass = model.total_mass_kg
    velocity = np.zeros(12)
    velocity[:3] = np.sqrt(mass) * X
    assert velocity @ pickup @ -X == pytest.approx(-1.)
    velocity[3:6] = -np.sqrt(.4 * mass) * Y
    np.testing.assert_allclose(velocity @ pickup, 0., atol=1.e-14)
    velocity[3:6] += Z
    np.testing.assert_allclose(velocity @ pickup, 0., atol=1.e-14)


def test_shear_and_dilation_energy():
    model = build_solid(BALL)
    mat = model.material
    volume = 4 * np.pi * R**3 / 3
    mu = mat.youngs_pa / (2 * (1 + mat.poisson))
    expected = np.array([2 * mu] * 5 + [3 * mat.bulk_modulus_pa])
    masses = np.array([m.value for m in model.modal_inertia[6:]])
    np.testing.assert_allclose(masses, mat.density_kg_m3 * volume / 5)
    np.testing.assert_allclose(np.diag(model.K)[6:] * masses * R**2,
                               volume * expected)


def test_radiation_matches_arbitrary_point():
    unit = np.array([2., -1., 2.]) / 3
    port = replace(PORT, position=tuple(R * unit), normal=tuple(unit))
    model = build_solid(replace(BALL, ports=(port,)))
    for i, face in enumerate(model.faces):
        expected = value(face, R * unit)
        raw = model.aperture.shape(i, R * unit[None, :])
        assert raw[0] == pytest.approx(expected)
        mass = model.modal_inertia[i].value
        assert model.port_maps["p"][i, 0] == pytest.approx(
            expected / np.sqrt(mass))


def test_moving_point_assembled_work(monkeypatch):
    monkeypatch.setattr(radiation_warp, "dispatch_nodes", lambda *a: False)
    compiled = compile_assembly(AssemblySpec((BALL,), ()))
    base, sample = _resolve(compiled, "ball.p", None)
    point = X * R
    origin, linear, angular = _located(base, sample, point)
    actual = point_pickup(point, origin, linear, angular)
    assert len(actual) >= 5
    port = replace(PORT, position=tuple(point), normal=tuple(X),
                   direction=tuple(Y))
    direct = _pickup(build_solid(replace(BALL, ports=(port,))))
    rows, = compiled.radiation_source.blocks
    np.testing.assert_allclose(actual, rows.T @ direct, atol=1.e-14)
    force = Y - X
    rate = np.arange(1, len(actual) + 1)
    assert rate @ actual @ force == pytest.approx(
        force @ direct.T @ (rows @ rate))
    with pytest.raises(ValueError, match="on the sphere"):
        _located(base, sample, np.zeros(3))


def test_measured_couple_is_added_once():
    model = build_solid(BALL)
    inertia = .4 * model.total_mass_kg * R**2
    angular = np.zeros((12, 3))
    angular[3:6] = np.eye(3) / np.sqrt(inertia)
    side = (R * Z, _pickup(model), angular)
    projection = Projection(SimpleNamespace(status="full"), R * Z, Z,
                            np.eye(3), ((0, side), (1, side)))
    load = np.r_[X - Z, .03 * Z][:, None]
    (_, first), (_, second) = projection.drives(load)
    moment = first.friction[3:6, 0] * np.sqrt(inertia)
    np.testing.assert_allclose(moment, R * Y + .03 * Z)
    np.testing.assert_allclose(first.friction, -second.friction)
    assert not first.normal[3:6].any()


def test_posed_supported_sphere(monkeypatch):
    monkeypatch.setattr(radiation_warp, "dispatch_nodes", lambda *a: False)
    spring = JunctionSpec("s", "support", ("ball.p",),
                          stiffness_n_m=1.e8, damping_ns_m=1.)
    bank = compile_assembly(AssemblySpec((BALL,), (spring,)))
    q = np.sqrt(.5)
    pose = (1., 2., 3., 0., q, 0., q)
    motion = SimpleNamespace(sources={"ball": (pose, pose)})
    rotation = np.array([-Z, Y, X]).T
    base, sample = _resolve(bank, "ball.p", motion)
    point = pose[:3] + rotation @ (Y * R)
    side = _located(base, sample, point)
    actual = point_pickup(point, *side)
    port = replace(PORT, position=tuple(Y * R), normal=tuple(Y))
    direct = _pickup(build_solid(replace(BALL, ports=(port,))))
    rows, = bank.radiation_source.blocks
    assert np.linalg.norm(rows[:3]) > 0.
    expected = rows.T @ direct @ rotation.T
    np.testing.assert_allclose(actual, expected, atol=1.e-14)


@pytest.mark.parametrize("changes", [
    dict(ports=(replace(PORT, kind="area"),)),
    dict(ports=(replace(PORT, position=(0., 0., 0.)),)),
    dict(ports=(replace(PORT, normal=tuple(X)),)),
    dict(ports=(replace(PORT, radius_m=.01),)),
    dict(ports=(replace(PORT, direction=tuple(Z)),)),
    dict(rigid_mass_kg=1.), dict(material="hardwood"),
    dict(max_modes=5), dict(boundary="clamped"),
])
def test_unsupported(changes):
    with pytest.raises(AssemblySpecError):
        build_solid(replace(BALL, **changes))
