"""Physical projection on the homogeneous circular plate."""
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.face_value import value
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec, AssemblySpecError, ElementSpec, JunctionSpec, PortSpec,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.element_plate import (
    build_plate,
)

R = 0.12
H = 0.004


def _point(name, x, y):
    return PortSpec(name, "point", position=(x, y, H / 2))


def _disk(**changes):
    spec = ElementSpec(
        "disk", "plate", "steel", (R, R, H), thickness_m=H,
        boundary="simply_supported", planform="circular",
        rigid_body=True, vector_traction=True,
        ports=(_point("centre", 0, 0), _point("rim", R, 0),
               _point("x", R / 2, 0), _point("y", 0, R / 2),
               PortSpec("area", "area", position=(0, 0, H / 2)),
               PortSpec("back", "point", position=(0, 0, -H / 2),
                        normal=(0, 0, -1))),
    )
    return replace(spec, **changes)


def _matrix(model, name):
    port = model.vector_port_maps[name]
    return port.columns @ port.frame.T


@pytest.mark.parametrize("boundary", ["clamped", "simply_supported"])
def test_disk_centre_rim_and_whole_face(boundary):
    model = build_plate(_disk(boundary=boundary))
    centre = model.port_maps["centre"][:, 0]
    rim = model.port_maps["rim"][:, 0]
    area = model.port_maps["area"][:, 0]
    assert np.all(centre[6:] > 0)
    assert not rim[6:].any()
    assert not centre[1:6].any()
    np.testing.assert_allclose(model.port_maps["back"][:, 0], -centre)
    face = model.aperture.modal
    weights = face.weights / face.weights.sum()
    means = [weights @ face.shape(i, face.points)
             for i in range(len(face.rows))]
    np.testing.assert_allclose(area[6:] / centre[6:], means)
    assert not area[1:6].any()


def test_rim_normal_matches_radiating_shape():
    model = build_plate(_disk())
    point = (R, 0, H / 2)
    raw = [value(face, point) for face in model.faces[:3]]
    masses = [inertia.value for inertia in model.modal_inertia[:3]]
    np.testing.assert_allclose(raw / np.sqrt(masses),
                               model.port_maps["rim"][:3, 0])


def test_dimensions_scale_disk_mass_and_frequency():
    model = build_plate(_disk())
    larger = build_plate(_disk(dims_m=(2 * R, 2 * R, H)))
    assert larger.total_mass_kg == pytest.approx(4 * model.total_mass_kg)
    np.testing.assert_allclose(larger.K * 16, model.K)


def test_force_torque_and_work_in_si():
    model = build_plate(_disk())
    mass = np.pi * R ** 2 * H * model.material.density_kg_m3
    assert model.total_mass_kg == pytest.approx(mass)
    tilt = mass * (3 * R ** 2 + H ** 2) / 12
    yaw = mass * R ** 2 / 2
    force = np.array([2.0, -4.0, 3.0])
    arm = np.array([R, 0, H / 2])
    matrix = _matrix(model, "rim")
    drive = matrix @ force
    np.testing.assert_allclose(drive[[3, 4, 0]] * np.sqrt(mass), force)
    torque = [-drive[2], drive[1], drive[5]]
    np.testing.assert_allclose(torque * np.sqrt([tilt, tilt, yaw]),
                               np.cross(arm, force))
    velocity = np.array([0.1, 0.2, 0.3])
    omega = np.array([2.0, 1.0, -3.0])
    rate = np.zeros_like(drive)
    rate[[3, 4, 0]] = velocity * np.sqrt(mass)
    rate[[2, 1, 5]] = omega * np.sqrt([tilt, tilt, yaw]) * [-1, 1, 1]
    power = force @ (velocity + np.cross(omega, arm))
    assert rate @ drive == pytest.approx(power)


def test_quarter_turn_preserves_drive_and_polar_radiation():
    model = build_plate(_disk())
    rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    x = _matrix(model, "x")
    y = _matrix(model, "y") @ rot
    np.testing.assert_allclose(x.T @ x, y.T @ y, atol=1e-12)
    a = model.aperture.with_receiver((0.6, 0, 0.8))
    b = model.aperture.with_receiver((0, 0.6, 0.8))
    first = a.gain_at(400)
    assert abs(first[1]) > 1e-6
    np.testing.assert_allclose(first @ x, b.gain_at(400) @ y, atol=1e-12)


def test_radial_refinement_preserves_earlier_forms():
    one, two, more = [build_plate(_disk(max_modes=n)) for n in (1, 2, 8)]
    np.testing.assert_allclose(one.K, two.K[:-1, :-1])
    np.testing.assert_allclose(two.K, more.K[:8, :8], atol=1.e-5)
    np.testing.assert_allclose(_matrix(one, "x"), _matrix(two, "x")[:-1])
    np.testing.assert_allclose(_matrix(two, "x"), _matrix(more, "x")[:8])
    scalar = build_plate(_disk(vector_traction=False, rigid_body=False))
    np.testing.assert_allclose(two.K[6:, 6:], scalar.K[:2, :2])


def test_junction_retains_tilt_and_reciprocal_pickup():
    spring = JunctionSpec("s", "support", ("disk.rim",),
                          stiffness_n_m=1e5, damping_ns_m=1.0)
    scene = AssemblySpec((_disk(),), (spring,), contact_ports=("disk.x",))
    bank = compile_assembly(scene)
    b = bank.port_vectors["disk.x"]
    assert np.any(np.abs(b[:, 1:]) > 1e-10)
    v = np.arange(1, len(b) + 1)
    f = np.array([1.0, 2.0, -1.0])
    assert v @ (b @ f) == pytest.approx((v @ b) @ f)


@pytest.mark.parametrize("changes", [
    dict(boundary="free", max_modes=1), dict(boundary="rigid"),
    dict(boundary="free", vector_traction=False),
    dict(boundary="free", max_modes=2.5),
    dict(dims_m=(R, 2 * R, H)), dict(thickness_m=H / 2),
    dict(ports=(_point("p", R, R),)), dict(rim_orders=(2,)),
    dict(ports=(PortSpec("p", "point"),)),
    dict(ports=(PortSpec("p", "ring", radius_m=R),)),
    dict(ports=(PortSpec("p", "area", position=(R, 0, H / 2)),)),
    dict(rigid_mass_kg=2.0),
])
def test_unsupported_disks_fail_closed(changes):
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_disk(**changes),), ())


def test_free_disk_mass_sets_rigid_and_elastic_inertia():
    base = _disk(boundary="free", max_modes=4)
    initial = build_plate(base)
    mass = 4 * initial.total_mass_kg
    heavier = build_plate(replace(base, modal_mass_kg=mass))
    assert heavier.total_mass_kg == mass
    np.testing.assert_allclose(heavier.K, .25 * initial.K)
    np.testing.assert_allclose(_matrix(heavier, "x"),
                               .5 * _matrix(initial, "x"))
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_disk(modal_mass_kg=mass),), ())
