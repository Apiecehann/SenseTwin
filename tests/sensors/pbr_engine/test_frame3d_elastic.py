"""Independent checks of the cage's axial, bending and torsion model."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import eigh

from fixtures import make_renderer
from sensetwin.sensors.audio.pbr_engine.core.constants import (
    C_AIR,
    PI,
    RHO_AIR,
    SR,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_record import ContactRecord
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    box_scene,
    compile_assembly,
    frame3d_element,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.element_frame3d import (
    build_frame3d,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.frame3d_aperture import (
    FrameAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.frame3d_beam import (
    assemble_members,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.frame3d_geometry import (
    beams,
    corners,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.frame3d_math import (
    normalization,
    rigid_field,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.frame3d_section import (
    member_matrices,
    section_properties,
    torsion_constant,
)


def _outward(port):
    tangent = np.asarray(port.direction, dtype=float)
    normal = np.asarray(port.normal, dtype=float)
    offset = np.asarray(port.position, dtype=float)
    outward = offset - (offset @ tangent) * tangent - (offset @ normal) * normal
    return outward / np.linalg.norm(outward)


def _spec():
    return frame3d_element("steel", (.30, .20, .15), (.02, .01),
                           elastic=True)


def test_rectangular_torsion_constant_matches_square_reference():
    assert torsion_constant(.02, .02) / .02 ** 4 == pytest.approx(
        .1406, rel=2.0e-3)


def test_free_rail_has_six_rigid_modes_and_analytic_elastic_modes():
    mat = resolve_si_material("steel")
    length, section, scale = .30, (.02, .01), .30
    mass, stiffness = member_matrices(mat, length, section, scale)
    values = eigh(stiffness, mass, eigvals_only=True)
    assert np.count_nonzero(np.abs(values) < 1.0e-8 * max(values)) == 6
    area, iy, iz, torsion, shear = section_properties(mat, section)
    # One consistent Hermite element has dimensionless eigenvalues 720 and
    # 8400; these are the reduced model's reference, not the continuum roots.
    bending = np.sqrt(np.asarray([720.0, 8400.0])) / (
        2 * np.pi * length ** 2)
    expected = sorted([
        np.sqrt(12) * mat.wave_speed_m_s / (2 * np.pi * length),
        np.sqrt(12) * np.sqrt(shear / mat.density_kg_m3) / (2 * np.pi * length),
        *[bending[index] * np.sqrt(mat.youngs_pa * inertia / (
            mat.density_kg_m3 * area))
          for index in range(2) for inertia in (iy, iz)],
    ])
    positive = np.sqrt(values[values > 1.0e-8 * max(values)]) / (2 * np.pi)
    np.testing.assert_allclose(positive, expected, rtol=1.0e-10)


def test_elastic_cage_has_48_coordinates_and_six_rigid_modes():
    spec = _spec()
    mass, stiffness = assemble_members(spec, resolve_si_material("steel"))
    assert mass.shape == stiffness.shape == (48, 48)
    np.testing.assert_allclose(mass, mass.T, atol=1.0e-14)
    np.testing.assert_allclose(stiffness, stiffness.T, atol=1.0e-10)
    values = eigh(stiffness, mass, eigvals_only=True)
    assert np.count_nonzero(np.abs(values) < 1.0e-8 * max(values)) == 6
    fields = rigid_field(corners(spec.dims_m), max(spec.dims_m))
    for mode in range(6):
        vector = np.zeros((8, 6))
        vector[:, :3] = fields[:, :, mode]
        if mode >= 3:
            vector[:, mode] = 1.0
        physical = vector.ravel()
        assert physical @ stiffness @ physical == pytest.approx(
            0.0, abs=1.0e-7)
    component = build_frame3d(spec)
    assert component.M.shape == (48, 48)
    assert component.damping_matrix is not None


def _corner_vector(fields, mode):
    corner = np.zeros((8, 6))
    corner[:, :3] = fields[:, :, mode]
    if mode >= 3:
        corner[:, mode] = 1.0
    return corner.ravel()


def _expected_trace(port, fields, length, mode):
    rotation = np.zeros(3)
    if mode >= 3:
        rotation[mode - 3] = 1 / length
    expected = np.zeros(3 * port.samples)
    expected[0::3] = fields[:, :, mode] @ port.normal
    expected[1::3] = np.cross(rotation, port.direction) @ port.normal
    expected[2::3] = np.cross(port.normal, rotation) @ _outward(port)
    return expected


def test_elastic_ports_reproduce_rigid_motion_and_its_slope():
    spec = _spec()
    component = build_frame3d(spec)
    physical_mass, _ = assemble_members(spec, resolve_si_material("steel"))
    lower, _, _ = normalization(physical_mass)
    length = max(spec.dims_m)
    corner_fields = rigid_field(corners(spec.dims_m), length)
    for port in spec.ports:
        physical = lower @ component.port_maps[port.id]
        offsets = ((np.arange(port.samples) + .5) / port.samples - .5)
        points = (np.asarray(port.position)
                  + offsets[:, None] * port.length_m
                  * np.asarray(port.direction))
        fields = rigid_field(points, length)
        for mode in range(6):
            actual = physical.T @ _corner_vector(corner_fields, mode)
            expected = _expected_trace(port, fields, length, mode)
            np.testing.assert_allclose(actual, expected, atol=1.0e-12)


def test_frame_aperture_has_no_translation_monopole():
    spec = _spec()
    aperture = FrameAperture(spec, 6, np.eye(6), rigid=True)
    assert abs(aperture.gain_at(1.0)[0]) < 1.0e-10
    assert abs(aperture.gain_at(40.0)[0]) > abs(aperture.gain_at(20.0)[0])
    assert np.all(np.isfinite(build_frame3d(spec).aperture.gain_at(100.0)))


def _dense_rigid_gain(spec, frequency):
    axial, axial_weight = np.polynomial.legendre.leggauss(24)
    cross, cross_weight = np.polynomial.legendre.leggauss(8)
    total = 0.0j
    wave = 2 * PI * frequency / C_AIR
    for beam in beams(spec.dims_m):
        start = np.asarray(corners(spec.dims_m)[beam[0]])
        for axis, side in ((1, -1), (1, 1), (2, -1), (2, 1)):
            span = spec.section_dims_m[axis - 1]
            ss, cc = np.meshgrid((axial + 1) / 2, cross * span / 2,
                                 indexing="ij")
            yy = np.where(axis == 1, side * spec.section_dims_m[0] / 2, cc)
            zz = np.where(axis == 1, cc, side * spec.section_dims_m[1] / 2)
            points = (start + ss[..., None] * beam[2] * beam[3]
                      + yy[..., None] * beam[4] + zz[..., None] * beam[5])
            normal = side * (beam[4], beam[5])[axis - 1]
            velocity = rigid_field(points.reshape(-1, 3),
                                   max(spec.dims_m))[:, :, 0] @ normal
            velocity = velocity.reshape(points.shape[:2])
            distance = np.linalg.norm(points - np.array([0, 0, 1]), axis=-1)
            kernel = np.exp(-1j * wave * (distance - 1)) / distance
            weights = np.outer(axial_weight * beam[2] / 2,
                               cross_weight * span / 2)
            total += np.sum(velocity * weights * kernel)
    return .5 * RHO_AIR * frequency * total


def test_frame_aperture_matches_independent_dense_rayleigh_quadrature():
    spec = _spec()
    actual = FrameAperture(spec, 6, np.eye(6), rigid=True).gain_at(500.0)[0]
    expected = _dense_rigid_gain(spec, 500.0)
    assert actual == pytest.approx(expected, rel=1.0e-8, abs=1.0e-12)


def _elastic_box(section=(.02, .01)):
    return box_scene(max_modes=2, frame3d_section_m=section,
                     elastic_frame=True)


def test_full_elastic_box_has_audible_frame_pickups_and_section_response():
    thin = compile_assembly(_elastic_box((.01, .005)))
    thick = compile_assembly(_elastic_box())
    assert thin.diagnostics.n_modes > 20
    assert np.all(thin.bank.frequency_hz > 0.0)
    assert not np.array_equal(thin.bank.frequency_hz, thick.bank.frequency_hz)
    frame = [index for index, label in enumerate(thick.bank.labels)
             if label.startswith("frame3d:")]
    assert frame
    assert np.max(np.abs(thick.bank.per_event_pickup_gains[0, frame])) > 1.0e-6


def test_full_elastic_box_renders_finite_nonzero_pressure():
    spec = _elastic_box()
    contact = ContactRecord(time_s=.005, port_b="top.p0",
                            normal=(0.0, 0.0, -1.0))
    observation = CausalSceneObservation(
        mechanism_kind="assembly_impact", duration_s=4800 / SR,
        n_samples=4800, seed=0, primary_material="hardwood", mass_kg=.2,
        assembly_spec=spec,
        events=[DiscreteStrikeEvent(.005, .01, 1.0, .0003, contact=contact)],
    )
    pcm, metadata = make_renderer().render_stream_window(observation)
    assert metadata["modes"] > 20
    assert np.all(np.isfinite(pcm))
    assert np.max(np.abs(pcm)) > 0.0
