"""The radiating-face vocabulary both compilers build their aperture from."""
from __future__ import annotations

import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    C_AIR,
    PI,
    RHO_AIR,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics import faces
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import (
    ElementSpec,
    PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    cantilever_bank,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.shapes import (
    clamped_free_shape,
    plate_shape,
)


def _panel_integral(dims, receiver, m, n, frequency, count=600):
    """Midpoint Rayleigh integral with an arbitrary one-metre receiver."""
    edge = (np.arange(count) + 0.5) / count
    uu, vv = np.meshgrid(edge, edge, indexing="ij")
    x = (uu - 0.5) * dims[0]
    y = (vv - 0.5) * dims[1]
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    shape = plate_shape(dims, False, points, m, n).reshape(uu.shape)
    r = np.asarray(receiver)
    distance = np.sqrt((x - r[0]) ** 2 + (y - r[1]) ** 2 + r[2] ** 2)
    k = 2.0 * PI * frequency / C_AIR
    kernel = np.exp(-1j * k * (distance - 1.0)) / distance
    cell = dims[0] * dims[1] / count ** 2
    return 0.5 * RHO_AIR * frequency * np.sum(shape * kernel) * cell


def test_a_panel_face_is_the_rayleigh_integral():
    dims = (0.80, 0.50, 0.030)
    mass = 2.4
    frequency = 500.0
    face = faces.panel(dims, (1, 1))
    gain = faces.aperture(face, [((1, 1), frequency, mass)]).gain_modal()[0]
    expected = _panel_integral(dims, faces.ON_AXIS, 1, 1, frequency)
    assert gain == pytest.approx(expected / math.sqrt(mass), rel=5.0e-3)


def test_a_piston_face_has_the_volume_velocity_limit():
    dims = (0.02, 0.02)
    gain = faces.aperture(
        faces.piston(dims), [((), 1.0, 1.0)]
    ).gain_modal()[0]
    area = dims[0] * dims[1]
    assert abs(gain.imag) < 1.0e-6 * abs(gain)
    assert gain.real == pytest.approx(0.5 * RHO_AIR * 1.0 * area, rel=1.0e-3)


def test_an_even_panel_mode_needs_an_off_axis_receiver():
    dims = (0.80, 0.50, 0.030)
    frequency = 420.0
    axial = faces.aperture(
        faces.panel(dims, (1, 2)), [((1, 2), frequency, 1.0)]
    ).gain_modal()[0]
    oblique = faces.aperture(
        faces.panel(dims, (1, 2), receiver=faces.TABLE_RECEIVER),
        [((1, 2), frequency, 1.0)],
    ).gain_modal()[0]
    assert abs(axial) < 1.0e-12
    assert abs(oblique) > 1.0e-3


def test_the_bench_receiver_is_a_one_metre_direction():
    assert abs(np.linalg.norm(faces.TABLE_RECEIVER) - 1.0) < 1.0e-12


def _shell():
    return build_component(ElementSpec(
        "e", "shell", "steel", (0.08, 0.12, 0.003), boundary="free",
        thickness_m=0.003, ports=(PortSpec("p", "point"),),
    ))


def _cap():
    return build_component(ElementSpec(
        "e", "cap", "porcelain", (0.08, 0.04, 0.004), boundary="free",
        thickness_m=0.004, ports=(PortSpec("p", "point"),),
    ))


def test_the_wall_and_cap_receivers_are_shared_with_the_elements():
    shell = _shell()
    cap = _cap()
    wall = faces.wall(0.08, 0.12)
    bowl = faces.cap(0.08, 0.04)
    assert np.allclose(np.asarray(shell.aperture.receiver),
                       np.asarray(wall.receiver))
    assert np.allclose(np.asarray(cap.aperture.receiver),
                       np.asarray(bowl.receiver))


def test_every_face_kind_builds_a_finite_aperture():
    samples = (
        (faces.panel((0.2, 0.1, 0.002), (1, 1)), ((1, 1), 300.0, 0.1)),
        (faces.piston((0.1, 0.1)), ((), 300.0, 0.1)),
        (faces.tilt((0.1, 0.1), axis=0), ((), 300.0, 0.1)),
        (faces.wall(0.05, 0.1), ((2, 0), 300.0, 0.1)),
        (faces.cap(0.05, 0.03), ((0, 0), 300.0, 0.1)),
        (faces.disk(0.05), ((0,), 300.0, 0.1)),
        (faces.disk_piston(0.05), ((), 300.0, 0.1)),
        (faces.beam((0.2, 0.02, 0.004), (), "clamped"),
         ((0,), 300.0, 0.1)),
        (faces.cosine_rod(0.3, 0.004), ((1,), 300.0, 0.1)),
        (faces.cosine_tread(0.3, 0.2), ((1,), 300.0, 0.1)),
    )
    for face, row in samples:
        gain = faces.aperture(face, [row]).gain_modal()[0]
        assert np.isfinite(gain) and abs(gain) > 0.0


CLAMPED_FREE_ROOT = 1.875104068711961


def test_a_clamped_free_shape_leaves_the_tip_free():
    beta = CLAMPED_FREE_ROOT
    step = 1.0e-4
    curvature = (clamped_free_shape(1.0, beta)
                 - 2.0 * clamped_free_shape(1.0 - step, beta)
                 + clamped_free_shape(1.0 - 2.0 * step, beta)) / step ** 2
    assert abs(clamped_free_shape(1.0, beta)) > 1.0
    assert abs(curvature) < 1.0e-4 * beta ** 2


def test_a_cantilever_carries_a_finite_complex_gain():
    steel = resolve_si_material("steel")
    bank = cantilever_bank(steel, (0.2, 0.02, 0.002), 0.2, 0.06, 0.0)
    assert np.all(np.isfinite(bank.radiation_gain))
    assert np.all(np.abs(bank.radiation_gain) > 0.0)


def test_a_cantilever_gain_is_the_tip_normalized_integral():
    steel = resolve_si_material("steel")
    span, width, gauge = 0.2, 0.02, 0.002
    bank = cantilever_bank(steel, (span, width, gauge), span, 0.06, 0.0)
    beta = CLAMPED_FREE_ROOT
    assert bank.frequency_hz[0] == pytest.approx(
        beta ** 2 * steel.wave_speed_m_s * gauge
        / (2.0 * PI * math.sqrt(12) * span ** 2), rel=1.0e-9)
    frequency = float(bank.frequency_hz[0])
    nx, ny = 400, 40
    xs = (np.arange(nx) + 0.5) / nx * span - span / 2.0
    ys = (np.arange(ny) + 0.5) / ny * width - width / 2.0
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    tip = clamped_free_shape(1.0, beta)
    shape = np.asarray([clamped_free_shape(0.5 + value / span, beta) / tip
                        for value in xs])
    distance = np.sqrt(1.0 + xx ** 2 + yy ** 2)
    k = 2.0 * PI * frequency / C_AIR
    kernel = np.exp(-1j * k * (distance - 1.0)) / distance
    cell = span * width / (nx * ny)
    expected = 0.5 * RHO_AIR * frequency * np.sum(shape[:, None] * kernel) * cell
    assert bank.radiation_gain[0] == pytest.approx(expected, rel=2.0e-3)

