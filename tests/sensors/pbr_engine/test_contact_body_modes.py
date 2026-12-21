"""Mode shapes and modal masses at contact points."""

from dataclasses import replace
import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _plate_f,
    _plate_phi,
)
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    _slide_plate_efficiency,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _table_modes,
    cantilever_bank,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material


def test_clamped_plate_uses_a_clamped_mode_shape():
    steel = resolve_si_material("steel")
    plate = BodyGeometrySpec(
        steel.name, "flat_plate", 1.0, (0.4, 0.2, 0.002), 0.002, "fixed_static"
    )
    bk_edge = compile_body_resonator(
        steel, plate, strike_points=[(0.1, 0.05, 0.0)], resolved_contact=True
    )
    edge = np.array([(0.2, 0.0, 0.0)])
    np.testing.assert_allclose(_plate_phi(plate, edge, 1, 1), 0.0, atol=1e-12)
    assert _plate_phi(plate, np.array([(0.0, 0.0, 0.0)]), 1, 1)[0] > 0.0
    assert bk_edge.per_event_pickup_gains[0, 0] > 0.0
    assert bk_edge.mass_kg[0] == pytest.approx(9.0 / 64.0)


def test_isotropic_plate_ignores_dimension_swap():
    steel = resolve_si_material("steel")
    p_xy = BodyGeometrySpec(
        steel.name,
        "flat_plate",
        1.0,
        (0.4, 0.2, 0.002),
        0.002,
        "table_resting",
    )
    p_yx = BodyGeometrySpec(
        steel.name,
        "flat_plate",
        1.0,
        (0.2, 0.4, 0.002),
        0.002,
        "table_resting",
    )
    f_xy = sorted(hz for _, _, hz in _table_modes(steel, p_xy))
    f_yx = sorted(hz for _, _, hz in _table_modes(steel, p_yx))
    np.testing.assert_allclose(f_xy, f_yx, rtol=1.0e-12)
    assert _slide_plate_efficiency(steel, p_xy, 3000.0) == pytest.approx(
        _slide_plate_efficiency(steel, p_yx, 3000.0), rel=1.0e-12
    )


def test_a_sealed_cavity_has_no_volume_source():
    """The cavity's walls are the panels; the air is not a source itself.

    The box's layout is the scene's: six panels sharing one fluid
    junction. Every panel carries its own aperture, and the cavity has
    already entered their modal mass and stiffness, so a separate volume
    radiator for the enclosed air would radiate the same motion twice.
    """
    steel = resolve_si_material("steel")
    s_box = BodyGeometrySpec(
        steel.name,
        "closed_hollow_box",
        1.5,
        (0.12, 0.10, 0.20),
        0.004,
        "edge_clamped",
    )
    ball = BodyGeometrySpec(
        steel.name, "solid_sphere", 0.05, (0.015, 0.015, 0.015)
    )
    plan = compile_two_body_impact_plan(
        steel,
        steel,
        ball,
        s_box,
        [ImpactEvent(0.01, 0.5)],
        resolved_geometry=True,
    )
    bank = plan.body_b
    assert len(bank.labels) >= 24
    assert plan.contacts[0].volume_radiators == ()
    assert plan.enclosure_work_j


def _rubber_hollow_box():
    rub = resolve_si_material("elastic_rubber")
    return BodyGeometrySpec(
        rub.name,
        "closed_hollow_box",
        0.3,
        (0.15, 0.12, 0.08),
        0.004,
        "table_resting",
    )


def _rubber_sphere():
    rub = resolve_si_material("elastic_rubber")
    return BodyGeometrySpec(
        rub.name,
        "solid_sphere",
        0.1,
        (0.025, 0.025, 0.025),
        support_boundary="table_resting",
    )


@pytest.mark.parametrize(
    "rubber_body",
    [_rubber_hollow_box, _rubber_sphere],
    ids=["hollow-box", "sphere"],
)
def test_rubber_body_has_no_pad_shear_mode(rubber_body):
    steel = resolve_si_material("steel")
    ball = BodyGeometrySpec(
        steel.name, "solid_sphere", 0.05, (0.015, 0.015, 0.015)
    )
    rub = resolve_si_material("elastic_rubber")
    bank = compile_body_resonator(
        rub, rubber_body(), contact_load=(ball, steel)
    )
    assert "pad_shear" not in bank.labels


def test_solid_cylinder_area_ignores_height():
    al = resolve_si_material("aluminum")
    c1 = BodyGeometrySpec(
        al.name, "solid_cylinder", 0.2, (0.025, 0.060, 0.025)
    )
    c2 = BodyGeometrySpec(
        al.name, "solid_cylinder", 0.4, (0.025, 0.120, 0.025)
    )
    assert c1.area_m2 == pytest.approx(math.pi * 0.025**2)
    assert c1.area_m2 == pytest.approx(c2.area_m2)


def _rocking_block():
    wood = resolve_si_material("hardwood")
    return wood, BodyGeometrySpec(
        wood.name,
        "solid_block",
        0.3,
        (0.10, 0.08, 0.04),
        support_boundary="table_resting",
        face_indentation=True,
    )


def test_the_support_boundary_states_the_block_rows():
    """The support rows follow the boundary a block rests on, not its shape."""
    wood, blk = _rocking_block()
    free = compile_body_resonator(wood, replace(blk, support_boundary="free"))
    assert not {"support_heave", "support_rock"} & set(free.labels)
    resting = compile_body_resonator(wood, blk)
    assert {"support_heave", "support_rock"} <= set(resting.labels)


def test_antisymmetric_strikes_flip_rocking_gain():
    wood, blk = _rocking_block()
    bk_rock = compile_body_resonator(
        wood, blk, strike_points=[(0.03, 0.0, 0.0), (-0.03, 0.0, 0.0)]
    )
    gains = bk_rock.per_event_pickup_gains
    rocks = [
        index
        for index, label in enumerate(bk_rock.labels)
        if label == "support_rock"
    ]
    assert rocks, "a resting block states its rocking rows"
    # The strikes rock the block about one horizontal axis. The other rock
    # row has no moment arm for them, so its pickup is zero and a flip there
    # would pass without any physics: read the row the strikes actually
    # drive, and say so.
    index = max(rocks, key=lambda row: abs(gains[0, row]))
    assert abs(gains[0, index]) > 0.0
    assert gains[0, index] == pytest.approx(-gains[1, index])


def test_centered_floor_strike_has_no_shell_gain():
    al = resolve_si_material("aluminum")
    cup = BodyGeometrySpec.cylinder(
        al, 0.14, 0.036, 0.155, 0.003, "table_resting"
    )
    bk_cup = compile_body_resonator(al, cup, strike_points=[(0.0, 0.0, 0.0)])
    shell_idx = [
        i
        for i, lbl in enumerate(bk_cup.labels)
        if lbl in ("shell", "axial_shell")
    ]
    np.testing.assert_allclose(
        bk_cup.per_event_pickup_gains[0, shell_idx], 0.0, atol=1.0e-12
    )


def test_cantilever_tip_pickup_is_unity():
    steel = resolve_si_material("steel")
    cb = cantilever_bank(steel, (0.2, 0.02, 0.002), 0.2, 0.06, 0.0)
    np.testing.assert_allclose(cb.per_event_pickup_gains[0], 1.0)


def test_cantilever_bank_rejects_negative_dashpot():
    steel = resolve_si_material("steel")
    with pytest.raises(ValueError):
        cantilever_bank(steel, (0.2, 0.02, 0.002), 0.2, 0.06, -10.0)


def _clamped_factor(u, order, span):
    """Independent clamped trial factor and its two derivatives."""
    phase = np.pi * u / span
    mode = order * phase
    first = np.sin(phase) * np.sin(mode)
    slope = np.pi / span * np.cos(phase) * np.sin(
        mode
    ) + order * np.pi / span * np.sin(phase) * np.cos(mode)
    curvature = (
        2 * order * (np.pi / span) ** 2 * np.cos(phase) * np.cos(mode)
        - (1 + order**2) * (np.pi / span) ** 2 * first
    )
    return first, slope, curvature


def _gauss_plate_frequency(mat, geom, m, n):
    """Independent curvature-energy/modal-inertia Ritz reference."""
    nodes, weights = np.polynomial.legendre.leggauss(40)
    u, w = (nodes + 1.0) / 2.0, weights / 2.0
    a, b, _ = geom.dims_m
    fx, _, dxx = _clamped_factor(u * a, m, a)
    fy, _, dyy = _clamped_factor(u * b, n, b)
    xx, yy = np.meshgrid((u - 0.5) * a, (u - 0.5) * b, indexing="ij")
    points = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    phi = _plate_phi(geom, points, m, n)
    pxx = np.outer(dxx, fy).ravel()
    pyy = np.outer(fx, dyy).ravel()
    cell = np.outer(w * a, w * b).ravel()
    gauge = geom.wall_thickness_m
    rigidity = mat.youngs_pa * gauge**3 / (12 * (1 - mat.poisson**2))
    twist = mat.youngs_pa * gauge**3 / (24 * (1 + mat.poisson))
    cross = mat.poisson * rigidity + 2 * twist
    energy = rigidity * pxx**2 + 2 * cross * pxx * pyy + rigidity * pyy**2
    stiffness = np.sum(cell * energy)
    inertia = mat.density_kg_m3 * gauge * np.sum(cell * phi**2)
    return np.sqrt(stiffness / inertia) / (2 * np.pi)


@pytest.mark.parametrize(
    "m,n",
    [(1, 1), (2, 1), (1, 2), (2, 2)],
    ids=["mode-1-1", "mode-2-1", "mode-1-2", "mode-2-2"],
)
def test_clamped_plate_matches_independent_gauss_moments(m, n):
    steel = resolve_si_material("steel")
    plate = BodyGeometrySpec(
        steel.name,
        "flat_plate",
        0.1728,
        (0.4, 0.2, 0.002),
        0.002,
        "fixed_static",
    )
    expected = _gauss_plate_frequency(steel, plate, m, n)
    assert _plate_f(steel, plate, m, n) == pytest.approx(expected, rel=1e-12)


def test_modal_bank_rejects_non_finite_frequencies():
    with pytest.raises(ValueError):
        ModalBank(
            np.array([100.0]),
            np.array([np.nan]),
            np.array([1.0]),
            np.array([1.0]),
            np.ones((1, 1)),
            ("m",),
            np.array([0.01]),
        )
