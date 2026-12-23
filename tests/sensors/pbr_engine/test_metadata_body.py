"""Physical body plans from measured contact metadata."""
import math

import numpy as np
import pytest

from metadata_fixtures import observation
from physical_fixtures import renderer as renderer
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _block_frequencies,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.contact import (
    compute_two_body_contact_law,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material


def _hardwood_indented_block():
    """Hardwood block with face indentation and its self-contact law."""
    mat = resolve_si_material("hardwood")
    a = BodyGeometrySpec(mat.name, "solid_block", .2, (.08, .07, .05),
                         face_indentation=True)
    law = compute_two_body_contact_law(
        mat, mat, a, a, .3, .10, pair_contact_radius_m=.008)
    return mat, a, law


def test_contact_law_matches_hertz_terms():
    mat, _, law = _hardwood_indented_block()
    assert law.e_star_pa == pytest.approx(1.6e9/(2*(1-mat.poisson**2)))
    assert law.k_hertz == pytest.approx(
        4*law.e_star_pa*math.sqrt(.008)/3)


def test_resonator_rt60_encodes_loss_factor():
    mat, a, _ = _hardwood_indented_block()
    bank = compile_body_resonator(mat, a)
    np.testing.assert_allclose(
        bank.rt60_s*np.pi*bank.frequency_hz*bank.loss_eta, np.log(1000))


def test_wave_speed_obeys_elastic_identity():
    mat, _, _ = _hardwood_indented_block()
    assert mat.wave_speed_m_s**2 == pytest.approx(
        mat.youngs_pa/mat.density_kg_m3)


def test_block_modes_stay_continuous_at_cutoff():
    mat = resolve_si_material("hardwood")
    dims = np.array([.09,.045,.012])
    f0 = min(f for _,f in _block_frequencies(mat,dims))
    sizes = dims*f0/5800

    def modes(scale):
        rows = _block_frequencies(mat, sizes * scale)
        assert {name for name, _ in rows} == {"bend", "axial", "torsion"}
        return np.sort([hz for _, hz in rows])

    lower, upper = modes(.99999), modes(1.00001)
    assert len(lower) == len(upper) > 6
    np.testing.assert_allclose(lower,upper,rtol=.00003)


def _box_plan(panel_mass_kg):
    mat = resolve_si_material("thin_wood_shell")
    box = BodyGeometrySpec(mat.name, "closed_hollow_box", .260827,
                           (.20, .16, .07), .003, "edge_clamped",
                           modal_mass_kg=panel_mass_kg)
    ball = BodyGeometrySpec("vulcanized_rubber", "solid_sphere", .104555,
                            (.026,)*3)
    return compile_two_body_impact_plan(
        resolve_si_material(ball.material), mat, ball, box,
        [ImpactEvent(.02, .72, energy_j=.00335)],
        pair_contact_radius_m=.026)


def test_the_authored_panel_stock_reaches_the_box_bank():
    """A stated panel mass sets each panel's stiffness, not just a label.

    The bank normalizes every mode to unit modal mass, so the authored stock
    shows up where it is physical: the panels' frequencies, which follow
    their stiffness at the stated mass, and the drive each one accepts.
    """
    stocked = _box_plan(.052).body_b
    plain = _box_plan(None).body_b
    assert np.array_equal(stocked.labels, plain.labels)
    assert not np.allclose(stocked.frequency_hz, plain.frequency_hz)
    assert not np.allclose(stocked.per_event_pickup_gains,
                           plain.per_event_pickup_gains)


def _backed_pad_plan():
    """A static woven mat carrying an elastic ball at a fixed energy."""
    ball = BodyGeometrySpec("elastic_rubber", "solid_sphere", .1, (.03,)*3)
    pad = BodyGeometrySpec(
        "woven_textile_mat", "porous_mat", .12, (.28, .28, .006),
        .006, "table_resting", is_static=True)
    plan = compile_two_body_impact_plan(
        resolve_si_material(ball.material),
        resolve_si_material(pad.material), ball, pad,
        [ImpactEvent(.005, .1, energy_j=.10959)],
        pair_contact_radius_m=.03)
    return plan, ball


def test_backed_mat_contact_is_ball_dominated():
    plan, ball = _backed_pad_plan()
    c, = plan.contacts
    assert c.mass_eff_kg == pytest.approx(ball.mass_kg)
    assert .003 < c.law.tau_c_s < .007


def test_backed_mat_band_is_damped():
    plan, _ = _backed_pad_plan()
    assert max(plan.body_b.rt60_s) <= .018


def test_backed_mat_band_sits_low():
    plan, _ = _backed_pad_plan()
    assert plan.body_b.frequency_hz[0] < 220


@pytest.mark.parametrize(
    "basis, resolved",
    [("physical_spec", True), ("equal_volume_cube", False)],
    ids=["physical-spec", "equal-volume-cube"])
def test_resolved_contact_requires_physical_spec(renderer, basis, resolved):
    from dataclasses import replace
    obs = replace(observation("wood"), primary_shape="solid_cylinder",
                  secondary_shape="flat_plate",
                  primary_geometry_basis=basis, secondary_geometry_basis=basis,
                  primary_dims_m=(.025,.06,.025),
                  secondary_dims_m=(.24,.16,.018),
                  support_boundary_b="rail_supported", target_mass_kg=.45)
    assert obs.reduced_contact_radius_m is None and not obs.scene_bodies
    _, meta = renderer.render_stream_window(obs)
    assert meta["resolved_contact"] is resolved
