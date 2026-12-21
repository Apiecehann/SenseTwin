import math
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE,
    C_AIR,
    RHO_AIR,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    _receptance,
    _surface_compliance,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _lid_modal_mass,
    _plate_area_mean,
    _plate_phi,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
    pipeline,
)
from sensetwin.sensors.audio.pbr_engine.evidence_geometry import rigid_fields
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from metadata_fixtures import CASES, observation
from physical_fixtures import renderer

@pytest.mark.parametrize("shape,dims,volume", [
    ("solid_block", (.04, .06, .08), .04*.06*.08),
    ("solid_sphere", (.02,)*3, 4*math.pi*.02**3/3),
    ("solid_cylinder", (.02, .08, .02), math.pi*.02**2*.08),
], ids=["block", "sphere", "cylinder"])
def test_acceleration_dipole_scales_with_displaced_volume(
        shape, dims, volume):
    mat = material("steel")
    a = BodyGeometrySpec(mat, shape, .09, dims)
    fixed = replace(a, is_static=True)
    for moving in (a, replace(a, mass_kg=2*a.mass_kg)):
        plan = compile_two_body_impact_plan(mat, mat, moving, fixed, [ImpactEvent(.1, .3)])
        expected = RHO_AIR*3/(8*math.pi*math.sqrt(3)*C_AIR)*volume/moving.mass_kg
        assert plan.contacts[0].direct_pa_per_n_s == pytest.approx(expected)


def _thin_wood_lid():
    """A thin clamped wood shell box with a flat sample grid on its face."""
    mat = material("thin_wood_shell")
    box = BodyGeometrySpec(mat, "closed_hollow_box", .3, (.2, .16, .07),
                           .003, "edge_clamped")
    u = (np.arange(80)+.5)/80-.5
    points = np.array([(x*.2, y*.16, 0.) for x in u for y in u])
    return mat, box, points


@pytest.mark.parametrize("m,n", [(1, 1), (1, 3), (2, 1)],
                         ids=["mode-1-1", "mode-1-3", "mode-2-1"])
def test_lid_modal_mass_matches_shape_quadrature(m, n):
    mat, box, points = _thin_wood_lid()
    stock = mat.density_kg_m3*.2*.16*.003
    phi = _plate_phi(box, points, m, n)
    assert _plate_area_mean(box, m, n) == pytest.approx(phi.mean(), abs=1e-14)
    assert _lid_modal_mass(mat, box, m, n) == pytest.approx(
        stock*np.mean(phi**2))


def test_a_plate_contact_states_its_own_receptance():
    """The struck panel's own mode set is the series compliance.

    A plate states each point port as a mass-normalized mode amplitude, so
    the bank answers a force at the contact with the sum of its modes at the
    pulse bandwidth. A box whose bank states no such drive keeps no local
    flexure model of its own.
    """
    mat, box, _ = _thin_wood_lid()
    bank = compile_body_resonator(mat, box, strike_points=[(0., 0., 0.)])
    omega = 2*math.pi*bank.frequency_hz
    drive = bank.per_event_pickup_gains[0]
    assert bank.mass_normalized_drives
    assert _receptance(bank.frequency_hz, drive, 1e6) == pytest.approx(
        float(np.sum(drive**2/omega**2)))
    assert _surface_compliance(mat, box, (0, 0, 0), 1e6, True) == 0.0


def test_modal_inertia_replaces_series_compliance(monkeypatch):
    mat, box, _ = _thin_wood_lid()
    rider = BodyGeometrySpec(mat, "solid_sphere", .02, (.02, .02, .02))
    events = [ImpactEvent(.1, .3)]
    scene = compile_two_body_impact_plan(mat, mat, rider, box, events)
    monkeypatch.setattr(pipeline, "plate_contact", lambda compiled: False)
    rigid = compile_two_body_impact_plan(mat, mat, rider, box, events)
    assert not rigid.body_b.mass_normalized_drives
    contact, = scene.contacts
    point = sum(np.sum(b.per_event_pickup_gains[0]**2 / b.mass_kg)
                for b in (scene.body_a, scene.body_b))
    inverse = 1. / contact.mass_eff_kg + point
    assert contact.pulse_mass_kg == pytest.approx(1. / inverse)
    assert rigid.contacts[0].pulse_mass_kg is None
    assert contact.law.k_hertz == pytest.approx(rigid.contacts[0].law.k_hertz)
    assert contact.law.tau_c_s < rigid.contacts[0].law.tau_c_s

def test_across_grain_measurement_spares_longitudinal():
    case = CASES[0]
    spec = dict(case["spec"], variants={"sample": dict(case["spec"]["variants"]["A"],
                                                      support_youngs_modulus_pa=1.2e9)})
    fields = rigid_fields(spec, "sample", {})
    a, b, _ = PBRPhysicalRenderer._contact_geometry(replace(observation("wood"), **fields))
    assert b.material_prior.youngs_pa == material("hardwood").youngs_pa
    assert b.material_prior.contact_modulus_perp_pa == pytest.approx(1.2e9)
    assert b.flexural_modulus_pa is None
    spec["variants"]["sample"]["support_youngs_modulus_pa"] = 9e9
    assert rigid_fields(spec, "sample", {})["support_flexural_modulus_pa"] == 9e9


_CUP_STRIKES = [(0, 0, 0), (.043, 0, .12)]


def _resting_cup():
    mat = material("aluminum")
    return mat, BodyGeometrySpec.cylinder(mat, .21, .043, .12, .003,
                                          "table_resting")


def _cup_bank(g, scale):
    return compile_body_resonator(material("aluminum"), g,
                                  strike_points=_CUP_STRIKES,
                                  structural_damping_scale=scale)


def test_free_cup_rt60_ignores_structural_damping():
    _, cup = _resting_cup()
    free = replace(cup, support_boundary="free")
    np.testing.assert_array_equal(_cup_bank(free, 6).rt60_s,
                                  _cup_bank(free, 1).rt60_s)


def test_resting_cup_air_pickup_comes_from_the_floor_port():
    """The whole scene bank drives air through the floor's area motion."""
    _, cup = _resting_cup()
    plain = _cup_bank(cup, 1)
    air = plain.labels.index("air_column")
    assert plain.per_event_pickup_gains[0, air] > 0.0
    assert plain.per_event_pickup_gains[1, air] == pytest.approx(0.0, abs=1e-12)
    assert np.all(np.isfinite(plain.per_event_pickup_gains[:, air]))


def test_wall_junction_pickup_fires_once():
    _, cup = _resting_cup()
    plain = _cup_bank(cup, 1)
    junction = plain.labels.index("wall_junction")
    assert abs(plain.per_event_pickup_gains[0, junction]) > 0.0
    assert plain.per_event_pickup_gains[1, junction] == pytest.approx(0.0, abs=1e-12)


def test_shell_damping_shortens_ring_rt60():
    _, cup = _resting_cup()
    plain, damped = _cup_bank(cup, 1), _cup_bank(cup, 6)
    ring = plain.labels.index("shell")
    assert damped.rt60_s[ring] < plain.rt60_s[ring]


def test_mount_damping_adds_loss_at_any_scale():
    _, cup = _resting_cup()
    ring = _cup_bank(cup, 1).labels.index("shell")
    mounted = replace(cup, mount_damping_ns_m=80)

    def extra(scale):
        return (_cup_bank(mounted, scale).loss_eta[ring]
                - _cup_bank(cup, scale).loss_eta[ring])

    assert extra(6) == pytest.approx(extra(1))
