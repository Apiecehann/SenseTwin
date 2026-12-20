"""Plans extracted from physical evidence and metadata."""
from dataclasses import replace
import math
import numpy as np
import pytest
from sensetwin.sensors.audio.pbr_engine.physics.impact import ImpactEvent, compile_two_body_impact_plan
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material as material
from physical_fixtures import (
    MECHANISMS,
    ROOT,
    canary_observations,
    compile_obs,
    observation,
    renderer,
    _rolled_sphere_obs,
    extracted_contact,
)
from audio_metrics import (
    centroid,
    high_fraction,
    listen_metrics, playback,
)


def test_rolled_sphere_geometry_carries_mass(renderer):
    obs = _rolled_sphere_obs()
    a, b, table = renderer._contact_geometry(obs)
    assert a == b and a.shape == "solid_sphere" and a.mass_kg == .305
    assert (table.material, table.shape) == ("hardwood", "flat_table")
    assert (4*math.pi/3)*a.radius_m**3*material(a.material).density_kg_m3 == pytest.approx(.305)


def test_sphere_collision_gain_is_causal(renderer):
    obs = _rolled_sphere_obs()
    contact, = compile_obs(obs).contacts
    assert .5*contact.mass_eff_kg*contact.velocity_m_s**2 == pytest.approx(.006)
    obs = replace(obs, travel_speed_48k=.30*(obs.power_w_48k > 0))
    full, _ = renderer.render_stream_window(obs)
    coast, _ = renderer.render_stream_window(replace(obs, events=[]))
    assert not np.any(coast[obs.power_w_48k == 0])
    assert not np.any(obs.power_w_48k[math.ceil(.24*SR):])
    np.testing.assert_array_equal(full[:int(.27*SR)], coast[:int(.27*SR)])
    assert .004 < np.max(abs(playback(coast)))
    assert np.max(abs(playback(full))) < 1.
    # The strike adds coherent pressure without a pre-delivery cap.
    gain_db = 20 * np.log10(np.max(abs(full)) / np.max(abs(coast)))
    assert gain_db > 0.3


def test_coasting_sphere_stays_in_band(renderer):
    obs = _rolled_sphere_obs()
    obs = replace(obs, travel_speed_48k=.30*(obs.power_w_48k > 0))
    coast, _ = renderer.render_stream_window(replace(obs, events=[]))
    assert 250 < centroid(coast) < 600 and high_fraction(coast, 2000) < .01
    _, _, _, (rms, peak) = listen_metrics(coast)
    assert -46 < rms < -38 and -38 < peak < -24


@pytest.mark.parametrize("name", ["porcelain", "ceramic", "glass"])
def test_dish_geometry_conserves_declared_mass(name, renderer):
    obs = extracted_contact([["impact", [name, "stainless_steel"]]], work=.080, speed=1., mass=.097)
    a, _, _ = renderer._contact_geometry(obs)
    for dish in (a, renderer._contact_geometry(replace(obs, secondary_material=name, target_mass_kg=.097))[1]):
        radius, height, gauge = dish.dims_m
        assert dish.shape == "thin_bowl_shell" and height/radius == pytest.approx(.28)
        assert material(name).density_kg_m3*math.pi*(radius**2+height**2)*gauge == pytest.approx(.097)
    dims = (.05, .04, .02)
    explicit = replace(obs, specimen_dims_m=dims, support_dims_m=dims, secondary_material=name)
    assert all(g.shape == "solid_block" and g.dims_m == dims for g in renderer._contact_geometry(explicit)[:2])


@pytest.mark.parametrize("name", ["porcelain", "ceramic", "glass"])
def test_dish_clink_falls_in_band(name, renderer):
    obs = extracted_contact([["impact", [name, "stainless_steel"]]], work=.080, speed=1., mass=.097)
    signal, _ = renderer.render_stream_window(obs)
    # The shallow cap's high-order rings now carry their full multipole
    # radiation; the old statistical normalization kept them artificially low.
    assert 8000 < listen_metrics(signal)[1] < 10000
    assert .03 < np.max(abs(playback(signal))) < .95


@pytest.mark.parametrize(("striker", "work"), [("hardwood", .055), ("steel", .022)],
                         ids=["hardwood", "steel"])
def test_backed_pad_keeps_pressure_port(renderer, striker, work):
    obs = extracted_contact([["impact", [striker, "vulcanized_rubber"]]], work=work, speed=1., mass=.10)
    plan = compile_obs(obs)
    assert plan.body_b.labels == ("pad_shear",)
    port, = plan.contacts[0].volume_radiators
    assert 100 < port.frequency_hz < 500 and port.puff_pa_per_n == 0


@pytest.mark.parametrize(("striker", "work"), [("hardwood", .055), ("steel", .022)],
                         ids=["hardwood", "steel"])
def test_free_pad_drops_its_pressure_port(renderer, striker, work):
    obs = extracted_contact([["impact", [striker, "vulcanized_rubber"]]], work=work, speed=1., mass=.10)
    a, b, table = renderer._contact_geometry(obs)
    free = compile_two_body_impact_plan(material(striker), material(b.material), a,
                 replace(b, support_boundary="free"), [ImpactEvent(.01, 1., energy_j=work)], table)
    assert not free.contacts[0].volume_radiators


@pytest.mark.parametrize(("striker", "work"), [("hardwood", .055), ("steel", .022)],
                         ids=["hardwood", "steel"])
def test_backed_pad_landing_stays_in_band(renderer, striker, work):
    from pad_reference import (
        PORT_TOLERANCE, landing_predicate, predicted_landing_dbfs,
        shear_reference,
    )

    obs = extracted_contact([["impact", [striker, "vulcanized_rubber"]]],
                            work=work, speed=1., mass=.10)
    plan = compile_obs(obs)
    signal, _ = renderer.render_stream_window(obs)
    _, center, band, (active, _) = listen_metrics(signal)
    a, b, _ = renderer._contact_geometry(obs)
    frequency, inertia, pressure = shear_reference(b, a, work)
    expected = predicted_landing_dbfs(striker, work, frequency, inertia)
    port, = plan.contacts[0].volume_radiators
    assert abs(port.frequency_hz/frequency-1) <= PORT_TOLERANCE
    assert abs(port.pressure_per_n/pressure-1) <= PORT_TOLERANCE
    assert abs(center/frequency-1) <= .15
    assert landing_predicate(active, expected)
    assert band(1500, 12000) < .01


def test_mount_damping_persists(renderer):
    def cup(kd, mount=None):
        return extracted_contact([["impact", ["aluminum", "steel"]]], work=.003525, speed=.0454, mass=.14,
                                 protocol={"contact_meter": "cup rim", "contact_materials": {"Support": {"kd": kd}}},
                                 mount=mount)
    bare, damped = cup(320), cup(650)
    assert [c.mount_damping_ns_m for c in (bare, cup(350), damped, cup(650, 0), cup(650, 80))] == [0, 0, 330, 0, 80]
    bare_bank, damped_bank = compile_obs(bare).body_b, compile_obs(damped).body_b
    rim = bare_bank.labels.index("shell")
    assert damped_bank.rt60_s[rim] < bare_bank.rt60_s[rim]/2
    tail = slice(round(.32*SR), None)
    plain = renderer.render_stream_window(bare)[0][tail]
    mounted = renderer.render_stream_window(damped)[0][tail]
    assert np.linalg.norm(mounted) < .5*np.linalg.norm(plain)
