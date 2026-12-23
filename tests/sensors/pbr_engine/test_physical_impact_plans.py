"""Impact and slide production-plan composition."""
from dataclasses import replace
import math
import zlib
import numpy as np
import pytest
from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    aperture_radiation, compile_two_body_slide_plan,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from physical_fixtures import (
    MECHANISMS,
    ROOT,
    canary_observations,
    compile_obs,
    observation,
    renderer,
    _high_energy_nest,
    _high_energy_tread,
    _loaded_slide_hit,
    _rolled_sphere_obs,
    extracted_contact,
)
from audio_metrics import (
    spectral,
)


def test_slide_miss_preserves_hit_prefix(renderer):
    observations = canary_observations()
    hit, _ = renderer.render_stream_window(observations["slide_hit"])
    miss, _ = renderer.render_stream_window(observations["slide_miss"])
    start = round(observations["slide_hit"].events[0].time_s*SR)
    np.testing.assert_array_equal(miss[:start], hit[:start])


def test_slide_plan_radiates_within_recorded_power(renderer):
    obs = canary_observations()["slide_miss"]
    a, _, table = renderer._contact_geometry(obs)
    m = material(a.material)
    plan = compile_two_body_slide_plan(m, m, a, table, obs.contact_mu)
    assert 900 < plan.cutoff_hz < 1300 and 0 < plan.structural_share < .5
    # Compare radiated work averaged over direction. The microphone above
    # the finite tabletop receives a stronger pressure than this average.
    seed = zlib.crc32(repr((a, table)).encode())
    omni = renderer._principled_slide(obs, replace(plan,
        baffle_radius_m=0.), obs.slip_speed_48k,
                                     obs.power_w_48k, seed)
    emitted = 4*math.pi*np.sum(omni**2)/(AIR_IMPEDANCE*SR)
    assert 0 < emitted < .001*np.sum(obs.power_w_48k)/SR


def test_slide_plan_scales_with_added_mass(renderer):
    obs = canary_observations()["slide_miss"]
    a, _, table = renderer._contact_geometry(obs)
    m = material(a.material)
    plan = compile_two_body_slide_plan(m, m, a, table, obs.contact_mu)
    twice_loaded = compile_two_body_slide_plan(m, m, replace(
        a, mass_kg=2*a.mass_kg), table, obs.contact_mu)
    assert twice_loaded.cutoff_hz < plan.cutoff_hz
    x, y_dim, h = table.dims_m
    thick = replace(table, dims_m=(x, y_dim, 2*h), mass_kg=2*table.mass_kg)
    # A thicker bench lengthens the moment arm but raises its flexural
    # impedance faster, so less tangential work becomes flexural once the
    # panel radiates through its coherent aperture.
    thicker = compile_two_body_slide_plan(m, m, a, thick, obs.contact_mu)
    assert thicker.structural_share < plan.structural_share
    direct = thicker.pressure_per_sqrt_w**2 * (1-thicker.structural_share)
    assert direct == pytest.approx(
        plan.pressure_per_sqrt_w**2*(1-plan.structural_share))


def test_box_modal_participation_tracks_strike_point():
    obs = observation("box", [(0., 0., 0.), (.42*.18, 0.,
        0.), (.013, -.031, 0.), (0., .04, 0.)])
    plan = compile_obs(obs)
    bank = plan.body_b
    center, edge = bank.per_event_pickup_gains[:2]
    ones = [i for i, label in enumerate(bank.labels) if label == "plate_11"]
    driven = [i for i in ones if abs(center[i]) > 1e-6]
    assert driven
    assert all(abs(edge[i]) < abs(center[i]) for i in driven)
    twos = [i for i, label in enumerate(bank.labels) if label == "plate_21"]
    assert any(abs(edge[i]) > 1e-6 and abs(center[i]) < 1e-9 for i in twos)
    # The higher center mobility shortens the Hertz pulse at equal speed.
    first, second = plan.contacts[:2]
    inverse = 1. / first.mass_eff_kg + sum(
        np.sum(b.per_event_pickup_gains**2 / b.mass_kg, axis=1)
        for b in (plan.body_a, plan.body_b))
    assert inverse[0] > inverse[1]
    ratio = first.law.tau_c_s / second.law.tau_c_s
    assert ratio == pytest.approx((inverse[1] / inverse[0])**.4)
    assert len(np.unique(bank.per_event_pickup_gains, axis=0)) == 4


def test_slide_hit_preserves_miss_prefix(renderer):
    hit = _loaded_slide_hit()
    miss = replace(hit, events=[], seed=9999)
    y_hit, _ = renderer.render_stream_window(hit)
    y_miss, meta = renderer.render_stream_window(miss)
    assert meta["events_count"] == 0
    np.testing.assert_array_equal(y_hit[:int(.21*SR)], y_miss[:int(.21*SR)])
    assert np.max(abs(y_miss[:300])) == 0 < np.max(abs(y_miss[300:]))
    assert np.max(abs(y_hit-y_miss)) > .01


def test_slide_plan_selects_poplar_strip(renderer):
    hit = _loaded_slide_hit()
    a, _, table = renderer._contact_geometry(hit)
    plan = compile_two_body_slide_plan(material(a.material),
        material(table.material), a, table, hit.contact_mu)
    from sensetwin.sensors.audio.pbr_engine.physics.graph import (
        compile_assembly, flat_table_scene,
    )

    spec = flat_table_scene(material=table.material, dims_m=table.dims_m,
                            thickness_m=table.dims_m[2])
    expected = compile_assembly(spec).bank.frequency_hz
    assert plan.strip == "poplar_wood"
    np.testing.assert_allclose(plan.receiver.frequency_hz, expected)


def test_native_contacts_superpose_linearly(renderer):
    o = observation("nest", [(0., 0., 0.), (.02, 0., .05)])
    events = [o.events[0], replace(o.events[1], time_s=.00501)]
    plan = compile_obs(replace(o, events=events))
    n = o.n_samples
    audio, f, df, pulses, deriv = renderer._principled_native(
        plan, n, np.ones(n))
    assert np.all(audio[:240] == 0) and np.max(abs(audio)) > 0
    np.testing.assert_allclose(f[240:240+pulses.shape[1]], pulses.sum(axis=0))
    np.testing.assert_allclose(df[240:240+deriv.shape[1]], deriv.sum(axis=0))
    assert abs(df.sum()) < 1e-8*max(abs(df))


def test_seating_decay_ignores_contact_count(renderer):
    o = observation("nest", [(0., 0., 0.), (.02, 0., .05)])
    events = [o.events[0], replace(o.events[1], time_s=.00501)]
    plan = compile_obs(replace(o, events=events))
    cup, bowl, _ = renderer._contact_geometry(o)
    decay = renderer._seating_decay(o, plan.contacts, cup, bowl)
    assert np.all(decay[:240] == 1) and 0 < decay[-1] < decay[241] <= 1
    np.testing.assert_array_equal(decay, renderer._seating_decay(
        o, plan.contacts[:1], cup, bowl))


def test_rolling_plan_uses_ball_surface(renderer):
    obs = _rolled_sphere_obs()
    a, b, table = renderer._contact_geometry(obs)
    args = (material(a.material), material(table.material),
            a, table, obs.contact_mu)
    roll = compile_two_body_slide_plan(*args, rolling=True)
    slide = compile_two_body_slide_plan(*args)
    assert roll.cutoff_hz < slide.cutoff_hz
    assert .25 <= roll.rolling_work_fraction <= .45


@pytest.mark.parametrize("ball", ["steel", "wood_medium"],
    ids=["steel", "wood-medium"])
def test_planar_rolling_load_drives_support_contact(renderer, ball):
    obs = extracted_contact([["roll", [ball, "hardwood"]]],
        work=.006, speed=.30, mass=.12)
    a, b, table = renderer._contact_geometry(obs)
    assert a.material == ball and b == table and b.shape == "flat_table"
    # Kinematic sidecars supply load and travel instead of friction power.
    active = np.arange(obs.n_samples)/SR < .2
    obs = replace(obs, events=[], power_w_48k=np.empty(0),
        load_n_48k=1.2*active,
                  slip_speed_48k=np.zeros(obs.n_samples),
                travel_speed_48k=.25*active)
    signal, _ = renderer.render_stream_window(obs)
    assert np.max(abs(signal)) > 1.e-5 and not np.any(signal[~active])
    silent, _ = renderer.render_stream_window(replace(obs,
        power_w_48k=np.zeros(obs.n_samples)))
    assert not np.any(silent)


@pytest.mark.parametrize(("point", "band"), [
    ((0., 0., 0.), (.004, .0045)),
    ((.42*.18, 0., 0.), (.007, .008)),
    ((.42*.18, .42*.14, 0.), (.0048, .0055)),
], ids=["center", "edge", "corner"])
def test_box_volume_pressure_is_band_limited(renderer, point, band):
    obs = replace(observation("box", [point], energy=.0058,
        velocity=.045, mass_kg=.07),
                  secondary_material="aluminum")
    plan = compile_obs(obs)
    contact, = plan.contacts
    assert all(
        port.coherent_bandwidth_hz < contact.cutoff_hz
        for port in contact.volume_radiators)
    signal, _ = renderer.render_stream_window(obs)
    radiators = tuple(port._replace(coherent_bandwidth_hz=math.inf)
                      for port in contact.volume_radiators)
    bypass = replace(contact, volume_radiators=radiators)
    modal, _, _, force, df = renderer._principled_native(
        plan, obs.n_samples, np.ones(obs.n_samples))
    a, _, table = renderer._contact_geometry(obs)
    renderer._radiate_contacts(modal, replace(plan, contacts=(
        bypass,)), force, df, zlib.crc32(repr((a, table)).encode()))
    # The sealed volume is now in the coupled panel bank. The centre
    # and edge modal transfer predict .00424 and .00744 before skin noise.
    assert plan.body_b.encloses_air
    assert band[0] < GLOBAL_MIC_GAIN * np.max(abs(signal)) < band[1]
    # Signed lid modes can cancel in the unfiltered sum. Measure diffraction
    # for each pressure transfer, isolating the volume radiator.
    for port in contact.volume_radiators:
        test_contact = replace(contact, volume_radiators=(
            port,), direct_pa_per_n_s=0., texture_pa_per_n=0.)
        filtered, raw = np.zeros_like(modal), np.zeros_like(modal)
        unfiltered = replace(test_contact, volume_radiators=(
            port._replace(coherent_bandwidth_hz=math.inf),))
        for dst, src in ((filtered,test_contact),(raw,unfiltered)):
            renderer._radiate_contacts(dst, replace(plan,
                contacts=(src,)), force, df, 0)
        f, powers = spectral(filtered)
        mask = f > 2*port.coherent_bandwidth_hz
        assert powers[mask].sum() < .3*spectral(raw)[1][mask].sum()


def test_tread_strike_uses_sphere_geometry(renderer):
    obs = _high_energy_tread()
    assert renderer._contact_geometry(obs)[0].shape == "solid_sphere"


@pytest.mark.parametrize("case", [_high_energy_nest, _high_energy_tread],
                         ids=["nest", "tread"])
def test_high_energy_impact_keeps_headroom(case, renderer):
    obs = case()
    signal, _ = renderer.render_stream_window(obs)
    assert np.isfinite(signal).all() and np.max(abs(signal)) > .05
    radiated = 4 * math.pi * np.sum(
        signal.astype(float) ** 2
    ) / (AIR_IMPEDANCE * SR)
    incoming = sum(0.5 * c.mass_eff_kg * c.velocity_m_s ** 2
                   for c in compile_obs(obs).contacts)
    assert 0.0 < radiated < incoming


@pytest.mark.parametrize("case", [_high_energy_nest, _high_energy_tread],
                         ids=["nest", "tread"])
def test_high_energy_contact_carries_event_energy(case):
    obs = case()
    contact = compile_obs(obs).contacts[0]
    work = .5*contact.mass_eff_kg*contact.velocity_m_s**2
    assert work == pytest.approx(obs.events[0].energy_j)


def _edge_work(plate, blade, cutoff, dashpot):
    from sensetwin.sensors.audio.pbr_engine.physics.body import (
        compile_body_resonator,
    )

    transit = min(blade.dims_m[:2]) / math.sqrt(9.81 * max(plate.dims_m))
    radiated = stored = 0.
    for body in (plate, replace(blade, shape="flat_plate")):
        bank = compile_body_resonator(material(body.material), body)
        # Integrate each mode's energy decay from a filtered unit impulse.
        initial = cutoff**8 / (cutoff**8 + bank.frequency_hz**8)
        rate = math.log(1.e6) * (1 / bank.rt60_s + 1 / transit)
        rate += dashpot / bank.mass_kg
        velocity_integral = initial / (bank.mass_kg * rate)
        radiated += bank.radiation_resistance @ velocity_integral
        stored += initial.sum()
    assert 0 < radiated < stored
    return radiated / stored


@pytest.mark.parametrize("dashpot", [0., 120.])
def test_edge_sliding_plan_radiates_stored_energy(dashpot):
    alu = material("aluminum")
    stl = material("steel")
    blade = BodyGeometrySpec("aluminum", "solid_block",
        0.08, (0.12, 0.04, 0.002), 0.002, contact_radius_m=0.001)
    plate = BodyGeometrySpec("steel", "flat_plate", 1.2, (
        0.30, 0.30, 0.002), 0.002, "table_resting")
    plan_edge = compile_two_body_slide_plan(alu, stl, blade,
        plate, 0.35, guided=True, edge_contact=True, contact_kd=dashpot)
    eff = aperture_radiation(plan_edge.receiver, plan_edge.cutoff_hz)
    # The edge share is the aperture's radiated fraction, not a first-pass
    # impedance transmission.
    assert eff > 0.0
    assert plan_edge.edge_pressure_per_sqrt_w > 0.0001
    emitted = 2 * math.pi * plan_edge.edge_pressure_per_sqrt_w**2
    angle_sq = (max(blade.dims_m) / max(plate.dims_m))**2 / 6
    fraction = _edge_work(plate, blade, plan_edge.cutoff_hz, dashpot)
    assert emitted / AIR_IMPEDANCE == pytest.approx(angle_sq * fraction)
