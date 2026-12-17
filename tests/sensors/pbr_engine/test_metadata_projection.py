"""Production metadata projections with independently controlled contact traces."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

import group_cases as cases
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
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
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.extraction.evidence_paths import (
    _find_evidence_files,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material
from test_physical_plan_gates import renderer

CASES = json.loads((Path(__file__).parent / "data/p1_body_evidence.json").read_bytes())
SHAPES = [
    ("solid_cylinder", "flat_plate"), ("solid_cylinder", "open_cyl_vessel"),
    ("solid_sphere", "closed_hollow_box"), ("solid_block", "thin_bowl_shell"),
    ("solid_block", "solid_block"), ("open_cyl_vessel", "thin_bowl_shell"),
    ("thin_bowl_shell", "wire_rack"), ("solid_block", "solid_block"),
    ("solid_block", "fixed_wall"), ("solid_sphere", "solid_sphere"),
    ("solid_sphere", "solid_block"), ("solid_sphere", "porous_mat"),
    ("solid_block", "flat_plate"), ("solid_block", "solid_block"),
    ("solid_sphere", "stair_tread"),
]


def _no_case_check(*_):
    pass


def _rail_slab_pair(a, b, obs, table, pair):
    assert a.dims_m == (.025, .060, .025) and b.dims_m == (.24, .16, .018)
    assert b.support_boundary == "rail_supported"


def _thin_cylinder_pair(a, b, obs, table, pair):
    assert b.dims_m[:2] == (.043, .12) and obs.primary_radius_m == .00432
    expected = (0. if pair["damping_scale"] > 1
                else max(0., obs.contact_kd-320))
    assert b.mount_damping_ns_m == expected


def _block_pair(a, b, obs, table, pair):
    assert a.dims_m == (.06,)*3 and b.dims_m == (.07,)*3


def _porous_top_pair(a, b, obs, table, pair):
    assert b.dims_m[-1] == .006


def _slide_surface_pair(a, b, obs, table, pair):
    assert obs.separate_slide_surface and table is None


def _flat_pair(a, b, obs, table, pair):
    assert a.dims_m == b.dims_m == (.09, .045, .012)


def _rolling_cascade_pair(a, b, obs, table, pair):
    assert a.radius_m == .02 and obs.is_rolling_cascade


CASE_CHECKS = {0: _rail_slab_pair, 1: _thin_cylinder_pair, 4: _block_pair,
               11: _porous_top_pair, 12: _slide_surface_pair,
               13: _flat_pair, 14: _rolling_cascade_pair}


@pytest.mark.parametrize(
    "index, check",
    [(i, CASE_CHECKS.get(i, _no_case_check)) for i in range(len(CASES))],
    ids=[c["id"] for c in CASES])
@pytest.mark.parametrize("selection", tuple("ABCD"))
def test_source_metadata_compiles_to_body_pair(
        tmp_path, index, selection, check):
    case = CASES[index]
    spec = case["spec"]
    pair = spec["variants"][selection]
    ev = {"time_s": .02, "energy_j": .003, "v_impact_m_s": .3}
    drv = tmp_path/"driver.npz"
    np.savez(drv, times=[0., .02, .1], events_json=json.dumps({
        "power_source": pair["power_source"], "events": [ev]}))
    evidence = {}
    for name, doc in (("spec", spec), ("protocol", case["protocols"][selection])):
        path = tmp_path/(name+".json")
        path.write_text(json.dumps(doc), encoding="utf8")
        evidence[name+"_json"] = str(path)
    row = dict(driver=str(drv), evidence_files=evidence, scene_channels=case["channels"][selection], variant=selection)
    obs = extract_scene_observation(row, {"canonical": tmp_path, "contacts": tmp_path}, .12)
    a, b, table = PBRPhysicalRenderer._contact_geometry(obs)
    assert (a.shape, b.shape) == SHAPES[index]
    assert (a.material, b.material) == tuple(resolve_si_material(pair[key+"_material"]).name
                                               for key in ("specimen", "support"))
    assert a.mass_kg == pytest.approx(pair["specimen_mass_kg"])
    if pair["support_mass_kg"] is None:
        assert b.is_static and obs.target_mass_kg is None and b.mass_kg != .065
    else:
        assert (b.modal_mass_kg or b.mass_kg) == pytest.approx(pair["support_mass_kg"])
    assert obs.reduced_contact_radius_m == pair["reduced_contact_radius_m"]
    assert obs.contact_mu == pair["mu_sliding"]
    assert table is None or table.material == obs.support_table_material
    check(a, b, obs, table, pair)
    plan = compile_two_body_impact_plan(resolve_si_material(a.material), resolve_si_material(b.material),
                a, b, [ImpactEvent(.02,.3,energy_j=.003)], table,
                obs.contact_kd, pair_contact_radius_m=obs.reduced_contact_radius_m)
    c, = plan.contacts
    assert .5*c.mass_eff_kg*c.velocity_m_s**2 == pytest.approx(.003)
    assert np.isfinite(plan.body_b.frequency_hz).all()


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
        return np.sort([f for kind,f in _block_frequencies(mat,sizes*scale) if kind=="weyl"])
    lower, upper = modes(.99999), modes(1.00001)
    assert len(lower) == len(upper) == 18
    np.testing.assert_allclose(lower,upper,rtol=.00003)


def test_evidence_ignores_other_variant_config(tmp_path):
    (tmp_path/"A_config.json").write_text("{}")
    assert "config_json" not in _find_evidence_files(tmp_path,dict(evidence_dir=tmp_path,variant="C"))


def test_box_strike_offsets_follow_receiver_frame(tmp_path):
    case = CASES[2]
    evidence = {}
    for name, doc in (("spec",case["spec"]),("protocol",case["protocols"]["C"])):
        p = tmp_path/(name+".json")
        p.write_text(json.dumps(doc))
        evidence[name+"_json"] = p
    states = tmp_path/"poses.npz"
    poses = np.zeros((2,2,7))
    poses[:,0,:3] = [.4,.1,.1]   # receiver, rotated 90 degrees about z
    poses[:,0,5:] = math.sqrt(.5)
    poses[:,1,:3] = [.4,.165,.195]
    poses[:,1,6] = 1.
    np.savez(states,poses_xyzw=poses,object_order=["support","specimen"],fps=30.)
    evidence["states_npz"] = states
    driver = tmp_path/"driver.npz"
    np.savez(driver,times=[0.,.02],events_json=json.dumps({"events":[{"time_s":.02,"energy_j":.003}]}))
    obs = extract_scene_observation(dict(driver=driver, variant="C",scene_channels=case["channels"]["C"],
                                         evidence_files=evidence),dict(canonical=tmp_path,contacts=tmp_path),.12)
    event, = obs.events
    np.testing.assert_allclose([event.rel_dx_m,event.rel_dy_m,event.rel_dz_m],[.065,0.,.095],atol=1e-12)


def test_idle_fracture_classifies_from_config(tmp_path):
    driver = tmp_path/"driver.npz"
    config = tmp_path/"config.json"
    config.write_text(json.dumps({"scene":{"board":{},"piece_0":{}}}))
    np.savez(driver,times=[0.,.1],power_w=[0.,0.],event_energy_j=[0.,0.])
    obs = extract_scene_observation(dict(driver=driver,scene_channels=[],evidence_files={"config_json":config}),
                                    dict(canonical=tmp_path,contacts=tmp_path),.15)
    assert obs.verified_non_contact and obs.mechanism_kind == "soft_deform_fracture"


def _no_bubble_check(obs):
    pass


def _no_bubbles(obs):
    assert not np.any(obs.bubble_rate_48k)


@pytest.mark.parametrize(
    ("channels", "power", "work", "expected", "bubble_check"), [
        ([["impact", ["steel block", "bare basin"]]], 0., .017006,
         "solid_block_slide_impact", _no_bubbles),
        ([["fluid", ["liquid", "receiver"]],
          ["impact", ["liquid", "receiver"]]], .04, .000548,
         "fluid_basin_stir", _no_bubble_check),
        ([["fluid", ["liquid", "receiver"]],
          ["impact", ["object", "basin"]]], .08, .017006,
         "fluid_basin_stir", _no_bubble_check),
        ([], 0., 0., "silent_contact", _no_bubble_check),
    ], ids=["impact-slide", "fluid-stir", "fluid-impact", "silent"])
def test_basin_mechanism_follows_recorded_work(
        tmp_path, channels, power, work, expected, bubble_check):
    t = np.arange(64)*.05
    energy = np.zeros_like(t)
    energy[10] = work
    drv = tmp_path/"driver.npz"
    np.savez(drv,times=t,power_w=np.full_like(t,power),event_energy_j=energy)
    obs = extract_scene_observation(dict(driver=str(drv),scene_channels=channels),
                                    {"canonical":str(tmp_path),"contacts":str(tmp_path)},3.2)
    assert obs.mechanism_kind == expected
    assert obs.verified_non_contact == (not (work or power))
    assert sum(e.energy_j for e in obs.events) == pytest.approx(work)
    bubble_check(obs)


def test_unmetered_roll_renders_collision_audio(tmp_path, renderer):
    t = np.arange(30)*.02
    e = np.zeros_like(t)
    e[20] = .002
    drv, side = tmp_path/"driver.npz", tmp_path/"contact.npz"
    np.savez(drv,times=t,power_w=t*0,event_energy_j=e)
    np.savez(side,times=t,support_load_n=t*0+1.2,slip_speed_m_s=t*0,traversal_speed_m_s=t*0+.2)
    obs = extract_scene_observation(dict(driver=str(drv),contact_npz_path=str(side),
            scene_channels=[["roll",["wood","hardwood"]]]),{"canonical":tmp_path,"contacts":tmp_path},.6)
    assert not len(obs.power_w_48k) and obs.events[0].energy_j == .002
    audio,_ = renderer.render_stream_window(obs)
    assert np.any(audio[:int(.39*SR)])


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
    from test_physical_plan_gates import observation
    from dataclasses import replace
    obs = replace(observation("wood"), primary_shape="solid_cylinder", secondary_shape="flat_plate",
                  primary_geometry_basis=basis, secondary_geometry_basis=basis,
                  primary_dims_m=(.025,.06,.025), secondary_dims_m=(.24,.16,.018),
                  support_boundary_b="rail_supported", target_mass_kg=.45)
    assert obs.reduced_contact_radius_m is None and not obs.scene_bodies
    _, meta = renderer.render_stream_window(obs)
    assert meta["resolved_contact"] is resolved


def _rail_binding(spacing):
    """The slab, baseplate and bench of one measured rail fixture."""
    from sensetwin.sensors.audio.pbr_engine.physics.graph.body_scene import (
        BodyContext,
        body_spec,
        contact_points,
    )
    from sensetwin.sensors.audio.pbr_engine.physics.group.rail import (
        rail_binding,
    )
    wood = resolve_si_material("hardwood")
    board = BodyGeometrySpec(
        wood.name, "flat_plate", .45, (.24, .16, .018), .018,
        "rail_supported", rail_spacing_m=spacing,
        rail_radius_m=.008, flexural_modulus_pa=1.2e9,
        fixture_mass_kg=4.87, fixture_footprint_m=(.3, .23),
        fixture_thickness_m=.008, fixture_offset_m=(0., .1),
    )
    table = BodyGeometrySpec(wood.name, "flat_table", 34.56,
                             (1.2, .8, .05))
    context = BodyContext(
        geom=board, mat=wood, points=contact_points(board, None),
        support_table=table, resolved_contact=True, bound=True,
    )
    return rail_binding(body_spec(context), board, table, wood, .45)


def _rail_group(spacing):
    """The compiled bank of one measured rail fixture."""
    from sensetwin.sensors.audio.pbr_engine.physics.group import (
        compile_group_plan,
    )
    objects, holds = _rail_binding(spacing)
    plan = compile_group_plan(
        objects, holds, preloads=cases.measured_preloads(objects, holds),
    )
    return plan.groups[0].compiled.bank


def _rail_slab_elastic_modes(bank):
    rows = [(hz, label.rsplit(":", 1)[-1])
            for hz, label in zip(bank.frequency_hz, bank.labels)
            if label.startswith("b.plate:plate_")]
    edges = [hz for hz, name in rows if name.startswith("plate_edge_")]
    bending = [hz for hz, name in rows if name.rsplit("_", 1)[-1].isdigit()]
    return edges+bending, edges


@pytest.mark.parametrize("spacing", [.17, .20], ids=["170mm", "200mm"])
def test_the_three_object_group_follows_the_rail_fixture(spacing):
    """The assembled bank agrees with the independent Kirchhoff oracle."""
    from rail_reference import (
        MODE_TOLERANCE, first_coupled_hz, first_slab_bending_hz,
    )

    bank = _rail_group(spacing)
    owners = {label.split(":")[0] for label in bank.labels}
    assert owners == {"b.plate", "baseplate.plate", "bench.plate"}
    coupled = first_coupled_hz(spacing)
    assert abs(bank.frequency_hz[0]/coupled-1) <= MODE_TOLERANCE
    slab, edge_modes = _rail_slab_elastic_modes(bank)
    assert edge_modes  # the condensed rim participates in the slab bank
    expected = first_slab_bending_hz(spacing)
    assert abs(min(slab)/expected-1) <= MODE_TOLERANCE


def test_independent_rail_oracle_tracks_spacing_and_line_coupling():
    from rail_reference import (
        Plate, WOOD, first_coupled_hz, first_slab_bending_hz, mode_relative,
    )

    narrow = first_slab_bending_hz(.17)
    wide = first_slab_bending_hz(.20)
    assert narrow > wide  # the slab mode softens as the bearing span grows
    assert first_coupled_hz(.17) == pytest.approx(316.013, rel=.02)
    uncoupled = Plate(WOOD, (.24, .16, .018)).frequency(1, 1)
    assert not mode_relative(uncoupled, first_coupled_hz(.17))


def _rail_tap_spec(spacing):
    """Compose the measured rail group without adding a direct striker bank."""
    from sensetwin.sensors.audio.pbr_engine.physics.group import (
        compile_group_plan,
        compose_group,
    )
    objects, holds = _rail_binding(spacing)
    plan = compile_group_plan(
        objects, holds, preloads=cases.measured_preloads(objects, holds),
    )
    return compose_group(plan.groups[0].group)


def _rail_tap_event():
    """The captured center strike, now bound to its two authored ports."""
    from dataclasses import replace
    from sensetwin.sensors.audio.pbr_engine.core.observation import (
        DiscreteStrikeEvent,
    )
    measured = ContactRecord.measured(
        .02, (.06836, .0035, 37.25),
        (ContactRecord.sustained(.02, .0035, 19.53, 2.45e-6),
         ContactRecord.sustained(.02417, .005, 14.14, 2.45e-6),
         ContactRecord.sustained(.03250, .0005, 16.14, 2.45e-6)),
    )
    contact = replace(
        measured, port_b="b.plate.p0", normal=(0., 0., -1.),
    )
    return DiscreteStrikeEvent(
        .02, .0029426, v_impact_m_s=.04001, tau_c_s=.0003,
        rel_r_xy_m=.0002, rel_dz_m=.04, rel_dx_m=-.0002,
        contact=contact,
    )


def _rail_tap_observation(spacing):
    """The measured center tap as an authored assembly observation."""
    from dataclasses import replace
    from test_physical_plan_gates import observation

    obs = observation(
        "wood", points=[(-.0002, 0., .04)], mass_kg=.318086,
        target_mass_kg=.44928, energy=.0029426, velocity=.04001,
        primary_shape="solid_cylinder", secondary_shape="flat_plate",
        primary_dims_m=(.025, .06, .025),
        secondary_dims_m=(.24, .16, .018),
        support_boundary_b="rail_supported",
        support_table_material="hardwood", table_dims_m=(1.2, .8, .05),
        primary_geometry_basis="physical_spec",
        secondary_geometry_basis="physical_spec",
        support_flexural_modulus_pa=1.2e9, rail_spacing_m=spacing,
        rail_radius_m=.008, fixture_mass_kg=4.87,
        fixture_footprint_m=(.3, .23), fixture_thickness_m=.008,
        fixture_offset_m=(0., .1), reduced_contact_radius_m=.018)
    event = _rail_tap_event()
    obs = replace(
        obs, mechanism_kind="assembly_impact",
        assembly_spec=_rail_tap_spec(spacing),
        primary_material="aluminum", secondary_material="hardwood",
        events=[event],
    )
    return obs, event


def _rail_tap_contact(_renderer, spacing):
    """Measured force inputs; pulse reconstruction stays independent."""
    from rail_tap_reference import TapContact

    _, event = _rail_tap_observation(spacing)
    return TapContact(*event.measured_load)


@pytest.mark.parametrize("peak", [25., 37.25, 100.],
                         ids=["sharp", "measured", "soft"])
def test_independent_tukey_pulse_conserves_force_evidence(peak):
    from rail_tap_reference import TapContact, _contact_pulse

    contact = TapContact(.06836, .0035, peak)
    pulse = _contact_pulse(contact)
    assert len(pulse) == math.ceil(contact.duration_s*48000)
    assert pulse.sum()/48000 == pytest.approx(contact.impulse_ns, rel=1e-13)
    assert pulse.min() >= 0.
    assert pulse.max() <= contact.peak_force_n*(1+1e-12)
    if peak <= 2*contact.impulse_ns/contact.duration_s:
        assert pulse.max() == pytest.approx(peak, rel=1e-12)


def test_tap_window_prediction_uses_coherent_pressure():
    from rail_tap_reference import _window_prediction, audio_band_window

    time = np.arange(384)/48000.
    tone = np.sin(2*math.pi*1500*time)
    hz = np.array([300., 900.])
    audible = np.ones(2, dtype=bool)
    coherent = _window_prediction(
        hz, np.vstack((tone, tone)), audible, 0., .004)
    cancelled = _window_prediction(
        hz, np.vstack((tone, -tone)), audible, 0., .004)
    assert coherent["frequency_hz"] == pytest.approx(1500.)
    assert coherent["max_240hz_pct"] == pytest.approx(
        audio_band_window(2*tone[:192])["max_240hz_pct"])
    assert cancelled == {"frequency_hz": None, "max_240hz_pct": None}


def _assert_tap_windows(hit, expected, tapered):
    """Compare measured windows with the coherent independent prediction."""
    from rail_reference import modal_gamma, mode_relative

    for name in ("attack", "body", "tail"):
        assert mode_relative(hit[name]["spectral_peak_hz"],
                             expected[name]["frequency_hz"])
    for name in ("attack", "body"):
        measured = hit["peak_relative_hann"][name]["spectral_peak_hz"]
        assert mode_relative(measured, tapered[name]["spectral_peak_hz"])
    assert hit["peak_relative_hann"]["attack"]["max_240hz_pct"] == (
        pytest.approx(tapered["attack"]["max_240hz_pct"], abs=2.))
    for name in ("body", "tail"):
        assert hit[name]["max_240hz_pct"] == pytest.approx(
            expected[name]["max_240hz_pct"], abs=3.)
    gamma = modal_gamma(expected["body"]["frequency_hz"])
    floor = hit["peak_dbfs"]-8.685889638*gamma*.08-32
    assert hit["tail"]["rms_dbfs"] >= floor


def _single_tap_hit(renderer, spacing=.17):
    """Render the measured rail bank with the original two-body contact law."""
    from scripts.measure_single_tap import measure
    from rail_tap_reference import audio_band_window

    obs, event = _rail_tap_observation(spacing)
    y, _ = renderer.render_stream_window(obs)
    hit = measure(y, SR, event.time_s)
    onset = round(event.time_s*SR)
    attack = y[onset:onset+round(.008*SR)]
    peak = onset+int(np.argmax(abs(y[onset:onset+round(.008*SR)])))
    tapered = y[peak:peak+round(.008*SR)]
    hit["attack"]["spectral_peak_hz"] = audio_band_window(
        attack, low_hz=200.)["spectral_peak_hz"]
    hit["peak_relative_hann"]["attack"]["spectral_peak_hz"] = (
        audio_band_window(tapered, taper=True, low_hz=200.)["spectral_peak_hz"])
    return hit


@pytest.mark.parametrize("spacing", [.17, .20], ids=["170mm", "200mm"])
def test_single_tap_envelope_decays_cleanly(renderer, spacing):
    """Decay agrees with independent material loss and retains its mode."""
    from rail_reference import rail_decay_predicate
    from rail_tap_reference import (
        dominant_tap_hann_windows, dominant_tap_settling_ms,
        dominant_tap_windows,
    )

    hit = _single_tap_hit(renderer, spacing)
    contact = _rail_tap_contact(renderer, spacing)
    expected = dominant_tap_windows(spacing, contact)
    tapered = dominant_tap_hann_windows(spacing, contact)
    settling = dominant_tap_settling_ms(spacing, contact)
    assert rail_decay_predicate(
        hit, expected["body"]["frequency_hz"], expected_ms=settling)
    _assert_tap_windows(hit, expected, tapered)
    assert -60 < hit["peak_dbfs"] < -10


@pytest.mark.parametrize("spacing", [.17, .20], ids=["170mm", "200mm"])
def test_single_tap_attack_is_midband_weighted(renderer, spacing):
    """Attack, body and tail stay on the independently predicted mode."""
    from rail_reference import mode_relative
    from rail_tap_reference import (
        dominant_tap_hann_windows, dominant_tap_windows,
    )

    hit = _single_tap_hit(renderer, spacing)
    contact = _rail_tap_contact(renderer, spacing)
    expected = dominant_tap_windows(spacing, contact)
    expected_tapered = dominant_tap_hann_windows(spacing, contact)
    assert mode_relative(hit["attack"]["spectral_peak_hz"],
                         expected["attack"]["frequency_hz"])
    assert mode_relative(
        hit["peak_relative_hann"]["attack"]["spectral_peak_hz"],
        expected_tapered["attack"]["spectral_peak_hz"])
    assert hit["attack"]["edge_pct"] <= 2
    measured_tapered = hit["peak_relative_hann"]["attack"]
    assert measured_tapered["max_240hz_pct"] == pytest.approx(
        expected_tapered["attack"]["max_240hz_pct"], abs=2.)
    for name in ("body", "tail"):
        assert mode_relative(hit[name]["spectral_peak_hz"],
                             expected[name]["frequency_hz"])
