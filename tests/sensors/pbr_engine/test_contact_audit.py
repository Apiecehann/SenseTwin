import json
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
    _table_modes,
    cantilever_bank,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    _slide_plate_efficiency,
    compile_two_body_slide_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
    pipeline,
)
from sensetwin.sensors.audio.pbr_engine.physics.contact import (
    reduced_modulus,
)
from sensetwin.sensors.audio.pbr_engine import distributed_contact
from sensetwin.sensors.audio.pbr_engine.evidence_geometry import rigid_fields, tread_at_point
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material as material
from fixtures import tape_observation
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from golden import assert_canary
from test_metadata_projection import CASES
from test_physical_plan_gates import observation, renderer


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


def test_the_stated_receptance_softens_the_contact_pulse(monkeypatch):
    mat, box, _ = _thin_wood_lid()
    rider = BodyGeometrySpec(mat, "solid_sphere", .02, (.02, .02, .02))
    events = [ImpactEvent(.1, .3)]
    scene = compile_two_body_impact_plan(mat, mat, rider, box, events)
    monkeypatch.setattr(pipeline, "plate_contact", lambda compiled: False)
    rigid = compile_two_body_impact_plan(mat, mat, rider, box, events)
    assert not rigid.body_b.mass_normalized_drives
    assert (scene.contacts[0].law.tau_c_s
            > rigid.contacts[0].law.tau_c_s)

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


def extracted(tmp_path, index, poses, events):
    case = CASES[index]
    selection = "C"
    pair = case["spec"]["variants"][selection]
    times = np.arange(len(poses))/100
    evidence = {}
    for name, document in (("spec", case["spec"]), ("protocol", case["protocols"][selection])):
        path = tmp_path/(name+".json")
        path.write_text(json.dumps(document))
        evidence[name+"_json"] = path
    evidence["states_npz"] = tmp_path/"states.npz"
    np.savez(evidence["states_npz"], poses_xyzw=poses, fps=100., object_order=["specimen","support"])
    drv = tmp_path/"driver.npz"
    np.savez(drv, times=times, power_w=np.ones(len(times))*.01,
             events_json=json.dumps(dict(power_source=pair["power_source"], events=events)))
    return extract_scene_observation(dict(variant=selection, driver=drv, evidence_files=evidence,
                                          scene_channels=case["channels"][selection]),
                                     dict(canonical=tmp_path, contacts=tmp_path), len(times)/100)


def _translation_poses():
    poses = np.zeros((10, 2, 7))
    poses[:, :, 6] = 1.
    poses[:, :, 0] = np.arange(10)[:, None]*.003
    return poses


def test_table_translation_yields_the_measured_slip_speed(tmp_path):
    blocks = extracted(tmp_path, 7, _translation_poses(), [])
    assert blocks.support_table_material
    assert blocks.slip_speed_48k[-1] == pytest.approx(.3, rel=.001)


def test_wall_translation_uses_the_table_as_slide_surface(tmp_path):
    wall = extracted(tmp_path, 8, _translation_poses(), [])
    assert (wall.slide_surface_material == wall.support_table_material
            != wall.secondary_material)


def test_rolling_arm_partitions_recoverable_normal_work():
    m, wood = material("phenolic_sphere"), material("hardwood")
    sphere = BodyGeometrySpec(m, "solid_sphere", .3, (.03,)*3)
    table = BodyGeometrySpec(wood, "flat_table", 20., (1., .65, .035))
    def plan(arm):
        return compile_two_body_slide_plan(m, wood, sphere, table, .45, rolling=True, rolling_friction_m=arm)
    short, long = plan(.0001), plan(.001)
    assert 0 < long.normal_pressure_per_sqrt_w < short.normal_pressure_per_sqrt_w
    arm = short.roughness_m*math.sqrt(1-short.bump_slope**2)
    ratio = math.hypot(arm, .0001)/math.hypot(arm, .001)
    assert long.normal_pressure_per_sqrt_w/short.normal_pressure_per_sqrt_w == pytest.approx(ratio)
    assert 2*math.pi*short.normal_pressure_per_sqrt_w**2 < AIR_IMPEDANCE


def _free_block_slide():
    """A free hardwood block on a hardwood table with a slide plan builder."""
    wood = material("hardwood")
    block = BodyGeometrySpec(wood, "solid_block", .1, (.05, .04, .04))
    table = BodyGeometrySpec(wood, "flat_table", 16.38, (1., .65, .035))

    def slide_plan(b=block, t=table, **motion):
        return compile_two_body_slide_plan(wood, wood, b, t, .2, **motion)

    return wood, block, table, slide_plan


def test_free_block_traction_projects_table_modes():
    wood, block, table, slide_plan = _free_block_slide()
    free = slide_plan()
    normal = compile_body_resonator(wood, table)
    for i, (m, n, hz) in enumerate(_table_modes(wood, table)):
        # The bank's frequencies come from the table's scene; this helper
        # re-derives them independently, so agree to a rounding error.
        assert hz == pytest.approx(normal.frequency_hz[i], rel=1.e-12)
        # Average the plane wave on the rectangular face by midpoint
        # quadrature and average the two orthogonal moment drives in power.
        u = (np.arange(128)+.5)/128-.5
        kx, ky = m*math.pi/table.dims_m[0], n*math.pi/table.dims_m[1]
        l, w, _ = block.dims_m
        footprint = abs(np.cos(kx*l*u).mean()*np.cos(ky*w*u).mean())
        moment = table.dims_m[2]*math.hypot(kx, ky)/math.sqrt(8)
        projection = footprint*math.hypot(
            moment, math.sqrt(2)*free.roughness_m/math.sqrt(l*w))
        assert free.receiver.gain_rad[i]/normal.gain_rad[i] == pytest.approx(
            projection, rel=1e-5)


def test_traction_projection_sets_the_structural_share():
    wood, block, table, slide_plan = _free_block_slide()
    free = slide_plan()
    normal = compile_body_resonator(wood, table)
    # The same projected modal energy must reach the pressure allocation.
    band = 1/(1+(normal.frequency_hz/free.cutoff_hz)**8)
    c2 = (band @ free.receiver.radiation_magnitude**2)/(band @ normal.radiation_magnitude**2)
    impedance = math.sqrt(reduced_modulus(wood, wood)*wood.density_kg_m3)
    local = 4*AIR_IMPEDANCE*impedance/(AIR_IMPEDANCE+impedance)**2
    bending = (1-local)*_slide_plate_efficiency(wood, table, free.cutoff_hz)*c2
    assert free.structural_share == pytest.approx(bending/(local+bending))


def _thin_table(block, table):
    return dict(t=replace(table, dims_m=(1., .65, .01),
                          mass_kg=table.mass_kg*.01/.035))


def _wide_block(block, table):
    return dict(b=replace(block, dims_m=(.14, .12, .04)))


@pytest.mark.parametrize("change", [_thin_table, _wide_block],
                         ids=["thin-table", "wide-block"])
def test_contact_geometry_lowers_structural_power(change):
    wood, block, table, slide_plan = _free_block_slide()
    free = slide_plan()

    def structural_power(plan):
        return plan.pressure_per_sqrt_w**2*plan.structural_share

    changed = slide_plan(**change(block, table))
    assert 0 < structural_power(changed) < structural_power(free)


@pytest.mark.parametrize("motion", [dict(guided=True), dict(rolling=True)],
                         ids=["guided", "rolling"])
def test_slide_motion_keeps_the_normal_receiver(motion):
    wood, block, table, slide_plan = _free_block_slide()
    normal = compile_body_resonator(wood, table)
    plan = slide_plan(**motion)
    np.testing.assert_array_equal(plan.receiver.gain_rad, normal.gain_rad)
    assert plan.pressure_credit_per_w is None


def _free_block_trace(renderer):
    """A principled slide trace that only pays for its own credit."""
    _, _, _, slide_plan = _free_block_slide()
    free = slide_plan()
    obs = observation("wood", [])
    t = np.arange(6000)/SR
    power = np.where((t < .035) | (t > .075), .04, 0.)
    speed = .2+t

    def trace(n):
        return renderer._principled_slide(obs, free, speed[:n], power[:n], 73)

    return trace, trace(len(t)), free, power


def test_slide_trace_spends_only_its_credit(renderer):
    from scipy.signal import welch

    trace, pressure, free, power = _free_block_trace(renderer)
    assert np.any(pressure)
    n = len(power)
    speed = .2+np.arange(n)/SR
    obs = observation("wood", [])
    half = renderer._principled_slide(obs, free, speed, .5*power, 73)
    np.testing.assert_allclose(
        half, pressure/math.sqrt(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(trace(2073), pressure[:2073])

    metered = replace(obs, n_samples=n, duration_s=n/SR,
                      power_w_48k=power)
    pcm, meta = renderer._finalize_pressure(pressure, metered)
    gained = GLOBAL_MIC_GAIN*pressure.astype(float)
    expected = np.clip(gained.astype(np.float32), -1., 1.)
    np.testing.assert_array_equal(pcm, expected)
    assert pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm))
    assert np.max(np.abs(pcm)) <= 1.

    budget = meta["pressure_budget"]
    assert budget["clipped"] == bool(np.any(np.abs(gained) >= 1.))
    source_energy = 4*math.pi*np.sum(pressure**2)/(AIR_IMPEDANCE*SR)
    pcm_energy = 4*math.pi*np.sum(
        (pcm.astype(float)/GLOBAL_MIC_GAIN)**2)/(AIR_IMPEDANCE*SR)
    assert budget["source_reference_energy_j"] == pytest.approx(
        pcm_energy, rel=1e-15)
    assert budget["credited_work_j"] == pytest.approx(
        np.sum(power)/SR, rel=1e-15)
    assert 0. < source_energy <= budget["credited_work_j"]*(1+1e-12)

    texture = renderer._principled_slide(
        obs, replace(free, structural_share=0., click_share=0.),
        speed, power, 73)
    freq, psd = welch(texture, SR, nperseg=2048)
    assert freq[psd.argmax()] >= 50
    assert psd[freq < 50].sum() < .05*psd.sum()


def test_slide_trace_is_prefix_exact(renderer):
    trace, y, _, _ = _free_block_trace(renderer)
    np.testing.assert_array_equal(trace(2073), y[:2073])


_WALL_WIDTH, _WALL_HEIGHT, _WALL_THICK = .36, .18, .035


def _wall_points():
    width, height = _WALL_WIDTH, _WALL_HEIGHT
    return [(0, 0, -height/2), (0, -.015, -.0686), (0, -.025, -.0686),
            (0, 0, height/2), (width/2, 0, height/2)]


def _wall_bank(stock, thickness, bench, strikes=None):
    width, height = _WALL_WIDTH, _WALL_HEIGHT
    wall = BodyGeometrySpec(
        stock, "fixed_wall", stock.density_kg_m3*width*height*thickness,
        (width, height, thickness), support_boundary="fixed_static")
    return compile_body_resonator(
        stock, wall, bench, _wall_points() if strikes is None else strikes)


def test_wall_face_packing_keeps_world_axes():
    from sensetwin.sensors.audio.pbr_engine.evidence_geometry import (
        body_geometry,
    )
    wood = material("hardwood")
    # Height can exceed width. Preserve the world axes when packing the face.
    shape, dims, _, _ = body_geometry(
        dict(role="wall"), dict(wall_size_m=(.18, .02, .36)), None, wood.name)
    assert (shape, dims) == ("fixed_wall", (.18, .36, .02))


def test_wall_panel_modes_match_a_slender_beam():
    wood, steel = material("hardwood"), material("steel")
    table = BodyGeometrySpec(wood, "flat_table", 16.38, (1., .65, .035))
    height, h = _WALL_HEIGHT, _WALL_THICK
    points = _wall_points()
    fixed = _wall_bank(steel, h, table)
    hardwood = _wall_bank(wood, h, table)
    for stock, b in ((wood, hardwood), (steel, fixed)):
        # Independent slender-beam estimate; shear and free transverse
        # curvature shift the finite-width panel's fundamental.
        beam = (1.875104**2*h*stock.wave_speed_m_s
                /(2*math.pi*math.sqrt(12)*height**2))
        assert b.frequency_hz[0] == pytest.approx(beam, rel=.13)
        assert np.all(b.per_event_pickup_gains[0] == 0)
        np.testing.assert_array_equal(b.per_event_pickup_gains[1],
                                      b.per_event_pickup_gains[2])
        np.testing.assert_array_equal(
            _wall_bank(stock, h, table, points[:2]).per_event_pickup_gains,
            b.per_event_pickup_gains[:2])
        assert .01 < abs(b.per_event_pickup_gains[1, 0]
                         / b.per_event_pickup_gains[3, 0]) < .14
        # The second (twisting) mode vanishes on the centreline and moves
        # the free corner, unlike the symmetric fundamental.
        assert abs(b.per_event_pickup_gains[3, 1]) < (
            1e-7*abs(b.per_event_pickup_gains[4, 1]))
        assert .01 < b.rt60_s[0] < _wall_bank(stock, h, None).rt60_s[0]
        emission = (2*math.pi/AIR_IMPEDANCE)*(b.gain_rad**2
                                             + b.quadrature_gain**2)
        damping = 2*b.mass_kg*np.log(1000)/b.rt60_s
        assert np.sum(emission/damping) <= 1+1e-12
    assert 500 < hardwood.frequency_hz[0] < fixed.frequency_hz[0] < 1000
    assert .03 < fixed.rt60_s[0] < .12


def test_a_resting_wall_loses_energy_into_the_table():
    wood = material("hardwood")
    table = BodyGeometrySpec(wood, "flat_table", 16.38, (1., .65, .035))
    height, h = _WALL_HEIGHT, _WALL_THICK
    bank = _wall_bank(wood, h, table)
    assert bank.rt60_s[0] < _wall_bank(wood, h, None).rt60_s[0]


def test_wall_strip_pickup_matches_clamped_free_beam():
    steel = material("steel")
    height, h = _WALL_HEIGHT, _WALL_THICK
    # Thin isotropic strip limit: the actual clamped-free beam mode at
    # the strike height, normalized to tip displacement.
    strip = replace(steel, poisson=0.)
    slender = _wall_bank(strip, h/8, None)
    beta = 1.875104

    def cantilever(u):
        v = beta*u
        return (math.cosh(v)-math.cos(v)
                -(math.cosh(beta)+math.cos(beta))
                /(math.sinh(beta)+math.sin(beta))*(math.sinh(v)-math.sin(v)))

    tip_ratio = abs(slender.per_event_pickup_gains[1, 0]
                    /slender.per_event_pickup_gains[3, 0])
    assert tip_ratio == pytest.approx(cantilever(.5-.0686/height)
                                      /cantilever(1.), rel=.025)


def _landing_scene():
    """A block sliding on mineral stone onto a steel catchplate."""
    n = 4800
    hit = DiscreteStrikeEvent(.060, .001, .4, event_role="catchplate_landing")
    obs = replace(observation("wood"), n_samples=n, duration_s=n/SR,
                  events=[hit], primary_shape="solid_block",
                  primary_dims_m=(.05, .05, .04),
                  secondary_shape="flat_plate", secondary_is_static=True,
                  secondary_material="steel", secondary_dims_m=(.4, .4, .008),
                  separate_slide_surface=True,
                  slide_surface_material="mineral_stone",
                  slide_dims_m=(.28, .19, .10),
                  slip_speed_48k=np.full(n, .2),
                  power_w_48k=np.full(n, .01))
    return obs, hit


def test_slide_surface_transfer_happens_at_landing(renderer, monkeypatch):
    obs, hit = _landing_scene()
    calls = []
    original = renderer._principled_slide

    def record(obs, plan, speed, power, *args, **kwargs):
        calls.append((plan.strip, power.copy()))
        return original(obs, plan, speed, power, *args, **kwargs)

    monkeypatch.setattr(renderer, "_principled_slide", record)
    renderer.render_stream_window(obs)[0]
    (upper, launch), (lower, landed) = calls
    assert (upper, lower) == (material("mineral_stone").scrape_strip,
                              material("steel").scrape_strip)
    split = math.ceil(hit.time_s*SR)
    assert np.all(launch[:split] > 0) and not np.any(launch[split:])
    np.testing.assert_equal(launch+landed, obs.power_w_48k)


def test_catchplate_landing_trace_is_prefix_exact(renderer):
    obs, hit = _landing_scene()
    signal = renderer.render_stream_window(obs)[0]
    split = math.ceil(hit.time_s*SR)
    prefix = replace(obs, events=[], duration_s=hit.time_s, n_samples=split,
                     slip_speed_48k=obs.slip_speed_48k[:split],
                     power_w_48k=obs.power_w_48k[:split])
    np.testing.assert_array_equal(renderer.render_stream_window(prefix)[0],
                                  signal[:split])


def test_backed_shear_port_stays_below_a_piston():
    rubber, wood = material("vulcanized_rubber"), material("hardwood")
    block = BodyGeometrySpec(wood, "solid_block", .065, (.05, .05, .04))
    pad = BodyGeometrySpec(rubber, "flat_plate", 1.4, (.4, .4, .008), .008,
                           "fixed_static", is_static=True)
    plan = compile_two_body_impact_plan(wood, rubber, block, pad,
                                        [ImpactEvent(.02, .8)])
    bank = plan.body_b
    area = math.pi*(block.radius_m+.008)**2
    piston = RHO_AIR*area*(4/math.pi**2)/(2*math.pi*bank.mass_kg[0])
    port, = plan.contacts[0].volume_radiators
    assert 0 < port.pressure_per_n < (
        piston*rubber.poisson*.008/math.sqrt(area/math.pi))


def test_slider_radiation_grows_with_surface_roughness():
    wood, stone = material("hardwood"), material("mineral_stone")
    block = BodyGeometrySpec(wood, "solid_block", .065, (.05, .05, .04))
    platform = BodyGeometrySpec(stone, "solid_block", 14., (.28, .19, .10),
                                is_static=True)

    def slide(roughness):
        return compile_two_body_slide_plan(
            wood, replace(stone, surface_roughness_m=roughness), block,
            platform, .18)

    smooth, rough = slide(.00001), slide(.0008)
    assert smooth.pressure_per_sqrt_w < rough.pressure_per_sqrt_w
    assert 4*math.pi*rough.pressure_per_sqrt_w**2 < AIR_IMPEDANCE


def _tread_observation(tmp_path):
    poses = np.zeros((10, 2, 7))
    poses[:, :, 6] = 1.
    poses[:, 0, 1] = np.arange(10)*.032
    event = dict(energy_j=.01, v_impact_m_s=.3)
    return extracted(tmp_path, 14, poses, [
        dict(event, time_s=.01, kind="tread5_landing"),
        dict(event, time_s=.07, kind="landing")])


def test_tread_landing_keeps_contact_stiffness(tmp_path):
    obs = _tread_observation(tmp_path)
    assert [e.contact_kd for e in obs.events] == [1000., 1000.]


def test_tread_contact_yields_a_fast_pad_shear_bank(tmp_path):
    obs = _tread_observation(tmp_path)
    a, b, _ = PBRPhysicalRenderer._contact_geometry(obs)
    bank = compile_body_resonator(b.material_prior, b,
                                  contact_load=(a, a.material_prior))
    assert bank.labels == ("pad_shear",) and bank.frequency_hz[0] > 100
    assert bank.rt60_s[0] < .08


def impact_pressure(renderer, plan, samples=SR//2):
    pressure, _, _, forces, derivatives = renderer._principled_native(plan, samples, np.ones(samples))
    renderer._radiate_contacts(pressure, plan, forces, derivatives, 17)
    return pressure


def test_coherent_box_panels_share_incident_work(renderer):
    wood, steel = material("thin_wood_shell"), material("steel")
    box = BodyGeometrySpec(wood, "closed_hollow_box", .06, (.04, .04, 1.2), .0005, "edge_clamped")
    ball = BodyGeometrySpec(steel, "solid_sphere", .1, (.015,)*3)
    hit = ImpactEvent(.005, 1., (.018, 0., 0.))
    plan = compile_two_body_impact_plan(steel, wood, ball, box, [hit], resolved_geometry=True)
    assert all(label.startswith("plate_") for label in plan.body_b.labels)
    c, = plan.contacts
    work = .5*c.mass_eff_kg*c.velocity_m_s**2
    assert work == pytest.approx(34.27e-6, rel=.002)
    p = impact_pressure(renderer, plan)
    emitted = 4*math.pi*np.sum(p**2)/(AIR_IMPEDANCE*SR)
    assert 0 < emitted <= work

    # Exercise the aggregate budget even if several fronts ring in phase.
    # A later impact can replenish the reservoir only at its own onset.
    stop = 2*int(hit.time_s*SR)
    two = compile_two_body_impact_plan(steel, wood, ball, box,
            [hit, replace(hit, time_s=stop/SR)], resolved_geometry=True)
    pressure = np.zeros(2*stop)
    pressure[int(hit.time_s*SR):] = 1e3
    prefix = pressure[:stop].copy()
    renderer._bound_enclosure_pressure(prefix, plan)
    renderer._bound_enclosure_pressure(pressure, two)
    np.testing.assert_array_equal(prefix, pressure[:stop])
    assert pressure[stop] > pressure[stop-1]
    for trace, budget in ((prefix, work), (pressure, 2*work)):
        assert 4*math.pi*np.sum(trace**2)/(AIR_IMPEDANCE*SR) <= budget*(1+1e-14)


def test_an_enclosing_body_states_its_own_air():
    """The enclosure budget follows the scene, not the body's name."""
    wood, steel = material("thin_wood_shell"), material("steel")
    box = BodyGeometrySpec(wood, "closed_hollow_box", .06,
                           (.04, .04, 1.2), .0005, "edge_clamped")
    ball = BodyGeometrySpec(steel, "solid_sphere", .1, (.015,)*3)
    hit = ImpactEvent(.005, 1., (.018, 0., 0.))
    assert compile_body_resonator(wood, box).encloses_air
    assert not compile_body_resonator(steel, ball).encloses_air
    plan = compile_two_body_impact_plan(
        steel, wood, ball, box, [hit], resolved_geometry=True)
    assert len(plan.enclosure_work_j) == 1
    assert plan.enclosure_work_j[0] > 0.0
    assert not plan.body_a.encloses_air


def test_guided_dashpot_prefix_is_exact_before_landing(renderer):
    n = 4800
    hit = DiscreteStrikeEvent(.060, .001, .4, event_role="catchplate_landing")
    obs = replace(observation("guide"), n_samples=n, duration_s=n/SR, events=[hit],
                  primary_shape="solid_block", primary_dims_m=(.05, .05, .04),
                  secondary_shape="flat_plate", secondary_is_static=True, secondary_material="steel",
                  secondary_dims_m=(.4, .4, .008), separate_slide_surface=True,
                  slide_surface_material="hardwood", slide_dims_m=(.28, .19, .008),
                  scene_bodies={"specimen": {}, "support": {}}, contact_kd=1000.,
                  slip_speed_48k=np.full(n, .2), power_w_48k=np.full(n, .01))
    full = renderer.render_stream_window(obs)[0]
    cut = math.ceil(hit.time_s*SR)
    prefix = replace(obs, events=[], n_samples=cut, duration_s=cut/SR,
                     slip_speed_48k=obs.slip_speed_48k[:cut], power_w_48k=obs.power_w_48k[:cut])
    upper = renderer.render_stream_window(prefix)[0]
    assert np.any(upper)
    np.testing.assert_array_equal(upper, full[:cut])


def test_rail_hold_after_impact_stays_future(renderer):
    case = CASES[0]
    fields = rigid_fields(case["spec"], "A", case["protocols"]["A"])
    obs = replace(observation("wood"), **fields)
    a, b, table = PBRPhysicalRenderer._contact_geometry(obs)
    hit = ImpactEvent(.01, .04, energy_j=.003)
    def plan(intervals):
        return compile_two_body_impact_plan(a.material_prior, b.material_prior, a, b,
                [replace(hit, load_intervals=intervals)], table, pair_contact_radius_m=obs.reduced_contact_radius_m)
    free = plan(())
    delayed = plan(((.0006, .01, 20., 2e-6),))
    seated = plan(((0., .01, 20., 2e-6),))
    assert free.contacts[0].law == delayed.contacts[0].law
    # A hold at the strike's onset is the group's sustained contact (it
    # changes the modes), not a change to the impact pulse. The rail
    # family's Ritz seat is gone with its coupled bank.
    assert seated.contacts[0].law == free.contacts[0].law
    np.testing.assert_array_equal(free.body_b.per_event_pickup_gains, delayed.body_b.per_event_pickup_gains)
    cut = math.ceil((hit.time_s+.0006)*SR)
    full = impact_pressure(renderer, delayed, 2400)
    assert np.any(full[:cut])
    np.testing.assert_array_equal(impact_pressure(renderer, free, cut), full[:cut])
    assert np.any(full[cut:] != impact_pressure(renderer, free, 2400)[cut:])


def test_future_meter_bin_supplies_a_later_hold(tmp_path):
    case = CASES[0]
    pair = dict(case["spec"]["variants"]["A"], evidence_csv="loads.csv")
    pair.pop("evidence_csv_sha256", None)
    spec = dict(case["spec"], variants={"A": pair})
    evidence = {}
    for name, document in (("spec", spec), ("protocol", case["protocols"]["A"])):
        path = tmp_path/(name+".json")
        path.write_text(json.dumps(document))
        evidence[name+"_json"] = path
    (tmp_path/"loads.csv").write_text(
        "sample,impulse_n_s,loaded_duration_s,peak_force_n,interval_start_s\n"
        "1,0.02,0.001,30,0.0106\n")
    driver = tmp_path/"driver.npz"
    hit = dict(time_s=.01, bin_120hz=1, energy_j=.003, v_impact_m_s=.04)
    np.savez(driver, times=[0., .02], events_json=json.dumps({"events": [hit]}))
    obs = extract_scene_observation(dict(driver=driver, variant="A", scene_channels=case["channels"]["A"],
                                        evidence_files=evidence), dict(canonical=tmp_path, contacts=tmp_path), .03)
    event, = obs.events
    assert event.measured_load is None
    np.testing.assert_allclose(event.load_intervals, [[.0006, .001, 20., 0.]])


def test_config_spheres_resolve_to_a_tabletop(tmp_path):
    config = tmp_path/"config.json"
    config.write_text(json.dumps({"scene": {
        "specimen": {"shape": "solid_sphere", "spawn": {"radius": .02, "mass_props": {"mass": .1}, "material": "phenolic_sphere"}},
        "support": {"shape": "solid_sphere", "spawn": {"radius": .033, "mass_props": {"mass": .4}, "material": "steel"}},
    }}))
    driver = tmp_path/"driver.npz"
    np.savez(driver, times=[0., .05], power_w=[.01, 0.], events_json=json.dumps({
        "power_source": "rolling", "events": [{"time_s": .025, "energy_j": .001}]}))
    obs = extract_scene_observation(dict(driver=driver, evidence_files={"config_json": config},
            scene_channels=[["roll", ["phenolic_sphere", "steel"]]]),
            dict(canonical=tmp_path, contacts=tmp_path), .1)
    a, b, table = PBRPhysicalRenderer._contact_geometry(obs)
    assert (a.shape, b.shape) == ("solid_sphere", "solid_sphere")
    assert (a.material, b.material, table.material) == ("phenolic_sphere", "steel", "hardwood")
    assert (a.mass_kg, b.mass_kg) == (.1, .4)
    assert (a.dims_m[0], b.dims_m[0]) == (.02, .033)


def test_pure_rolling_drives_the_backed_pad_shear(renderer):
    ball, rubber = material("phenolic_sphere"), material("vulcanized_rubber")
    a = BodyGeometrySpec(ball, "solid_sphere", .1, (.02,)*3)
    b = BodyGeometrySpec(rubber, "flat_plate", 1.4, (.4, .4, .008), .008, "fixed_static", is_static=True)
    plan = compile_two_body_slide_plan(ball, rubber, a, b, .4, rolling=True)
    assert plan.receiver.labels == ("pad_shear",)
    assert 0 < 2*math.pi*plan.normal_pressure_per_sqrt_w**2 <= AIR_IMPEDANCE
    obs = replace(observation("roll", []), primary_shape=a.shape, primary_dims_m=a.dims_m,
                  secondary_shape=b.shape, secondary_dims_m=b.dims_m, secondary_is_static=True,
                  support_boundary_b=b.support_boundary, secondary_material=rubber.name,
                  slide_surface_material=rubber.name, travel_speed_48k=np.full(4800, .2),
                  load_n_48k=np.ones(4800), slip_speed_48k=np.zeros(4800), duration_s=.1, n_samples=4800)
    signal, _ = renderer.render_stream_window(obs)
    assert 0 < np.max(abs(signal)) < 1.


def test_hollow_box_dipole_stays_within_headroom(renderer):
    al, steel = material("aluminum"), material("steel")
    solid = .3**3 - .298**3
    box = BodyGeometrySpec(al, "closed_hollow_box", al.density_kg_m3*solid, (.3,)*3, .001)
    ball = BodyGeometrySpec(steel, "solid_sphere", .1, (.02,)*3, is_static=True)
    plan = compile_two_body_impact_plan(al, steel, box, ball, [ImpactEvent(.005, 1.3)],
                                               resolved_geometry=True)
    expected = RHO_AIR*3/(8*math.pi*math.sqrt(3)*C_AIR) * solid/box.mass_kg
    assert plan.contacts[0].direct_pa_per_n_s == pytest.approx(expected)
    p = impact_pressure(renderer, plan)
    # Six panels radiating together reach the direct path's peak; the bound
    # keeps the render out of clipping rather than matching one lid's level.
    assert 0 < np.max(abs(p))*GLOBAL_MIC_GAIN < 1.1
    work = .5*plan.contacts[0].mass_eff_kg*1.3**2
    assert 4*math.pi*np.sum(p**2)/(AIR_IMPEDANCE*SR) <= work


@pytest.mark.parametrize("axis", [0, 1], ids=["x-axis", "y-axis"])
def test_tread_selection_ignores_lateral_drift(tmp_path, axis):
    poses = np.zeros((10, 2, 7))
    poses[:, :, 6] = 1.
    poses[:, 0, axis] = .22
    poses[:, 0, 1-axis] = np.linspace(0., .004, len(poses))
    event = dict(time_s=.05, energy_j=.001, v_impact_m_s=.2)
    obs = extracted(tmp_path, 14, poses, [dict(event, kind="landing"), dict(event, kind="tread1_landing")])
    assert [e.contact_kd for e in obs.events] == [1000., 250.]
    # With a measured support envelope, even a large lateral offset has no
    # bearing on which tread is under the sphere.
    bounds = CASES[14]["protocols"]["C"]["step_bounds_m"]
    dims = [.48, .48, .09]
    dims[axis] = .68
    point = [.22, .22]
    point[axis] = .004
    assert tread_at_point(bounds, point, dims) == 1
    point[axis] = .46
    assert tread_at_point(bounds, point, dims) is None


@pytest.mark.parametrize(
    "description,expected",
    [("oak workbench asset", "hardwood"), ("steel workbench", "steel")],
    ids=["description", "material-token"])
def test_tabletop_description_resolves_to_a_material(description, expected):
    case = CASES[7]
    spec = dict(case["spec"], secondary_support={}, table={"material": description})
    fields = rigid_fields(spec, "A", case["protocols"]["A"])
    assert fields["support_table_material"] == expected
    fields["support_table_material"] = description
    _, _, bench = PBRPhysicalRenderer._contact_geometry(replace(observation("wood"), **fields))
    assert bench.material == expected
    _, _, bench = PBRPhysicalRenderer._contact_geometry(observation("wood", table_material=description))
    assert bench.material == expected



def _renewal_track():
    dx = 2.**-18
    coord = np.r_[np.arange(1, 2001), np.arange(1999, -1, -1)]*dx
    return coord, np.full(len(coord), dx*SR)


@pytest.mark.parametrize("count", [1., 600.], ids=["point", "wide-face"])
def test_spatial_renewal_retraces_travel(count):
    from sensetwin.sensors.audio.pbr_engine.distributed_contact import (
        spatial_renewal,
    )
    coord, speed = _renewal_track()
    force = spatial_renewal(coord, .0004, count, SR, speed, 4)
    np.testing.assert_array_equal(force[:2000], -force[2000:][::-1])
    np.testing.assert_array_equal(
        force[:291],
        spatial_renewal(coord[:291], .0004, count, SR, speed[:291], 4))


def test_spatial_renewal_duty_follows_contact_width():
    from sensetwin.sensors.audio.pbr_engine.distributed_contact import (
        spatial_renewal,
    )
    coord, speed = _renewal_track()
    point, face = [spatial_renewal(coord, .0004, count, SR, speed, 4)
                   for count in (1., 600.)]
    assert np.count_nonzero(point) < .03*len(point)
    assert np.count_nonzero(face) > .75*len(face)


def _seam_body():
    return dict(
        center_m=(1., 2., .1), rot_wxyz=(.5**.5, 0., 0., .5**.5),
        bound_parts=[
            dict(material=m, bounds_m=((-1., y, 0.), (1., y+.15, .02)))
            for m, y in (("wood", -.15), ("steel", 0.))])


def _seam_points():
    return np.array([[1.05, 2., .12], [.95, 2., .12]])


def test_seam_partition_follows_transformed_panel_edges():
    from sensetwin.sensors.audio.pbr_engine.evidence_geometry import (
        seam_fraction,
    )
    np.testing.assert_array_equal(seam_fraction(_seam_body(), {},
                                                _seam_points()), [0, 1])


def test_seam_partition_weights_measured_panel_load():
    from sensetwin.sensors.audio.pbr_engine.evidence_geometry import (
        seam_fraction,
    )
    channels = dict(wood_plate_load_n=np.array([1., 4.]),
                    metal_plate_load_n=np.array([3., 0.]))
    np.testing.assert_array_equal(
        seam_fraction(_seam_body(), channels, _seam_points()), [.75, 0.])


def _groove_scene():
    from sensetwin.sensors.audio.pbr_engine.evidence_geometry import (
        apply_scene_geometry,
    )
    from sensetwin.sensors.audio.pbr_engine.core.observation import (
        CausalSceneObservation,
    )
    n = 2400
    obs = CausalSceneObservation(
        "planar_guided_slide", n/SR, n, 5, primary_material="hardwood",
        secondary_material="steel", load_n_48k=np.ones(n),
        slip_speed_48k=np.full(n, .12),
        rail_load_n_48k=np.r_[np.zeros(n//2), np.ones(n//2)])

    def part(dims, mat):
        return dict(prim=mat, dims_m=dims, material=mat, basis="config",
                    shape="solid_block")

    bodies = dict(block=part((.06, .06, .04), "hardwood"),
                  table=part((1.2, .8, .05), "wood_medium"),
                  guide_left=part((.012, .38, .018), "steel"))
    apply_scene_geometry(obs, bodies, {}, {"receiver": "steel"})
    return obs, n


def test_lateral_rail_adds_an_independent_slide_path(renderer, monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render.rigid import (
        finalize as render_finalize,
    )
    obs, n = _groove_scene()
    pairs = []
    compile_plan = render_finalize.compile_two_body_slide_plan

    def observe(mat_a, mat_b, a, b, *args, **kwargs):
        pairs.append((mat_b.name, sorted(b.dims_m)))
        return compile_plan(mat_a, mat_b, a, b, *args, **kwargs)

    monkeypatch.setattr(render_finalize, "compile_two_body_slide_plan",
                        observe)
    both = renderer.render_stream_window(obs)[0]
    floor = renderer.render_stream_window(
        replace(obs, rail_load_n_48k=np.empty(0)))[0]
    assert (("wood_medium", [.05, .8, 1.2]) in pairs
            and ("steel", [.012, .018, .38]) in pairs)
    np.testing.assert_array_equal(both[:n//2], floor[:n//2])
    assert np.linalg.norm(both-floor) > 0


def test_rail_and_floor_share_the_metered_budget(renderer, monkeypatch):
    obs, n = _groove_scene()
    allocations = []
    render_slide = renderer._principled_slide

    def capture(scene, plan, speed, watts, *args, **kwargs):
        allocations.append((scene.load_n_48k.copy(), watts.copy()))
        return render_slide(scene, plan, speed, watts, *args, **kwargs)

    monkeypatch.setattr(renderer, "_principled_slide", capture)
    meter = np.full(n, .006)
    metered = renderer.render_stream_window(replace(obs, power_w_48k=meter))[0]
    assert len(allocations) == 2
    np.testing.assert_array_equal(allocations[0][0], obs.load_n_48k)
    assert np.any(allocations[1][1][n//2:] > 0)
    assert np.all(allocations[0][1]+allocations[1][1] <= meter+1.e-12)
    cost = (4*math.pi*(metered.astype(float)/GLOBAL_MIC_GAIN)**2
            / AIR_IMPEDANCE)
    assert np.max(np.cumsum(cost-meter)) <= 1.e-9


def _orbit_geometry():
    from sensetwin.sensors.audio.pbr_engine.evidence_geometry import (
        apply_scene_geometry,
    )
    from sensetwin.sensors.audio.pbr_engine.core.observation import (
        CausalSceneObservation,
    )
    obs = CausalSceneObservation("solid_sphere_roll_collide", .1, 4800, 5,
                                 bowl_curvature_m=.18)
    ball = dict(prim="specimen", shape="solid_sphere", dims_m=(.04,)*3,
                mass_kg=.02, material="wood_medium")
    shell = dict(prim="support", shape="solid_block", dims_m=(.24, .24, .055),
                 mass_kg=.24, material="hardwood", kinematic=True)
    apply_scene_geometry(obs, {"specimen": ball, "support": shell}, {}, {})
    return obs


def test_orbit_uses_the_loaded_shell_shape():
    a, b, _ = PBRPhysicalRenderer._contact_geometry(_orbit_geometry())
    rim, depth, _ = b.dims_m
    assert b.shape == "thin_bowl_shell" and rim == pytest.approx(
        math.sqrt(depth*(.36-depth)))
    assert (rim**2+depth**2)/(2*depth) == pytest.approx(.18)
    assert b.curvature_m == pytest.approx(.18)


def test_orbit_normal_port_stays_bounded():
    a, b, _ = PBRPhysicalRenderer._contact_geometry(_orbit_geometry())
    p = compile_two_body_slide_plan(material(a.material),
                                    material(b.material), a, b, .3,
                                    rolling=True)
    assert "shell" in p.receiver.labels
    assert 0 < p.normal_pressure_per_sqrt_w**2 < AIR_IMPEDANCE/(2*math.pi)


def _drawer_run():
    from sensetwin.sensors.audio.pbr_engine.extraction.kinematics import (
        _drawer_stops,
    )
    t = np.arange(12)*.02
    vel = np.array([0., .08, .08, .04, .002, 0., .09, .09, .045, .003, 0., 0.])
    pos = np.array([.04, .044, .047, .048, .049, .05, .09, .095, .099, .0999,
                    .1, .1])
    return _drawer_stops, t, vel, pos


def test_drawer_stop_records_the_limit_approach_speed():
    stops, t, vel, pos = _drawer_run()
    event, = stops(t, vel, .35, (0., .1), pos)
    assert event.v_impact_m_s == .003
    assert event.energy_j == pytest.approx(.5*.35*.003**2)
    positions = np.array([.01, .04, .075, .099, .1])
    gentle, = stops(t[:5], np.array([1., 1., .05, .002, 0.]), 1., (0., .1),
                    positions)
    slam, = stops(t[:5], np.array([1., 1., 1., 1., 0.]), 1., (0., .1),
                  positions)
    assert slam.energy_j == .5
    assert gentle.energy_j == pytest.approx(.5*.002**2)


def test_drawer_hold_before_the_limit_is_ignored():
    stops, t, vel, pos = _drawer_run()
    events = stops(t, vel, .35, (0., .1), pos)
    assert len(events) == 1
    event, = events
    assert event.time_s == t[10]


def test_hinge_leaf_uses_its_bound_mesh():
    from sensetwin.sensors.audio.pbr_engine.evidence_geometry import apply_scene_geometry
    from sensetwin.sensors.audio.pbr_engine.core.observation import (
        CausalSceneObservation,
    )
    leaf = dict(name="Transparent_side_opening_door",material="clear_acrylic",dims_m=(.204,.003,.18),shape="flat_plate")
    static_leaf = dict(leaf, dims_m=(.5,.01,.45), on_hinge_link=False)
    hinge = dict(prim="hinge", dims_m=(.433,.469,.412), mass_kg=2., shape="solid_block",
                 bound_parts=(static_leaf, dict(leaf, on_hinge_link=True)))
    obs = CausalSceneObservation("joint_lugre_and_seal", .1, 4800, 3, joint_submode="hinge",
                                 primary_material="lubricated_hinge_bearing")
    apply_scene_geometry(obs, {"hinge":hinge,
                               "support":dict(prim="Support",
                                              shape="solid_block")}, {}, {})
    assert obs.primary_shape=="flat_plate" and obs.specimen_dims_m==(.204,.18,.003)
    assert material(obs.primary_material)==material("acrylic")
    assert obs.mass_kg==pytest.approx(.204*.18*.003*material("acrylic").density_kg_m3)


def _joint_capture(tmp_path, channel, unit):
    """An extractor frame with a driver meter and a side-car velocity file."""
    t = np.arange(20)/100
    driver, joint = tmp_path/"meter.npz", tmp_path/"joint.npz"
    work = np.zeros(len(t))
    work[4] = .00016
    np.savez(driver, times=t, duration_s=.2, video_sha256="current",
             power_w=np.full_like(t, .01), event_energy_j=work)
    row = dict(driver=driver, joint_npz_path=joint,
               scene_channels=[("joint", (channel,))])
    roots = dict(canonical=tmp_path, contacts=tmp_path)
    meta = dict(fps=100., video_sha256="current", unit=unit, radius_m=.013)

    def load(values, **fields):
        np.savez(joint, signed_velocity=values,
                 metadata=json.dumps(dict(meta, **fields)))
        return extract_scene_observation(row, roots, .2)

    return t, work, load


@pytest.mark.parametrize(
    "unit,channel,sub,expected",
    [("rad/s", "metal thread", "screw_thread", .0013),
     ("m/s", "mortise key", "mortise_lock", .1)],
    ids=["screw-thread", "mortise-key"])
def test_joint_velocity_converts_to_slip_by_unit(tmp_path, unit, channel, sub,
                                                 expected):
    _, _, load = _joint_capture(tmp_path, channel, unit)
    aligned = load(np.full(20, .1))
    assert max(aligned.slip_speed_48k) == pytest.approx(expected, rel=1e-6)
    assert aligned.joint_submode == sub


def test_screw_thread_keeps_its_sidecar_identity(tmp_path):
    t, _, load = _joint_capture(tmp_path, "metal thread", "rad/s")
    aligned = load(np.full(20, .1))
    assert aligned.joint_radius_m == .013
    assert aligned.events[0].time_s == t[4]


@pytest.mark.parametrize("unit,channel,sub",
                         [("rad/s", "metal thread", "screw_thread"),
                          ("m/s", "mortise key", "mortise_lock")],
                         ids=["screw-thread", "mortise-key"])
def test_mismatched_joint_recording_falls_back_to_the_meter(
        tmp_path, unit, channel, sub):
    t, work, load = _joint_capture(tmp_path, channel, unit)
    aligned = load(np.full(20, .1))
    for mismatch in (load(np.ones(70)),
                     load(np.ones(20), video_sha256="older")):
        assert mismatch.joint_submode == sub
        assert np.any(mismatch.power_w_48k)
        assert mismatch.events[0].time_s == t[4]
        assert mismatch.events[0].energy_j == work[4]
        assert not np.array_equal(aligned.slip_speed_48k,
                                  mismatch.slip_speed_48k)


def test_delivery_taper_ends_at_zero(tmp_path):
    import soundfile as sf
    from scripts.render_sonic_bench_pbr import write_pcm16_atomic
    x = np.full(4800, .25)
    output = tmp_path/"cut.wav"
    write_pcm16_atomic(x, output, editorial_end_taper=True)
    y = sf.read(output)[0][:, 0]
    assert np.all(x == .25) and y[-1] == 0.
    np.testing.assert_array_equal(y[:-864], x[:-864])
    assert np.all(np.diff(y[-864:]) <= 0.)
    x[-1] = 0.
    write_pcm16_atomic(x, output, editorial_end_taper=True)
    np.testing.assert_array_equal(sf.read(output)[0][:, 0], x)


@pytest.mark.parametrize("n,tapered",
                         [(1, True), (95, True), (400, False),
                          (2400, False)],
                         ids=["one-sample", "short", "long", "full"])
def test_delivery_cut_spares_the_engine_array(tmp_path, n, tapered):
    import soundfile as sf
    from scripts.render_sonic_bench_pbr import write_pcm16_atomic
    x = np.full(4800, .25)
    output = tmp_path/"cut.wav"
    write_pcm16_atomic(x, output)
    physical = sf.read(output, dtype="int16")[0]
    for taper in (False, tapered):
        write_pcm16_atomic(x[:n], output, editorial_end_taper=taper)
        np.testing.assert_array_equal(physical[:n],
                                      sf.read(output, dtype="int16")[0])


def _guided_slide(m, surface, dims, target, mass):
    """A long guided slide of one stock pair over a target plate."""
    from sensetwin.sensors.audio.pbr_engine.core.observation import (
        CausalSceneObservation,
    )
    n = 12000
    return CausalSceneObservation(
        "planar_guided_slide", n/SR, n, 17, primary_material=m,
        contact_mu=.35,
        secondary_material=surface, primary_shape="solid_block",
        secondary_shape="flat_plate", primary_dims_m=dims,
        secondary_dims_m=target, specimen_dims_m=dims, mass_kg=mass,
        target_mass_kg=.7, scene_bodies={"specimen": {"dims_m": dims}},
        slip_speed_48k=np.linspace(.02, .12, n),
        load_n_48k=np.linspace(.5, 6., n))


# Cover both similar stock pairs and distinct interface/receiver sizes.
_SLIDE_CASES = [
    lambda: _guided_slide("hardwood", "wood_medium", (.08, .05, .02),
                          (.3, .25, .008), .12),
    lambda: _guided_slide("mineral_stone", "hardwood", (.014, .009, .06),
                          (.21, .16, .003), .018),
    lambda: _guided_slide("soft_foam", "porcelain", (.1, .07, .012),
                          (.38, .28, .009), .025),
    lambda: _guided_slide("wood_medium", "wood_medium", (.06, .06, .06),
                          (.28, .28, .02), .15),
    lambda: _guided_slide("wood_medium", "wood_medium", (.06, .06, .04),
                          (1.2, .8, .05), .093),
    lambda: _guided_slide("wood_medium", "steel", (.06, .06, .06),
                          (.24, .30, .0205), .14),
    lambda: _guided_slide("aluminum", "steel", (.06, .06, .06),
                          (.28, .28, .02), .15),
    lambda: _guided_slide("steel", "wood_medium", (.02, .02, .08),
                          (.28, .30, .02), .063),
    lambda: _guided_slide("aluminum", "steel", (.06, .07, .062),
                          (.28, .30, .02), .047),
    lambda: _guided_slide("brush_bristle", "steel", (.102, .025, .11),
                          (.138, .234, .03), .050),
]

_SLIDE_IDS = [
    "hardwood-on-wood", "stone-on-hardwood", "foam-on-porcelain",
    "wood-on-wood-cube", "wood-on-wood-table", "wood-on-steel",
    "aluminum-on-steel", "steel-on-wood", "aluminum-blade-on-steel",
    "bristle-on-steel",
]


@pytest.mark.parametrize("case", _SLIDE_CASES, ids=_SLIDE_IDS)
def test_spatial_slide_trace_spends_only_its_credit(renderer, case,
                                                     monkeypatch):
    from scipy.signal import welch

    obs = case()
    calls = []
    original = renderer._principled_slide

    def capture(scene, plan, speed, power, *args, **kwargs):
        pressure = original(scene, plan, speed, power, *args, **kwargs)
        calls.append((scene, plan, speed, power, args, kwargs,
                      pressure.copy()))
        return pressure

    monkeypatch.setattr(renderer, "_principled_slide", capture)
    pcm, _ = renderer.render_stream_window(obs)
    scene, plan, speed, power, args, kwargs, pressure = calls[0]
    gained = GLOBAL_MIC_GAIN*pressure.astype(float)
    expected = np.clip(gained.astype(np.float32), -1., 1.)
    np.testing.assert_array_equal(pcm, expected)
    assert pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm))
    assert np.max(np.abs(pcm)) <= 1.
    assert 0. < np.max(np.abs(pcm))
    assert np.mean(pcm == 0) < .01

    half = original(scene, plan, speed, .5*power, *args, **kwargs)
    np.testing.assert_allclose(
        half, pressure/math.sqrt(2), rtol=1e-12, atol=1e-12)

    metered = replace(scene, power_w_48k=power)
    finalized, meta = renderer._finalize_pressure(pressure, metered)
    np.testing.assert_array_equal(finalized, pcm)
    budget = meta["pressure_budget"]
    assert budget["clipped"] == bool(np.any(np.abs(gained) >= 1.))
    source_energy = 4*math.pi*np.sum(pressure**2)/(AIR_IMPEDANCE*SR)
    pcm_energy = 4*math.pi*np.sum(
        (pcm.astype(float)/GLOBAL_MIC_GAIN)**2)/(AIR_IMPEDANCE*SR)
    assert budget["source_reference_energy_j"] == pytest.approx(
        pcm_energy, rel=1e-15)
    assert budget["credited_work_j"] == pytest.approx(
        np.sum(power)/SR, rel=1e-15)
    assert 0. < source_energy <= budget["credited_work_j"]*(1+1e-12)

    texture = original(
        scene, replace(plan, structural_share=0., click_share=0.),
        speed, power, *args, **kwargs)
    freq, psd = welch(texture, SR, nperseg=2048)
    assert freq[psd.argmax()] >= 50
    assert psd[freq < 50].sum() < .05*psd.sum()

    j = 5739
    prefix = replace(obs, duration_s=j/SR, n_samples=j,
                     load_n_48k=obs.load_n_48k[:j],
                     slip_speed_48k=obs.slip_speed_48k[:j])
    prefix_pcm, _ = renderer.render_stream_window(prefix)
    np.testing.assert_array_equal(prefix_pcm, pcm[:j])


@pytest.mark.parametrize("case", _SLIDE_CASES, ids=_SLIDE_IDS)
def test_spatial_slide_trace_is_prefix_exact(renderer, case):
    obs = case()
    y = renderer.render_stream_window(obs)[0]
    j = 5739
    prefix = replace(obs, duration_s=j/SR, n_samples=j,
                     load_n_48k=obs.load_n_48k[:j],
                     slip_speed_48k=obs.slip_speed_48k[:j])
    np.testing.assert_array_equal(y[:j], renderer.render_stream_window(prefix)[0])


@pytest.mark.parametrize("case", _SLIDE_CASES, ids=_SLIDE_IDS)
def test_spatial_slide_texture_stays_above_50_hz(renderer, case):
    from scipy.signal import welch
    obs = case()
    a, b, _ = renderer._contact_geometry(obs)
    plan = compile_two_body_slide_plan(
        material(obs.primary_material), material(obs.secondary_material),
        a, b, obs.contact_mu, guided=True, smooth_patch=True)
    direct = renderer._principled_slide(
        obs, replace(plan, structural_share=0., click_share=0.),
        obs.slip_speed_48k,
        obs.contact_mu*obs.load_n_48k*obs.slip_speed_48k, obs.seed)
    freq, texture = welch(direct, SR, nperseg=2048)
    assert freq[texture.argmax()] >= 50
    assert texture[freq < 50].sum() < .05*texture.sum()


def test_distinct_stock_pairs_give_distinct_spectra(renderer):
    from scipy.signal import welch
    spectra = []
    for case in _SLIDE_CASES:
        y = renderer.render_stream_window(case())[0]
        sp = welch(y, SR, nperseg=2048)[1]
        spectra.append(sp/np.linalg.norm(sp))
    cosines = (np.asarray(spectra) @ np.asarray(spectra).T)[
        np.triu_indices(len(spectra), 1)]
    # A coherent panel keeps only the lobes with a net volume velocity, so
    # slides on similar stock share slightly more of their spectrum.
    assert len(cosines) == 45 and np.mean(cosines) < .40


@pytest.mark.parametrize("ramp_at_descent", [False, True],
                         ids=["static-ramp", "descending-ramp"])
def test_loaded_ramp_landing_is_counted_once(tmp_path, ramp_at_descent):
    t = np.arange(8)/30
    track = tmp_path/"ramp.usda"
    track.write_text('#usda 1.0\ncustom string slide_profile_m = "[(0., .1), (.3, 0.)]"')
    scene = dict(specimen=dict(prim_path="/Specimen", shape="solid_block", spawn=dict(radius=.03, mass_props=dict(mass=.1))),
                 support=dict(prim_path="/Support", shape="solid_block", spawn=dict(usd_path=str(track))))
    config = tmp_path/"config.json"
    config.write_text(json.dumps(dict(scene=scene)))
    pose = np.zeros((len(t),13))
    pose[:,2] = [.09,.07,.045,.032,.037,.039,.038,.037]
    pose[:,7] = .12
    pose[:,9] = [0.,-.1,-.2,-.4,.12,.04,0.,0.]
    normal = np.array([1.,1.,.5,float(ramp_at_descent),0.,0.,0.,0.])
    driver, contact = tmp_path/"driver.npz", tmp_path/"surface.npz"
    np.savez(driver,times=t,duration_s=len(t)/30,power_w=t*0,event_energy_j=t*0)
    np.savez(contact,times=t,body_state=pose,support_load_n=normal,slip_speed_m_s=t*0)
    row = dict(driver=driver, contact_npz_path=contact, scene_channels=[("roll", ("wood",))],
               evidence_files=dict(config_json=config))
    obs = extract_scene_observation(row, dict(canonical=tmp_path, contacts=tmp_path),len(t)/30)
    landing, = [event for event in obs.events if event.event_role=="landing"]
    assert landing.time_s==t[4] and landing.energy_j==pytest.approx(.5*.1*.4**2)


def _traversal_contact(tmp_path, channel, stock):
    t = np.arange(24)/30
    pose = np.zeros((len(t), 13))
    pose[:, 7] = np.where(t < .4, .17, -.17)
    contact, driver = tmp_path/"contact.npz", tmp_path/"driver.npz"
    np.savez(driver, times=t, duration_s=.8, power_w=t*0, event_energy_j=t*0)
    np.savez(contact, times=t, support_load_n=np.full_like(t, 40.),
             body_state=pose, traversal_speed_m_s=abs(pose[:, 7]),
             slip_speed_m_s=abs(pose[:, 7]))
    row = dict(driver=driver, contact_npz_path=contact,
               scene_channels=[(channel, (stock,))])
    return extract_scene_observation(
        row, dict(canonical=tmp_path, contacts=tmp_path), .8)


@pytest.mark.parametrize("channel,stock",
                         [("slide", "wood"), ("roll", "metal")],
                         ids=["slide", "roll"])
def test_measured_contact_survives_extraction(tmp_path, channel, stock):
    obs = _traversal_contact(tmp_path, channel, stock)
    assert max(obs.load_n_48k) > 39. and max(obs.slip_speed_48k) > .15


def test_slide_keeps_the_return_stroke_sign(tmp_path):
    obs = _traversal_contact(tmp_path, "slide", "wood")
    assert obs.slip_speed_48k[-1] < -.15


def _scan_profile(lib, cycles, n=1024, dx=12.e-6):
    strip = f"test_scan_{cycles}"
    lib._strip_cache[strip] = (np.sin(2*np.pi*cycles*np.arange(n)/n), dx, 1.)
    travel = np.r_[np.arange(n), np.arange(n-1, -1, -1)]*dx
    return lib.spatial_profile(strip, travel, dx, 0, 4*dx)


@pytest.mark.parametrize("cycles", [8, 74], ids=["8-cycles", "74-cycles"])
def test_measured_profile_retraces_its_travel(renderer, cycles):
    n = 1024
    slope, curvature = _scan_profile(renderer.lib, cycles)
    for signal in (slope, curvature):
        np.testing.assert_array_equal(signal[:n], signal[n:][::-1])


@pytest.mark.parametrize("cycles", [8, 74], ids=["8-cycles", "74-cycles"])
def test_measured_profile_retains_spatial_frequency(renderer, cycles):
    n = 1024
    slope, curvature = _scan_profile(renderer.lib, cycles)
    for signal in (slope, curvature):
        assert np.argmax(abs(np.fft.rfft(signal[:n]))) == cycles


def test_spinning_face_filters_the_meter_without_borrowing(tmp_path):
    t = np.arange(60)/30.
    power = np.tile([.04, 0.], 30)
    driver = tmp_path/"driver.npz"
    config = tmp_path/"config.json"
    config.write_text(json.dumps(dict(scene=dict(
        specimen=dict(prim_path="/Specimen", shape="solid_block",
                      spawn=dict(size=[.06,.06,.06],
                                 mass_props=dict(mass=.15))),
        support=dict(prim_path="/Support", shape="solid_block", spawn={})))))
    np.savez(driver,times=t,power_w=power,duration_s=2.)
    row = dict(driver=driver,scene_channels=[("slide", ("wood",))],evidence_files=dict(config_json=config))
    roots = dict(canonical=tmp_path, contacts=tmp_path)
    obs = extract_scene_observation(row, roots,2.)
    measured = np.repeat(power, SR//30)
    assert np.max(np.cumsum(obs.power_w_48k-measured)) < 1.e-8
    steady = obs.power_w_48k[SR:]
    assert steady.min()>0 and np.ptp(steady)<.25*np.ptp(measured)
    prefix = extract_scene_observation(row,roots,1.3)
    np.testing.assert_array_equal(obs.power_w_48k[:prefix.n_samples],prefix.power_w_48k)


def test_slide_plan_gives_each_stock_its_own_profile():
    grit, wood = material("mineral_stone"), material("hardwood")
    stock = BodyGeometrySpec("hardwood","solid_block",.12,(.08,.06,.035))
    table = BodyGeometrySpec("hardwood","flat_table",1.7,(.38,.25,.014))
    plan = compile_two_body_slide_plan(grit, wood, stock, table,.4, guided=True,
        preload_n=11., smooth_patch=True, slider_material=wood)
    assert plan.reference_load_n==11.
    assert [side[0] for side in plan.surface_profiles]==["sandpaper",wood.scrape_strip]
    assert 0 < plan.slider_share < 1
    assert len(plan.slider.frequency_hz) and len(plan.receiver.frequency_hz)


def _meter_only(row, side, t, load, count):
    return row


def _meter_and_contact(row, side, t, load, count):
    np.savez(side, times=t[:count], support_load_n=load[:count],
             slip_speed_m_s=np.full(count, .12))
    return dict(row, contact_npz_path=side)


@pytest.mark.parametrize("attach", [_meter_only, _meter_and_contact],
                         ids=["meter-only", "meter-and-contact"])
def test_truncated_packets_render_the_same_prefix(tmp_path, renderer, attach):
    driver, side = tmp_path/"driver.npz", tmp_path/"fixture.npz"
    config = tmp_path/"config.json"
    config.write_text(json.dumps(dict(scene=dict(
        specimen=dict(shape="solid_block",
                      spawn=dict(size=[.08, .05, .02],
                                 mass_props={"mass": .12})),
        support=dict(shape="solid_block", spawn={})))))
    t = np.arange(9)*.025
    load = np.r_[0., 0., 0., 10., 10., .5, 12., 4., 5.]
    power = np.r_[.008, .012, .015, .04, .03, .012, .01, .02, .035]

    def render(count):
        np.savez(driver, times=t[:count], dt=.025, power_w=power[:count],
                 duration_s=.225)
        row = dict(driver=driver, scene_channels=[("slide", ("wood",))],
                   evidence_files=dict(config_json=config))
        row = attach(row, side, t, load, count)
        obs = extract_scene_observation(
            row, dict(canonical=tmp_path, contacts=tmp_path), count*.025)
        return renderer.render_stream_window(obs)[0]

    full = render(len(t))
    assert np.any(full)
    for count in (1, 3, 5):
        short = render(count)
        np.testing.assert_array_equal(short, full[:len(short)])



def test_active_rail_makes_the_zero_load_prefix_audible(renderer):
    from sensetwin.sensors.audio.pbr_engine.core.observation import (
        CausalSceneObservation,
    )
    # A directly supplied working lateral port makes the zero-floor-load
    # prefix audible even before the first positive floor reaction.
    n = 4800
    obs = CausalSceneObservation("planar_guided_slide", n/SR,n,11,
        specimen_dims_m=(.08,.05,.02), slip_speed_48k=np.full(n,.11),
        load_n_48k=np.r_[np.zeros(n//2),np.full(n//2,10.)],
        rail_load_n_48k=np.ones(n), scene_bodies={"guide_left":{"prim":"rail","dims_m":(.012,.38,.018)}})
    short = replace(obs, duration_s=.05, n_samples=n//2, slip_speed_48k=obs.slip_speed_48k[:n//2],
                    load_n_48k=obs.load_n_48k[:n//2], rail_load_n_48k=obs.rail_load_n_48k[:n//2])
    a = renderer.render_stream_window(short)[0]
    assert np.any(a)
    np.testing.assert_array_equal(a, renderer.render_stream_window(obs)[0][:len(a)])


def _screw_capture(tmp_path, renderer, monkeypatch):
    """Deterministic velocity pickup that records the extractor's preload."""
    monkeypatch.setattr(renderer, "_call_lugre_c",
                        lambda **kw: kw["slip_48k"]*kw["load_48k"]*.00001)
    t = np.arange(20)*.01
    driver, side = tmp_path/"driver.npz", tmp_path/"bearing.npz"
    np.savez(driver, times=t, power_w=np.ones(len(t)), duration_s=.2)
    row = dict(driver=driver, joint_npz_path=side,
               scene_channels=[("joint", ("screw thread",))])
    roots = dict(canonical=tmp_path, contacts=tmp_path)

    def capture(unit, velocity):
        np.savez(side, times=t, signed_velocity=velocity,
                 metadata=json.dumps(dict(unit=unit, radius_m=.013)))
        obs = extract_scene_observation(row, roots, .2)
        return obs, renderer.render_stream_window(obs)[0]

    return capture, np.r_[0., np.ones(10), -np.ones(9)]


@pytest.mark.parametrize("unit,scale", [("rad/s", 1.), ("m/s", .013)],
                         ids=["angular", "linear"])
def test_screw_clamp_load_stays_above_the_weight(tmp_path, renderer,
                                                 monkeypatch, unit, scale):
    capture, omega = _screw_capture(tmp_path, renderer, monkeypatch)
    obs, _ = capture(unit, scale*omega)
    assert obs.load_n_48k.max() > obs.mass_kg*9.81
    assert np.isfinite(obs.load_n_48k).all()


def test_screw_velocity_units_render_alike(tmp_path, renderer,
                                           monkeypatch):
    capture, omega = _screw_capture(tmp_path, renderer, monkeypatch)
    angular = capture("rad/s", omega)[1]
    assert np.any(angular)
    np.testing.assert_array_equal(angular, capture("m/s", .013*omega)[1])


_SIDECAR_META = dict(schema="physical_passive_guide_v1",
                     video_sha256="video", source_sha256="trace",
                     first_row=11, unit="rad/s", radius_m=.013)


def _sidecar_context(tmp_path):
    """A driver meter plus a joint side-car that the extractor may reject."""
    driver = tmp_path/"pin_driver.npz"
    t = np.arange(8)*.01
    np.savez(driver, times=t, power_w=t*0+.02, video_sha256="video",
             physical_source_sha256="trace", duration_s=.08, first_row=11)
    return driver, t


def _sidecar_reader(tmp_path, driver):
    explicit = tmp_path/"stale.npz"
    row = dict(driver=driver, joint_npz_path=explicit,
               scene_channels=[("joint", ("thread",))])
    roots = dict(canonical=tmp_path, contacts=tmp_path)

    def write(path, v, times, metadata, **channels):
        np.savez(path, times=times, signed_velocity=np.full(len(times), v),
                 metadata=metadata, **channels)

    def read():
        return extract_scene_observation(row, roots, .08)

    return explicit, write, read


_SIDECAR_VARIANTS = [
    lambda meta, t: ("{", t, {}),
    lambda meta, t: ("[]", t, {}),
    lambda meta, t: (json.dumps(dict(meta, unit="rpm")), t, {}),
    lambda meta, t: (json.dumps(dict(meta, radius_m=-.01)), t, {}),
    lambda meta, t: (json.dumps(meta), t*0, {}),
    lambda meta, t: (json.dumps({k: v for k, v in meta.items()
                                 if k != "source_sha256"}), t, {}),
    lambda meta, t: (json.dumps({k: v for k, v in meta.items()
                                 if k != "first_row"}), t, {}),
    lambda meta, t: (json.dumps(dict(meta, fps=100, frames=8)), t/2, {}),
    lambda meta, t: (json.dumps(meta), t,
                     {"recorded_load_n": np.ones((8, 1))}),
    lambda meta, t: (json.dumps(meta), t,
                     {"recorded_load_n": np.full(8, np.nan)}),
]

_SIDECAR_IDS = ["truncated-object", "empty-list", "wrong-unit",
                "negative-radius", "empty-times", "missing-source",
                "missing-first-row", "half-fps", "load-2d", "load-nan"]


@pytest.mark.parametrize("variant", _SIDECAR_VARIANTS, ids=_SIDECAR_IDS)
def test_stale_sidecar_falls_back_to_the_driver(tmp_path, variant):
    driver, t = _sidecar_context(tmp_path)
    explicit, write, read = _sidecar_reader(tmp_path, driver)
    meta = dict(_SIDECAR_META)
    write(tmp_path/"pin_joint.npz", 1., t[2:], json.dumps(dict(meta,
                                                               frames=8)))
    expected = read().slip_speed_48k
    assert expected[-1] == pytest.approx(.013, rel=1e-4)
    assert not expected[:960].any()
    metadata, times, channels = variant(meta, t)
    write(explicit, 4., times, metadata, **channels)
    np.testing.assert_array_equal(read().slip_speed_48k, expected)


def test_corrupt_sidecar_falls_back_to_the_driver(tmp_path):
    driver, t = _sidecar_context(tmp_path)
    explicit, write, read = _sidecar_reader(tmp_path, driver)
    meta = dict(_SIDECAR_META)
    write(tmp_path/"pin_joint.npz", 1., t[2:], json.dumps(dict(meta,
                                                               frames=8)))
    expected = read().slip_speed_48k
    explicit.write_bytes(b"invalid npz")
    np.testing.assert_array_equal(read().slip_speed_48k, expected)


def test_sidecar_fps_accepts_any_numeric_dtype(tmp_path):
    driver, _ = _sidecar_context(tmp_path)
    explicit, _, read = _sidecar_reader(tmp_path, driver)
    meta = dict(_SIDECAR_META)
    for fps in (np.int64(100), np.float32(100)):
        np.savez(explicit, signed_velocity=np.full(8, 2.), fps=fps,
                 metadata=json.dumps(meta))
        assert read().slip_speed_48k[-1] == pytest.approx(.026, rel=1e-4)


def test_fluid_trace_resolves_by_selected_video(tmp_path):
    from sensetwin.sensors.audio.pbr_engine.extraction.evidence_index import (
        _lookup_fluid_sim_trace,
    )

    trace_dir = tmp_path/"sim_traces"
    trace_dir.mkdir()
    records = {v: dict(motion_sha256="motion", video_sha256=v, frames=2, fps=30.,
                       motion_frames=[{}, {}]) for v in ("old", "new")}
    (trace_dir/"p67_real_sim.json").write_text(json.dumps({"p6": records}))
    assert _lookup_fluid_sim_trace(tmp_path, "new", "motion") == records["new"]


def test_orthogonal_travel_projects_onto_slip(tmp_path):
    t = np.arange(6)*.04
    state = np.zeros((len(t),13))
    state[:2,7], state[2:4,8], state[4,8] = .12, .12, -.12
    state[5,7] = .12
    driver, side = tmp_path/"driver.npz", tmp_path/"slider.npz"
    np.savez(driver, times=t, duration_s=.24)
    np.savez(side, times=t, body_state=state, support_load_n=t*0+1.,
             traversal_speed_m_s=t*0+.12, slip_speed_m_s=[.12]*5+[0.])
    obs = extract_scene_observation(dict(driver=driver, contact_npz_path=side,scene_channels=[("slide",("wood",))]),
                                    dict(canonical=tmp_path, contacts=tmp_path), .24)
    assert obs.slip_speed_48k[int(.14*SR)] > .11
    assert obs.slip_speed_48k[int(.18*SR)] < -.11
    assert not np.any(obs.slip_speed_48k[int(.20*SR):])


def test_meter_funds_simultaneous_events_first():
    from sensetwin.sensors.audio.pbr_engine.extraction.contact_meter import (
        _partition_contact_meter,
    )
    watts = np.ones(2400)
    hits = [DiscreteStrikeEvent(k/SR, 1.) for k in (0, 1000, 1000, 2000)]
    power, events = _partition_contact_meter(watts, hits,.01)
    spent = power.copy()
    for e in events:
        spent[round(e.time_s*SR)] += SR*e.energy_j
    assert np.max(np.cumsum(spent-watts)) < 1e-9
    assert 0 < events[1].energy_j < hits[1].energy_j and np.all(power>=0.)
    short, _ = _partition_contact_meter(watts[:800], hits[:1], .01)
    np.testing.assert_array_equal(short, power[:800])


def test_descriptive_stock_leaves_rigid_impact_unchanged(renderer):
    obs = observation("wood")
    expected = renderer.render_stream_window(obs)[0]
    assert np.any(expected)
    np.testing.assert_array_equal(expected, renderer.render_stream_window(
        replace(obs, source_body_material="brushed_stainless_steel"))[0])


def test_geometry_free_tape_matches_canary(renderer):
    pcm = renderer.render_stream_window(tape_observation())[0]
    assert_canary("tape", pcm)


def _sliding_face(count, speed):
    return {}, speed


def _spinning_face(count, speed):
    return dict(angular_speed_rad_s=np.ones(count)), np.zeros(count)


def _penalty_capture(tmp_path, face):
    """A metered sliding face whose packets must sustain the contact."""
    times = np.arange(72)/30
    load = np.tile([18., 0.], 36)
    speed = np.full_like(times, .03)
    gap = np.zeros_like(times)
    load[48:54] = 0.
    gap[48:54] = .008
    watts = .35*load*speed
    driver, side = tmp_path/"driver.npz", tmp_path/"face.npz"
    row = dict(driver=driver, contact_npz_path=side,
               scene_channels=[("slide", ("wood",))])
    roots = dict(canonical=tmp_path, contacts=tmp_path)

    def capture(count):
        t = times[:count]
        spin, slip = face(count, speed[:count])
        np.savez(driver, times=t, power_w=watts[:count])
        np.savez(side, times=t, support_load_n=load[:count],
                 slip_speed_m_s=slip, **spin, contact_gap_m=gap[:count],
                 metadata=json.dumps(dict(description=dict(
                     sliding_work_proxy=dict(friction_coefficient=.35)))))
        return extract_scene_observation(row, roots, count/30)

    return capture, times, watts


@pytest.mark.parametrize("face", [_sliding_face, _spinning_face],
                         ids=["sliding", "spinning"])
def test_penalty_packets_sustain_the_sliding_face(tmp_path, renderer, face):
    capture, times, watts = _penalty_capture(tmp_path, face)
    full = capture(len(times))
    held = np.repeat(watts, SR//30)
    assert np.max(np.cumsum(full.power_w_48k-held)) < 1.e-8
    steady = full.power_w_48k[SR:48*SR//30]
    assert steady.min() > .35*max(watts)
    assert np.ptp(steady) < .15*max(watts)
    assert not np.any(full.power_w_48k[48*SR//30:54*SR//30])
    prefix = capture(39)
    np.testing.assert_array_equal(prefix.power_w_48k,
                                  full.power_w_48k[:prefix.n_samples])
    np.testing.assert_array_equal(
        renderer.render_stream_window(prefix)[0],
        renderer.render_stream_window(full)[0][:prefix.n_samples])


def test_spinning_face_selects_the_spin_submode(tmp_path):
    capture, times, _ = _penalty_capture(tmp_path, _spinning_face)
    full = capture(len(times))
    assert full.slide_submode == "wood_spin"


def _abrasive_face():
    return dict(
        primary_material="mineral_stone", slide_submode="abrasive",
        edge_contact=False,
        tool=dict(prim="Specimen", dims_m=(.06, .07, .062),
                  shape="solid_block", mass_kg=.10, material="wood_medium"))


def _blade_face():
    return dict(
        primary_material="aluminum", slide_submode="spatula",
        edge_contact=True,
        tool=dict(prim="Specimen", dims_m=(.06, .07, .062),
                  shape="solid_block", mass_kg=.10, material="aluminum",
                  bound_parts=[dict(name="blade",
                                    dims_m=(.06, .07, .002))]))


def _cutting_scene(spec):
    from sensetwin.sensors.audio.pbr_engine.evidence_geometry import (
        apply_scene_geometry,
    )
    n = SR
    speed = .08*np.sin(2*math.pi*np.arange(n)/SR)
    obs = replace(observation("guide", []), n_samples=n, duration_s=1.,
                  primary_material=spec["primary_material"],
                  slide_submode=spec["slide_submode"], contact_kd=210.,
                  contact_mu=.35, slip_speed_48k=speed,
                  load_n_48k=np.full(n, 3.))
    support = dict(prim="Support", dims_m=(.28, .3, .02),
                   shape="solid_block", material="hardwood", mass_kg=5.,
                   kinematic=True)
    apply_scene_geometry(obs, dict(specimen=spec["tool"], support=support),
                         {}, {})
    return obs


@pytest.mark.parametrize("case", [_abrasive_face, _blade_face],
                         ids=["abrasive", "blade"])
def test_loaded_cutting_face_radiates_broadband_shear(renderer, case):
    from scipy.signal import welch
    spec = case()
    obs = _cutting_scene(spec)
    stock = spec["primary_material"]
    # Use independent rough surfaces. The common renderer fixture supplies
    # a periodic corrugation whose traversal has a real, narrow spectral line.
    rng = np.random.default_rng(291)
    for face in (material(stock), material("hardwood")):
        strip = face.scrape_strip
        profile, spacing, scale = renderer.lib._strip_cache[strip]
        renderer.lib._strip_cache[strip] = (
            rng.standard_normal(len(profile)), spacing, scale)
    a, b, _ = renderer._contact_geometry(obs)
    plan = compile_two_body_slide_plan(
        material(stock), material(b.material), a, b, .35, guided=True,
        smooth_patch=True, contact_kd=obs.contact_kd,
        edge_contact=spec["edge_contact"])
    assert (1-plan.click_share)*(1-plan.structural_share) > .4
    y = renderer.render_stream_window(obs)[0]
    hz, spectrum = welch(y[SR//4:], SR, nperseg=2048)
    band = spectrum[(hz >= 200) & (hz <= 8000)]
    assert 10*np.log10(spectrum.max()/np.median(band)) < 25.
    assert np.exp(np.mean(np.log(band)))/np.mean(band) > .1
    assert 0 < max(abs(y)) < .90


def test_blade_contact_face_is_razor_thin():
    face = _blade_face()
    a, _, _ = PBRPhysicalRenderer._contact_geometry(_cutting_scene(face))
    assert a.dims_m[2] == .002 and a.contact_radius_m == .001


def _flat_board_roll(t):
    mass = .1
    return dict(radius=.03, mass=mass, speed=.065, dims=[.36, .44, .01],
                support_mass=10., geo=dict(radius=.03),
                load=np.tile([2*mass*9.81, 0.], len(t)//2))


def _bowl_roll(t):
    mass = .022
    return dict(radius=.02, mass=mass, speed=.43, dims=[.24, .24, .052],
                support_mass=.175,
                geo=dict(radius=.02, bowl_radius=.18),
                load=np.full(len(t), mass*9.81))


@pytest.mark.parametrize("scenario", [_flat_board_roll, _bowl_roll],
                         ids=["flat-board", "bowl"])
def test_sustained_rolling_excites_finite_wood_receiver(tmp_path, renderer,
                                                        scenario):
    t = np.arange(60)/30
    case = scenario(t)
    radius, mass = case["radius"], case["mass"]
    load = case["load"]
    watts = .002*load/(mass*9.81)
    cfg = dict(scene=dict(
        specimen=dict(prim_path="/Ball", spawn=dict(
            radius=radius, mass_props=dict(mass=mass))),
        support=dict(prim_path="/Support", spawn=dict(
            size=case["dims"], material="wood_medium",
            mass_props=dict(mass=case["support_mass"])))))
    config, driver, side = (tmp_path/name for name in (
        "config.json", "driver.npz", "contact.npz"))
    config.write_text(json.dumps(cfg))

    def capture(count):
        np.savez(driver, times=t[:count], power_w=watts[:count])
        np.savez(side, times=t[:count], support_load_n=load[:count],
                 traversal_speed_m_s=np.full(count, case["speed"]),
                 slip_speed_m_s=np.full(count, .0003),
                 contact_gap_m=np.zeros(count), metadata=json.dumps(dict(
                     description=dict(
                         geometry=case["geo"],
                         sliding_work_proxy=dict(friction_coefficient=.35)))))
        row = dict(driver=driver, contact_npz_path=side,
                   scene_channels=[("roll", ("wood",))],
                   evidence_files=dict(config_json=config))
        obs = extract_scene_observation(
            row, dict(contacts=tmp_path, canonical=tmp_path), count/30)
        return renderer.render_stream_window(obs)[0]

    y = capture(len(t))
    np.testing.assert_array_equal(capture(39), y[:39*SR//30])
    env = np.sqrt(np.mean(y[SR:].astype(float).reshape(-1, 480)**2, axis=1))
    assert np.sqrt(np.mean(env**2)) > 10**(-60/20)
    assert env.std() < .7*env.mean()
    assert np.mean(env < .2*env.mean()) < .15
    assert np.max(abs(y)) < .90
    energy = 4*math.pi*np.sum((y/GLOBAL_MIC_GAIN)**2)/(SR*AIR_IMPEDANCE)
    assert energy <= watts.sum()/30


def test_thread_prescribed_slip_cannot_self_excite(tmp_path, renderer):
    times = np.arange(90)/30
    driver, side = tmp_path/"driver.npz", tmp_path/"joint.npz"
    row = dict(driver=driver, joint_npz_path=side, scene_channels=[("joint", ("screw thread",))])
    roots = dict(canonical=tmp_path, contacts=tmp_path)

    def render(rate, count):
        # Servo ripple crosses the Stribeck transition without reversing.
        omega = rate*(1+.4*(-1.)**np.arange(count))
        power = .008*abs(omega)
        np.savez(driver, times=times[:count], power_w=power, duration_s=len(times)/30)
        np.savez(side, signed_velocity=omega, metadata=json.dumps(dict(
            frames=len(times), fps=30, radius_m=.013, unit="rad/s")))
        obs = extract_scene_observation(row, roots, count/30)
        assert obs.load_n_48k.max() == pytest.approx(.008/(.013*obs.contact_mu))
        # The first speed sample cannot create an inferred clamp spike.
        y = renderer.render_stream_window(obs)[0].astype(float)
        credit = (np.repeat(power, SR//30)*GLOBAL_MIC_GAIN**2
                  * AIR_IMPEDANCE*SR/(4*math.pi))
        assert np.max(np.cumsum(y*y-credit)) <= 1.e-7
        return y

    fast = render(2., len(times))
    slow = render(1., len(times))
    assert 0 < np.mean(slow[SR:]**2) < np.mean(fast[SR:]**2)
    env = np.sqrt(np.mean(slow[SR:].reshape(-1, SR//120)**2, axis=1))
    flutter = abs(np.fft.rfft(env-env.mean()))[30]*2/len(env)
    assert flutter < .22*env.mean()
    assert np.max(abs(fast)) < .90
    np.testing.assert_array_equal(slow[:40*SR//30], render(1., 40))


def _keyway_capture(tmp_path, renderer):
    """A keyed peg drive: stored load, no driver power, then a jaw release."""
    t = np.arange(45)/30
    driver, side = tmp_path/"driver.npz", tmp_path/"joint.npz"
    config, trace = tmp_path/"config.json", tmp_path/"trace.json"
    config.write_text(json.dumps(dict(
        peg_radius=.01, contact_ke=250000.,
        scene=dict(
            peg=dict(prim_path="/Peg", shape="solid_block",
                     spawn=dict(size=[.02, .08, .02],
                                mass_props=dict(mass=.03))),
            socket=dict(prim_path="/Socket", shape="solid_block",
                        init_state=dict(pos=[0., 0., 0.]),
                        spawn=dict(size=[.04, .06, .05]))))))
    roots = dict(canonical=tmp_path, contacts=tmp_path)
    row = dict(driver=driver, joint_npz_path=side,
               scene_channels=[("joint", ("mortise key",))],
               evidence_files=dict(config_json=config, control_trace=trace))
    load = np.zeros_like(t)
    load[2:5], load[10:20], load[24:33], load[38:40] = 10., 7., .4, 24.
    speed = np.zeros_like(t)
    speed[2:5], speed[10:20], speed[24:33] = .001, .006, .0003
    angle = np.cumsum(np.where((t >= t[24]) & (t < t[33]), .01, 0.))
    poses = [
        dict(peg_pose=[[0., -.4 if i < 8 else 0., 0., 0., math.sin(a/2), 0.,
                        math.cos(a/2)]],
             jaw_force_n=[[3., 3.] if i < 36 else [0., 0.]])
        for i, a in enumerate(angle)]

    def capture(count):
        trace.write_text(json.dumps(poses[:count]))
        np.savez(driver, times=t[:count], power_w=np.zeros(count),
                 duration_s=len(t)/30)
        np.savez(side, signed_velocity=speed[:count],
                 recorded_load_n=load[:count],
                 metadata=json.dumps(dict(unit="m/s", fps=30., first_row=0,
                                          frames=len(t))))
        obs = extract_scene_observation(row, roots, count/30)
        return obs, renderer.render_stream_window(obs)[0]

    return capture


def test_keyway_rotation_sounds_without_driver_power(tmp_path, renderer):
    capture = _keyway_capture(tmp_path, renderer)
    obs, y = capture(45)
    frame = SR//30
    assert not np.any(y[:8*frame])
    assert np.max(abs(y[10*frame:20*frame])) > .001
    assert np.sqrt(np.mean(y[25*frame:33*frame]**2)) > .0005
    assert obs.power_w_48k[25*frame] > 0.
    # H3 far-field damping moves this intentional peak from < .16 to .16592.
    assert np.max(abs(y)) < .17
    prefix, yp = capture(29)
    np.testing.assert_array_equal(yp, y[:prefix.n_samples])


def test_keyway_release_frees_the_loaded_joint(tmp_path, renderer):
    capture = _keyway_capture(tmp_path, renderer)
    obs, _ = capture(45)
    assert any(32/30 <= e.time_s <= 33/30 for e in obs.events)
    assert not any(e.time_s >= 38/30 for e in obs.events)


@pytest.mark.parametrize("joint, journal, stock, dims, mass, pitch", [
    ("screw_thread", "metal_screw_thread", "glass", (.09, .09, .14), .08, .0035),
    ("mortise_lock", "brass_mortise_lock", "brass_mortise_lock", (.10, .03, .008), .03, 0.),
], ids=["glass-screw-thread", "brass-mortise-lock"])
def test_captive_contact_decays_within_50_ms(renderer, monkeypatch, joint,
                                            journal, stock, dims, mass,
                                            pitch):
    driven_modes = distributed_contact.driven_modes
    def check_bank(drive, bank, sr):
        assert np.all(bank.rt60_s < .050)
        return driven_modes(drive, bank, sr)

    monkeypatch.setattr(distributed_contact, "driven_modes", check_bank)
    obs = observation("wood", [])
    stop = SR//10
    slip = np.zeros(obs.n_samples)
    slip[:stop] = .014
    strike = SR//4
    obs = replace(obs, mechanism_kind="joint_lugre_and_seal", joint_submode=joint,
                  primary_material=journal, secondary_material="steel", source_body_material=stock,
                  specimen_dims_m=dims, mass_kg=mass, joint_radius_m=.012, thread_pitch_m=pitch,
                  support_dims_m=(.16, .08, .04), receiver_body_material="copper_spring",
                  slip_speed_48k=slip, load_n_48k=np.full_like(slip, 2.),
                  power_w_48k=2.*obs.contact_mu*slip,
                  events=[DiscreteStrikeEvent(strike/SR, .00003)])
    y, _ = renderer.render_stream_window(obs)
    # Check both drive shutoff and an isolated subsequent impact at the mic.
    # The peak envelope must have fallen at least 60 dB after 50 ms.
    for excitation, tail in ((y[:stop], y[stop:strike]), (y[strike:], y[strike:])):
        peak = np.max(abs(excitation))
        assert peak > .001
        assert np.max(abs(tail[SR//20:])) < peak*.001


def articulation_capture(folder, materials, q, channels, settings, watts,
                         packets, protocol=None):
    """A delivery-clock native capture and its matching runtime actuator config."""

    folder.mkdir(exist_ok=True)
    t = np.arange(len(q))/30
    joints = list(settings)
    cfg = {"scene": {
        "specimen": {"shape": "solid_block", "spawn": {}},
        "support": {"shape": "solid_block", "spawn": {}},
        "mechanism": {
        "init_state": {"joint_pos": dict.fromkeys(joints, 0.)},
        "actuators": {"drive": {"joint_names_expr": [".*"], "stiffness": {
            name: k for name, (k, c) in settings.items()}, "damping": {
                name: c for name, (k, c) in settings.items()}}}}}}
    native = folder/"capture.npz"
    config = folder/"scene.json"
    config.write_text(json.dumps(cfg))
    spec = folder/"protocol.json"
    spec.write_text(json.dumps(protocol or {}))
    meta = dict(source_sha256="source", video_sha256="video", fps=30.,
                physics={"state_channels": {name: i for i, name in enumerate(channels)}})
    states = np.column_stack(list(channels.values())) if channels else np.empty((len(t), 0))
    np.savez(native, meta=json.dumps(meta), scene__mechanism__joint_position=q,
             **{"observation__privileged.scene_state": states})
    path = folder/"drive.npz"
    np.savez(path, times=t, physical_source_sha256="source", video_sha256="video",
             event_energy_j=packets, power_w=watts)
    row = dict(driver=path, scene_channels=[("joint", materials)], evidence_files={
        "native_npz": native, "config_json": config, "protocol_json": spec})
    return extract_scene_observation(row, dict(canonical=folder, contacts=folder), len(t)/30)


def test_strip_boundary_seating_preserves_the_zip(renderer):
    n = 12000
    stop = DiscreteStrikeEvent(.1, .001, .2, .00015, event_role="strip_tick")
    obs = replace(observation("wood", []), mechanism_kind="joint_lugre_and_seal", joint_submode="tape_measure",
                  primary_material="steel", secondary_material="rigid_chute", duration_s=n/SR, n_samples=n,
                  power_w_48k=np.where(np.arange(n)<n//3, .06, 0.))
    zip_only = renderer.render_stream_window(obs)[0]
    reference = replace(obs, mechanism_kind="planar_guided_slide", slide_submode="strip", joint_submode="hinge")
    np.testing.assert_array_equal(zip_only, renderer.render_stream_window(reference)[0])
    wet = renderer.render_stream_window(replace(obs, events=[stop]))[0]
    at = round(SR*stop.time_s)
    np.testing.assert_array_equal(wet[:at], zip_only[:at])
    impact = wet[at:]-zip_only[at:]
    assert max(abs(impact)) > .005
    assert max(abs(impact[round(.04*SR):])) < .001*max(abs(impact))


def _pawl_banks(tmp_path, renderer, monkeypatch):
    """Two pawl banks whose parallel boundary damper differs in stiffness."""
    banks = []
    original = renderer._render_modal_impacts

    def capture(bank, *args, **kwargs):
        banks.append(bank)
        return original(bank, *args, **kwargs)

    monkeypatch.setattr(renderer, "_render_modal_impacts", capture)
    n = 12
    event = np.zeros(n)
    event[4] = .002
    observations = []
    for c in (.8, 1.6):
        obs = articulation_capture(
            tmp_path, ["ratchet teeth", "steel pawl"], np.zeros((n, 2)),
            {"travel_speed": np.zeros(n), "max_tooth_force": np.zeros(n)},
            {"spring": (300., c), "travel": (0., .5)}, np.zeros(n), event)
        observations.append(obs)
        renderer.render_stream_window(obs)
    return observations, banks


def test_pawl_spring_reads_actuator_stiffness(tmp_path, renderer, monkeypatch):
    observations, _ = _pawl_banks(tmp_path, renderer, monkeypatch)
    assert [(obs.spring_stiffness_n_m, obs.spring_damping_ns_m)
            for obs in observations] == [(300., .8), (300., 1.6)]


def test_boundary_damper_loss_scales_with_bank_mass(tmp_path, renderer,
                                                    monkeypatch):
    _, banks = _pawl_banks(tmp_path, renderer, monkeypatch)
    light, heavy = banks
    assert max(light.rt60_s) < .035
    np.testing.assert_allclose(
        math.log(1000.)*(1/heavy.rt60_s-1/light.rt60_s),
        .8/(2*light.mass_kg))


def _latch_capture(tmp_path, size):
    n = 16
    watts = np.tile([.0002, .0009], n//2)
    packets = np.zeros(n)
    packets[5] = .008
    return articulation_capture(
        tmp_path, ["spring steel", "housing"], np.zeros((size, 1)),
        {"pawl_speed": np.zeros(size), "snapped": np.zeros(size),
         "barb_force": np.zeros(size)}, {"spring": (300., 1.5)},
        watts[:size], packets[:size])


@pytest.mark.parametrize("size", [5, 6, 16],
                         ids=["up-to-packet", "past-packet", "full"])
def test_latch_rest_draws_no_power(tmp_path, size):
    obs = _latch_capture(tmp_path, size)
    assert not obs.power_w_48k.any()


@pytest.mark.parametrize("size,expected",
                         [(5, []), (6, [5/30]), (16, [5/30])],
                         ids=["up-to-packet", "past-packet", "full"])
def test_latch_release_confirms_one_event(tmp_path, size, expected):
    obs = _latch_capture(tmp_path, size)
    assert [e.time_s for e in obs.events] == expected


def test_plug_releases_stored_strain_once(tmp_path):
    qs = np.tile([-.0015, .0015], (20, 1))
    qs[14:] = 0.
    contact = np.r_[np.full(14, 9.), np.zeros(6)]
    obs = articulation_capture(tmp_path, ["plug shaft", "copper jaws"], qs,
                               {"shaft_force": contact, "plug_speed": np.full(20, .02)},
                               {"left_spring": (3000., 30.), "right_spring": (3000., 30.)},
                               np.full(20, .5), np.zeros(20))
    assert obs.load_n_48k[0] == pytest.approx(9.)
    assert not obs.load_n_48k[-100:].any()
    assert len(obs.events) == 1
    assert obs.events[0].time_s == pytest.approx(14/30)
    assert obs.events[0].energy_j == pytest.approx(.00675)
    assert max(obs.power_w_48k) == pytest.approx(.02*9*obs.contact_mu)


def _seated_release(mode):
    n = 4800
    event = DiscreteStrikeEvent(.03, .005, tau_c_s=.00025)
    obs = replace(observation("wood", []), events=[event],
                  mechanism_kind="joint_lugre_and_seal", joint_submode=mode,
                  n_samples=n, duration_s=n/SR, mass_kg=1.,
                  primary_material="steel", secondary_material="steel",
                  spring_moving_mass_kg=.04,
                  spring_face_dims_m=(.018, .021, .038),
                  spring_damping_ns_m=2., specimen_dims_m=(.14, .12, .06),
                  support_dims_m=(.15, .10, .05), power_w_48k=np.zeros(n))
    return obs, event


@pytest.mark.parametrize("mode", ["spring_latch", "interference_plug"],
                         ids=["spring-latch", "plug"])
def test_seated_release_is_a_passive_finite_click(renderer, mode):
    obs, event = _seated_release(mode)
    y = renderer.render_stream_window(obs)[0]
    at = round(event.time_s*SR)
    assert not y[:at].any() and np.count_nonzero(y) > 100
    assert 0.01 < max(abs(y)) < .65 and max(abs(np.diff(y))) < .5
    radiated = (np.sum(y.astype(float)**2)*4*math.pi
                /(SR*GLOBAL_MIC_GAIN**2*AIR_IMPEDANCE))
    assert radiated <= event.energy_j


@pytest.mark.parametrize("mode", ["spring_latch", "interference_plug"],
                         ids=["spring-latch", "plug"])
def test_seated_release_trace_is_prefix_exact(renderer, mode):
    obs, event = _seated_release(mode)
    y = renderer.render_stream_window(obs)[0]
    cut = round(event.time_s*SR)+7
    short = replace(obs, n_samples=cut, duration_s=cut/SR,
                    power_w_48k=np.zeros(cut))
    np.testing.assert_array_equal(renderer.render_stream_window(short)[0], y[:cut])


def _cork_observation(tmp_path):
    t = np.arange(12)/30
    height = np.r_[.14, .13, .12, .11, .11, .11, .12, .13, .14, .15, .16, .17]
    motion = tmp_path/"motion.csv"
    np.savetxt(motion, np.c_[t, height], delimiter=",",
               header="time_s,cork_bottom_z_m", comments="")
    drive = tmp_path/"drive.npz"
    energy = np.zeros(len(t))
    energy[[3, 9]] = [.00015, .001]
    np.savez(drive, times=t, power_w=np.full(len(t), .03),
             event_energy_j=energy)
    return extract_scene_observation(
        dict(driver=drive,
             scene_channels=[("joint", ["cork", "glass neck"])],
             evidence_files={"motion_csv": motion}),
        dict(canonical=tmp_path, contacts=tmp_path), len(t)/30)


def test_cork_seat_precedes_withdrawal(tmp_path):
    obs = _cork_observation(tmp_path)
    assert [e.event_role for e in obs.events] == ["cork_seat", "cork_pop"]
    assert obs.power_w_48k[12800] > 0
    assert not obs.power_w_48k[16000:].any()


def test_compact_glass_rings_above_60_hz(tmp_path, renderer, monkeypatch):
    obs = _cork_observation(tmp_path)
    bank = renderer._fixture_bank(obs, material("glass"))
    assert min(bank.frequency_hz) > 60
    assert max(obs.support_dims_m) == obs.vessel_height_m
    # Isolate radiation from the cork surface. Native bearing velocity is
    # exercised separately by the full delivery replay.
    monkeypatch.setattr(renderer, "_call_lugre_c",
                        lambda **args: np.zeros(obs.n_samples))
    rub = renderer.render_stream_window(replace(obs, events=[]))[0]
    power = abs(np.fft.rfft(rub))**2
    assert power.sum() > 0
    assert power[np.fft.rfftfreq(len(rub), 1/SR) < 60].sum() < .1*power.sum()


def test_cantilever_binds_its_dashpot_once(tmp_path):
    dims = (.14,.032,.0012)
    banks = []
    for i, c in enumerate((.03, .06)):
        obs = articulation_capture(tmp_path / f"case_{i}", ["steel beam","clamp"], np.zeros((4,1)), {},
                                   {"bend_00": (1007.,c)}, np.zeros(4), [.02,0.,0.,0.],
                                   dict(beam_dims_m=dims, beam_damping_ns_m=.03,
                                        coefficient_changes={"damping_scale":2.}))
        assert obs.beam_damping_ns_m == c
        banks.append(cantilever_bank(material("steel"), obs.beam_dims_m, dims[0],
                                             obs.mass_kg, obs.beam_damping_ns_m))
    np.testing.assert_array_equal(banks[0].frequency_hz,banks[1].frequency_hz)
    assert 49 < banks[1].frequency_hz[0] < 54
    assert .48 < banks[1].rt60_s[0]/banks[0].rt60_s[0] < .6
