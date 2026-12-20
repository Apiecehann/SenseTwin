import json
import math
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE,
    RHO_AIR,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    compile_two_body_slide_plan,
)
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from metadata_fixtures import observation
from physical_fixtures import renderer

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
    assert 0 < max(abs(GLOBAL_MIC_GAIN*y)) < .90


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
    assert np.max(abs(GLOBAL_MIC_GAIN*y)) < .90
    energy = 4*math.pi*np.sum(y.astype(float)**2)/(SR*AIR_IMPEDANCE)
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
        credit = (np.repeat(power, SR//30)
                  * AIR_IMPEDANCE*SR/(4*math.pi))
        assert np.max(np.cumsum(y*y-credit)) <= 1.e-7
        return y

    fast = render(2., len(times))
    slow = render(1., len(times))
    assert 0 < np.mean(slow[SR:]**2) < np.mean(fast[SR:]**2)
    env = np.sqrt(np.mean(slow[SR:].reshape(-1, SR//120)**2, axis=1))
    flutter = abs(np.fft.rfft(env-env.mean()))[30]*2/len(env)
    assert flutter < .22*env.mean()
    assert np.max(abs(GLOBAL_MIC_GAIN*fast)) < .90
    np.testing.assert_array_equal(slow[:40*SR//30], render(1., 40))
