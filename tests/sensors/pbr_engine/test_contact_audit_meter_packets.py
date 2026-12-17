import json
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    compile_two_body_slide_plan,
)
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from physical_fixtures import renderer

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
