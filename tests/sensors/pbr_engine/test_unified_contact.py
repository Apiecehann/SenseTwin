from dataclasses import replace
import json

import numpy as np
import pytest
from scipy.signal import resample_poly

from sensetwin.sensors.audio.pbr_engine.distributed_contact import asperity_excitation, film_drain, patch_excitation, render_grains
from sensetwin.sensors.audio.pbr_engine.evidence_geometry import apply_scene_geometry, scene_bodies
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.physics.strike import (
    resolve_strike_kinematics,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    cantilever_bank,
)
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material
from test_physical_plan_gates import renderer


def observation(kind, **fields):
    return CausalSceneObservation(kind, 1., SR, 14, **fields)


def test_work_and_measured_speed_determine_contact_duration():
    def strike(work, speed=None):
        return DiscreteStrikeEvent(.1, work, speed)
    events = [strike(.001), strike(.004), strike(.001,.5)]
    obs = observation("joint_lugre_and_seal", mass_kg=.2, secondary_is_static=True, events=events)
    resolve_strike_kinematics(obs)
    assert [e.v_impact_m_s for e in events] == pytest.approx([.1,.2,.5])
    assert events[1].tau_c_s/events[0].tau_c_s == pytest.approx(2**(-.2))


def test_driver_contact_samples_override_missing_event_kinematics(tmp_path):
    path = tmp_path/"meter.npz"
    times = np.arange(30)/30
    energy = np.zeros(30)
    energy[5:7] = [.003,.006]
    speed = np.zeros(30)
    speed[5] = .47
    contact = np.zeros(30)
    contact[5] = .00017
    np.savez(path,times=times,event_energy_j=energy,power_w=np.zeros(30),
             v_impact_m_s=speed,contact_tau_s=contact)
    row = {"driver":path,"scene_channels":[["deform",["paper"]]]}
    obs = extract_scene_observation(row,{"canonical":tmp_path,"contacts":tmp_path},1.)
    assert [e.energy_j for e in obs.events]==pytest.approx(energy[5:7])
    first, second = obs.events
    assert (first.v_impact_m_s,first.tau_c_s)==pytest.approx((.47,.00017))
    assert second.v_impact_m_s>0 and second.tau_c_s>0


def test_beam_pitch_and_dashpot_follow_fixture_dimensions():
    material = resolve_si_material("steel")
    def beam(length, damping):
        return cantilever_bank(material,(length,.02,.002),length,
                               material.density_kg_m3*length*.02*.002,damping)
    a, b, c = beam(.1,0), beam(.2,0), beam(.1,4)
    np.testing.assert_allclose(a.frequency_hz[:3],4*b.frequency_hz[:3])
    assert a.frequency_hz[1]/a.frequency_hz[0] == pytest.approx(6.267,rel=.002)
    assert np.all(c.rt60_s < a.rt60_s)


def test_bead_mass_and_radius_reach_grain_solver(tmp_path):
    def render(radius,mass):
        scene = {"bead_00":{"spawn":{"radius":radius,"mass_props":{"mass":mass}}},
                 "support":{"spawn":{"size":[.18,.12,.006],"material":"hardwood"}}}
        obs = observation("granular_flow",primary_material="bean_grain",
                          power_w_48k=np.full(SR,.01),
                          events=[DiscreteStrikeEvent(.1,.0003,.3,event_role="grain")])
        apply_scene_geometry(obs,scene_bodies(scene,tmp_path),{},{})
        return render_grains(obs,SR,GLOBAL_MIC_GAIN)
    bed, grain, base = render(.005,.0004)
    heavy_bed, heavy_grain, heavy = render(.005,.0016)
    assert heavy["grain_contact_s"]/base["grain_contact_s"] == pytest.approx(4**.4)
    assert not np.array_equal(heavy_bed,bed) and not np.array_equal(heavy_grain,grain)
    assert render(.01,.0004)[2]["grain_contact_s"] < base["grain_contact_s"]


def test_film_detachment_geometry_viscosity_and_silence():
    power = np.zeros(SR)
    power[SR//4:3*SR//4] = .12
    obs = observation("fluid_basin_stir",primary_material="heavy_oil",viscosity_cst=200.,
                      specimen_dims_m=(.12,.12,.007),power_w_48k=power)
    signal, drops = film_drain(obs,SR)
    assert not signal[:SR//4].any() and np.isfinite(signal).all() and drops > 0
    assert not film_drain(replace(obs,power_w_48k=0*power),SR)[0].any()
    assert not np.array_equal(signal,film_drain(replace(obs,viscosity_cst=2),SR)[0])


def test_ramp_target_has_separate_impact_and_travel_surfaces(tmp_path):
    scene = {"specimen":{"spawn":{"radius":.03,"mass_props":{"mass":.1}}},
             "support":{"spawn":{"size":[.26,.45,.02],"material":"stone"}},
             "target":{"spawn":{"size":[.05,.04,.03],"material":"wood","mass_props":{"mass":.08}}}}
    obs = observation("solid_sphere_roll_collide",events=[DiscreteStrikeEvent(.5,.01,event_role="target_hit")])
    apply_scene_geometry(obs,scene_bodies(scene,tmp_path),
                         {"*/AudioSupport/*":{"mu":.56,"kd":576},"*/AudioTarget/*":{"kd":90}}, {})
    assert obs.secondary_dims_m == (.05,.04,.03) and obs.target_mass_kg == .08
    assert obs.secondary_material == "wood_medium" and obs.slide_surface_material == "mineral_stone"
    assert obs.slide_dims_m == (.26,.45,.02) and obs.contact_mu == .56
    assert obs.events[0].contact_kd == 90


@pytest.mark.parametrize("kind", ["planar_guided_slide","soft_deform_fracture","fluid_basin_stir"])
def test_same_drive_responds_to_authored_interface(renderer,monkeypatch,tmp_path,kind):
    power = np.zeros(SR)
    power[SR//4:3*SR//4] = .02
    scene = {"specimen":{"spawn":{"size":[.08,.04,.01],"mass_props":{"mass":.13}}},
             "support":{"spawn":{"size":[.16,.12,.012],"material":"hardwood"}}}
    bodies = scene_bodies(scene,tmp_path)
    controls = []
    def capture(**kwargs):
        controls.append((kwargs["cup_q"],kwargs["cup_mix"]))
        return np.zeros(SR)
    monkeypatch.setattr(renderer,"_call_fluid_c",capture)
    def run(mu,kd):
        obs = observation(kind,primary_material="water" if kind=="fluid_basin_stir" else "fabric",
                          fluid_submode="slosh",soft_submode="fabric_rub",power_w_48k=power,
                          load_n_48k=(power>0).astype(float),slip_speed_48k=2*power,
                          travel_speed_48k=2*power)
        apply_scene_geometry(obs,bodies,{"*/AudioSupport/*":{"mu":mu,"kd":kd}}, {})
        return renderer.render_mono_48k(obs)[0]
    first, repeat, changed = run(.35,320),run(.35,320),run(.56,576)
    np.testing.assert_array_equal(first,repeat)
    if kind=="fluid_basin_stir":
        assert controls[0]==controls[1] and all(0<b<a for a,b in zip(controls[0],controls[2]))
    else:
        assert np.isfinite(changed).all() and np.linalg.norm(first-changed)>.01*np.linalg.norm(first)


def test_unpowered_film_has_correct_output_length():
    obs = observation("fluid_basin_stir",fluid_submode="viscous_lift")
    signal, count = film_drain(obs,SR)
    assert signal.shape==(SR,) and not signal.any() and count==0


@pytest.mark.parametrize("kind,mode,source,wall",[
    ("joint_lugre_and_seal","spring_latch","copper_spring","steel"),
    ("joint_lugre_and_seal","cork_bottle","cork","glass"),
    ("soft_deform_fracture","porcelain_crush","porcelain","hardwood"),
])
def test_localized_release_is_causal_broadband_and_geometry_sensitive(renderer,kind,mode,source,wall):
    ev = DiscreteStrikeEvent(.1,.0015,event_role="cork_pop" if mode=="cork_bottle" else "release")
    obs = observation(kind,primary_material=source,secondary_material=wall,
                      soft_submode=mode,joint_submode=mode,events=[ev],contact_kd=320,
                      support_dims_m=(.14,.10,.006))
    signal, _ = renderer.render_mono_48k(obs)
    assert not signal[:round(ev.time_s*SR)].any() and np.isfinite(signal).all()
    spectrum = abs(np.fft.rfft(signal))**2
    peak = spectrum.argmax()
    assert 0 < spectrum.sum() and spectrum[max(0,peak-120):peak+121].sum() < .65*spectrum.sum()
    changed, _ = renderer.render_mono_48k(replace(obs,support_dims_m=(.18,.10,.006)))
    assert not np.array_equal(signal,changed)

def test_template_inherits_bodies_without_copying_template_interface(tmp_path):
    scene = {"specimen":{"spawn":{"size":[.04,.03,.02],"mass_props":{"mass":.09}}},
             "support":{"spawn":{"size":[.24,.18,.008]}},
             "bead_00":{"spawn":{"radius":.004,"mass_props":{"mass":.0003}}}}
    template = tmp_path/"A_config.json"
    template.write_text(json.dumps({"scene":scene,"contact_materials":{"*/AudioSupport/*":{"mu":.31}}}))
    (tmp_path/"B_protocol.json").write_text(json.dumps({"contact_materials":{"*/AudioSupport/*":{"mu":.56}}}))
    driver = tmp_path/"meter.npz"
    times = np.arange(30)/30
    np.savez(driver,times=times,event_energy_j=np.zeros(30),power_w=np.full(30,.001))
    def extract(variant):
        return extract_scene_observation({"variant":variant,"driver":driver,"evidence_dir":tmp_path,
                                          "scene_channels":[["granular",["ceramic bead","tray"]]]},
                                         {"canonical":tmp_path,"contacts":tmp_path},1.)
    a,b = extract("A"),extract("B")
    assert b.scene_bodies==a.scene_bodies
    assert b.specimen_dims_m==(.04,.03,.02) and b.support_dims_m==(.24,.18,.008)
    assert b.mass_kg==.09 and b.grain_mass_kg==.0003
    assert (a.contact_mu,b.contact_mu)==(.31,.56)
    scene["specimen"]["spawn"]["mass_props"]["mass"] = .12
    (tmp_path/"B_config.json").write_text(json.dumps({"scene":scene}))
    assert extract("B").mass_kg==.12


def test_release_uses_free_blade_not_assembly_mass(renderer,tmp_path):
    driver = tmp_path/"meter.npz"
    t = np.arange(30)/30
    np.savez(driver,times=t,power_w=np.where(t<.2,.004,0),event_energy_j=np.zeros(30))
    config = tmp_path/"config.json"
    config.write_text(json.dumps({"scene":{"mechanism":{"spawn":{"size":[.13,.23,.074],"mass_props":{"mass":1.}}},
                                          "fixture":{"spawn":{"size":[.001,.001,.001]}}}}))
    proto = tmp_path/"protocol.json"
    proto.write_text(json.dumps({"beam_dims_m":[.14,.032,.0012],"beam_damping_ns_m":.03}))
    obs = extract_scene_observation({"driver":driver,"scene_channels":[["joint",["steel beam","clamp"]]],
                                     "evidence_files":{"config_json":config,"protocol_json":proto}},
                                    {"canonical":tmp_path,"contacts":tmp_path},1.)
    obs.events = [DiscreteStrikeEvent(.12,.0282)]
    y,meta = renderer.render_mono_48k(obs)
    assert not np.any(y[:int(.12*SR)])
    assert meta["modes_hz"][0]==pytest.approx(50.08,rel=.01)
    assert meta["modes_hz"][1]/meta["modes_hz"][0]==pytest.approx(6.267,rel=.002)
    spec = abs(np.fft.rfft(y))**2
    freqs = np.fft.rfftfreq(len(y),1/SR)
    assert spec[abs(freqs-freqs[spec.argmax()])<=120].sum()/spec.sum()<.60
    assert np.mean(y**2)>.0001 and 0<np.max(abs(y))<.9


def test_patch_overlap_is_dense_at_slow_speed_and_preserves_work():
    speed = np.full(SR,.05)
    speed[:SR//8] = 0
    sparse = asperity_excitation(speed,.0002,SR,72)[SR//8:]
    dense = patch_excitation(speed,.0002,.04,SR,72)
    assert not dense[:SR//8].any()
    dense = dense[SR//8:]
    assert np.mean(dense**2)==pytest.approx(1.,abs=.05)
    assert np.mean(dense**4)/np.mean(dense**2)**2 < 6
    assert np.mean(sparse**4)/np.mean(sparse**2)**2 > 20


def test_seated_joint_radiates_sub_milliwatt_work(renderer,monkeypatch):
    monkeypatch.setattr(renderer,"_call_lugre_c",lambda **kw:np.zeros(SR))
    work = np.zeros(SR)
    work[SR//4:3*SR//4] = .00032
    obs = observation("joint_lugre_and_seal",joint_submode="hinge",mass_kg=2.,
                      primary_material="lubricated_hinge_bearing",secondary_material="steel",
                      specimen_dims_m=(.433,.469,.412),support_dims_m=(.14,.14,.006),
                      slip_speed_48k=work/(.35*2*9.81),load_n_48k=np.where(work>0,2*9.81,0))
    signal,_ = renderer.render_mono_48k(obs)
    assert not signal[:SR//4].any()
    rms = np.sqrt(np.mean(signal[SR//4:3*SR//4]**2))
    assert -46 < 20*np.log10(rms) < -30


def test_rim_and_faces_of_lifted_plate_supply_the_film():
    power = np.zeros(SR)
    power[SR//8:SR//2] = .12
    obs = observation("fluid_basin_stir",primary_material="heavy_oil",mass_kg=.08,viscosity_cst=200.,
                      specimen_dims_m=(.035,.035,.015),vessel_height_m=.083,power_w_48k=power)
    small,n_small = film_drain(obs,SR)
    large,n_large = film_drain(replace(obs,specimen_dims_m=(.07,.07,.015)),SR)
    assert np.isfinite(large).all() and 0<n_small<n_large
    assert np.any(large[SR//2:]) and not np.array_equal(large,small)


def test_sliding_blade_work_and_separate_tooth_strikes(renderer,tmp_path):
    speed = np.full(SR,.05)
    obs = observation("planar_guided_slide",primary_material="steel",secondary_material="hardwood",
                      slip_speed_48k=speed,load_n_48k=np.full(SR,.2),slide_submode="spatula")
    scene = {"specimen":{"spawn":{"size":[.12,.04,.002],"mass_props":{"mass":.08}}},
             "support":{"spawn":{"size":[.24,.16,.012]}}}
    apply_scene_geometry(obs,scene_bodies(scene,tmp_path),{}, {})
    blade,_ = renderer.render_mono_48k(obs)
    quiet,_ = renderer.render_mono_48k(replace(obs,load_n_48k=obs.load_n_48k/4))
    assert np.linalg.norm(blade)==pytest.approx(2*np.linalg.norm(quiet),rel=.03)
    assert np.sqrt(np.mean(blade**2))>.001
    ridge = replace(obs,slide_submode="ridged_scrape")
    bed,_ = renderer.render_mono_48k(ridge)
    click,_ = renderer.render_mono_48k(replace(ridge,events=[DiscreteStrikeEvent(.5,.0003,.1,.0002)]))
    residual = click-bed
    assert not residual[:SR//2].any()
    early = residual[SR//2:SR//2+SR//20]
    assert np.dot(early,early) > .9*np.dot(residual,residual) > 0


def test_grain_delivery_ceiling_at_both_rates(renderer,monkeypatch):
    obs = observation("granular_flow",granular_submode="shake_pour")
    drive = np.zeros(SR)
    drive[SR//4:SR//2] = .2
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.render.granular.render_grains",
        lambda *_:(drive,np.zeros(SR),{}),
    )
    quiet,_ = renderer.render_mono_48k(obs)
    np.testing.assert_array_equal(quiet,(.95*np.tanh(drive/.95)).astype(np.float32))
    drive[SR//3:SR//2] = 3.
    hot,_ = renderer.render_mono_48k(obs)
    assert .80 < max(np.max(np.abs(hot)),np.max(np.abs(resample_poly(hot,1,2)))) < .85
