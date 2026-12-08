import math
from dataclasses import replace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)


def checked_render(obs):
    renderer = object.__new__(PBRPhysicalRenderer)
    pcm, meta = renderer.render_mono_48k(obs)
    budget = np.zeros(obs.n_samples)
    for e in obs.events:
        budget[round(SR*e.time_s)] += e.energy_j
    radiated = 4*math.pi*(pcm.astype(float)/GLOBAL_MIC_GAIN)**2/(AIR_IMPEDANCE*SR)
    assert np.max(np.cumsum(radiated-budget)) < 1.e-10
    assert np.isfinite(pcm).all() and abs(pcm).max() < .85
    assert not pcm[:round(SR*obs.events[0].time_s)].any()
    cut = round(SR*obs.events[0].time_s)+70
    short = replace(obs, n_samples=cut, duration_s=cut/SR,
                    events=[e for e in obs.events if e.time_s < cut/SR])
    np.testing.assert_array_equal(renderer.render_mono_48k(short)[0], pcm[:cut])
    return pcm, meta


def centroid(pcm):
    power = abs(np.fft.rfft(pcm))**2
    return np.average(np.fft.rfftfreq(len(pcm), 1/SR), weights=power)


def test_captive_carriage_contact_and_dashpot():
    travel = {"mass_kg": .12, "dims_m": (.030,.082,.0875)}
    obs = CausalSceneObservation("joint_lugre_and_seal", .1, SR//10, 1, joint_submode="ratchet_pawl",
            mass_kg=1.14, target_mass_kg=1., primary_material="steel", secondary_material="steel",
            specimen_dims_m=(.35,.095,.1145), support_dims_m=(.36,.14,.001),
            spring_moving_mass_kg=.02, spring_face_dims_m=(.018,.018,.066),
            spring_stiffness_n_m=300., spring_damping_ns_m=.8,
            scene_bodies={"mechanism": {"rigid_body_masses_kg": {"base": 1.}, "joint_links": {"travel": travel}}},
            events=[DiscreteStrikeEvent(.025,.0243, tau_c_s=54.e-6, event_role="pawl_click")])
    pcm, meta = checked_render(obs)
    damped, _ = checked_render(replace(obs, spring_damping_ns_m=1.6))
    assert 1400 < meta["modes_hz"][0] < 1500
    assert 3400 < meta["modes_hz"][1] < 3500
    assert 2200 < centroid(pcm) < 4800
    assert .30 < abs(pcm).max() < .65
    active = pcm[SR//40:SR//20]
    assert 20*np.log10(np.sqrt(np.mean(active**2))) > -34
    tail = slice(round(.030*SR), round(.045*SR))
    assert np.sum(damped[tail]**2) < .98*np.sum(pcm[tail]**2)


def test_grain_loaded_floor_and_surface_scatter():
    props = dict(receiver_span_m=.21, tool_material="steel", bed_depth_m=.0543,
                 cup_span_m=.088, cup_gauge_m=.006, tool_span_m=.035, tool_gauge_m=.035)
    obs = CausalSceneObservation("granular_flow", 3.75, 180000, 1, granular_submode="block_drop",
            primary_material="mineral_stone", receiver_body_material="ceramic", source_body_material="steel",
            mass_kg=.3366, specimen_dims_m=(.035,)*3, support_dims_m=(.192,.192,.083),
            grain_radius_m=.01, grain_mass_kg=.002472, vessel_floor_thickness_m=.006,
            scene_bodies={"grain_contacts": props})
    peaks, centroids = [], []
    for mat,r,m,t,compression,scatter in [
            ("mineral_stone",.01,.002472,3.5,.001396,.0002713),
            ("mineral_stone",.01,.002472,3.,.001779,.0002594),
            ("wood_medium",.006,.000525,3.5,.001730,.0000300)]:
        offsets = (.001, .0013958333, .0116458333, .01175) if mat=="wood_medium" else (.01175, .012375, .0174166667)
        events = [DiscreteStrikeEvent(t, compression, event_role="bed_compression")]
        events.extend(DiscreteStrikeEvent(t+offset, scatter, event_role="bed_scatter") for offset in offsets)
        case = replace(obs, primary_material=mat, grain_radius_m=r, grain_mass_kg=m, events=events)
        pcm, _ = checked_render(case)
        peaks.append(abs(pcm).max())
        centroids.append(centroid(pcm))
        surface, _ = checked_render(replace(case, events=events[1:]))
        assert abs(surface).max() > .025
        assert 1500 < centroid(surface) < 5200
        assert .25 < peaks[-1] < .48
    assert peaks[1] > peaks[0]
    assert centroids[0] > 1.3*centroids[2]
