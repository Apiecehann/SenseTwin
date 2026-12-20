import math
from dataclasses import replace

import numpy as np
import pytest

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
    pcm, meta = renderer.render_stream_window(obs)
    budget = np.zeros(obs.n_samples)
    for e in obs.events:
        budget[round(SR*e.time_s)] += e.energy_j
    radiated = 4*math.pi*pcm.astype(float)**2/(AIR_IMPEDANCE*SR)
    assert np.max(np.cumsum(radiated-budget)) < 1.e-10
    assert np.isfinite(pcm).all() and GLOBAL_MIC_GAIN * abs(pcm).max() < .85
    assert not pcm[:round(SR*obs.events[0].time_s)].any()
    cut = round(SR*obs.events[0].time_s)+70
    short = replace(obs, n_samples=cut, duration_s=cut/SR,
                    events=[e for e in obs.events if e.time_s < cut/SR])
    np.testing.assert_array_equal(renderer.render_stream_window(short)[0], pcm[:cut])
    return pcm, meta


def centroid(pcm):
    power = abs(np.fft.rfft(pcm))**2
    return np.average(np.fft.rfftfreq(len(pcm), 1/SR), weights=power)


def _captive_pawl_obs():
    """A spring-mounted pawl clicking inside a captive carriage."""
    travel = {"mass_kg": .12, "dims_m": (.030,.082,.0875)}
    return CausalSceneObservation(
        "joint_lugre_and_seal", .1, SR//10, 1, joint_submode="ratchet_pawl",
        mass_kg=1.14, target_mass_kg=1., primary_material="steel",
        secondary_material="steel", specimen_dims_m=(.35,.095,.1145),
        support_dims_m=(.36,.14,.001), spring_moving_mass_kg=.02,
        spring_face_dims_m=(.018,.018,.066), spring_stiffness_n_m=300.,
        spring_damping_ns_m=.8,
        scene_bodies={"mechanism": {
            "rigid_body_masses_kg": {"base": 1.},
            "joint_links": {"travel": travel}}},
        events=[DiscreteStrikeEvent(.025,.0243, tau_c_s=54.e-6,
                                    event_role="pawl_click")])


def test_pawl_click_excites_spring_modes():
    pcm, meta = checked_render(_captive_pawl_obs())
    assert 1400 < meta["modes_hz"][0] < 1500
    assert 3400 < meta["modes_hz"][1] < 3500
    # Coherent panel radiation leaves the odd plate modes carrying the
    # pressure, which lifts the spectral centroid of the click.
    assert 2200 < centroid(pcm) < 6400
    assert 0.0 < GLOBAL_MIC_GAIN * abs(pcm).max() < 1.0
    active = pcm[SR//40:SR//20]
    assert np.sqrt(np.mean(active**2)) > 0.0
    event = _captive_pawl_obs().events[0]
    stronger = replace(_captive_pawl_obs(),
                       events=[replace(event, energy_j=4*event.energy_j)])
    louder, _ = checked_render(stronger)
    np.testing.assert_allclose(louder, 2*pcm, rtol=1.e-6)


def test_pawl_dashpot_shortens_the_tail():
    pcm, _ = checked_render(_captive_pawl_obs())
    damped, _ = checked_render(
        replace(_captive_pawl_obs(), spring_damping_ns_m=1.6))
    tail = slice(round(.030*SR), round(.045*SR))
    assert np.sum(damped[tail]**2) < .98*np.sum(pcm[tail]**2)


def _bed_drop_base():
    """A grain loaded on a press bed, before its own drop is authored."""
    props = dict(receiver_span_m=.21, tool_material="steel",
                 bed_depth_m=.0543, cup_span_m=.088, cup_gauge_m=.006,
                 tool_span_m=.035, tool_gauge_m=.035)
    return CausalSceneObservation(
        "granular_flow", 3.75, 180000, 1, granular_submode="block_drop",
        primary_material="mineral_stone", receiver_body_material="ceramic",
        source_body_material="steel", mass_kg=.3366,
        specimen_dims_m=(.035,)*3, support_dims_m=(.192,.192,.083),
        grain_radius_m=.01, grain_mass_kg=.002472,
        vessel_floor_thickness_m=.006,
        scene_bodies={"grain_contacts": props})


def _block_drop(material, radius, mass, time_s, compression, scatter,
                offsets):
    """A compression strike followed by its scatter arrivals."""
    events = [DiscreteStrikeEvent(time_s, compression,
                                  event_role="bed_compression")]
    events.extend(DiscreteStrikeEvent(time_s + offset, scatter,
                                      event_role="bed_scatter")
                  for offset in offsets)
    return replace(_bed_drop_base(), primary_material=material,
                   grain_radius_m=radius, grain_mass_kg=mass, events=events)


def _stone_bed_heavy():
    """Stone bed hit hardest: the largest compression impulse."""
    return _block_drop("mineral_stone", .01, .002472, 3., .001779, .0002594,
                       (.01175, .012375, .0174166667))


def _stone_bed_light():
    """The same stone bed with a softer compression impulse."""
    return _block_drop("mineral_stone", .01, .002472, 3.5, .001396, .0002713,
                       (.01175, .012375, .0174166667))


def _wood_bed():
    """A smaller wooden grain carrying its own scatter offsets."""
    return _block_drop("wood_medium", .006, .000525, 3.5, .001730, .0000300,
                       (.001, .0013958333, .0116458333, .01175))


@pytest.mark.parametrize("drop", [_stone_bed_heavy, _stone_bed_light,
                                  _wood_bed],
                         ids=["stone-heavy", "stone-light", "wood"])
def test_block_drop_bed_radiates_in_band(drop):
    case = drop()
    pcm, _ = checked_render(case)
    # The block's bulk modes now radiate their own faces; the one global
    # conversion sets the level, and the bed still carries the surface event.
    assert .10 < GLOBAL_MIC_GAIN * abs(pcm).max() < .55
    surface, _ = checked_render(replace(case, events=case.events[1:]))
    assert abs(surface).max() > .009
    assert 1500 < centroid(surface) < 5200


def test_bed_peak_grows_with_compression_work():
    heavy, _ = checked_render(_stone_bed_heavy())
    light, _ = checked_render(_stone_bed_light())
    assert abs(heavy).max() > abs(light).max()


def test_stone_bed_centres_above_wood():
    stone = centroid(checked_render(_stone_bed_light())[0])
    wood = centroid(checked_render(_wood_bed())[0])
    assert stone > 1.3*wood
