"""Shared entry point for the production-plan physical test fixtures."""
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from audio_metrics import (
    active_rms_and_peak,
    centroid,
    high_fraction,
    listen_metrics,
    spectral,
)
from fixtures import (
    ENGINE_DIR,
    MECHANISMS,
    ROOT,
    canary_observations as _canary_observations,
    compile_obs,
)
from metadata_fixtures import (
    extracted_contact,
    guided_observation,
    observation,
    renderer,
)


def canary_observations():
    """Canaries with the physical fixture's resolved observation contacts."""
    return _canary_observations(observation_factory=observation)


def _body_order_pair():
    """The same strike with the two bodies swapped."""
    al, wd, tab, ba, bb = _resting_block_pair()
    p_ab = compile_two_body_impact_plan(al, wd, ba, bb, [ImpactEvent(0.01, 0.5, (0.0, 0.0, 0.0), 0.01)], tab)
    p_ba = compile_two_body_impact_plan(wd, al, bb, ba, [ImpactEvent(0.01, 0.5, (0.0, 0.0, 0.0), 0.01)], tab)
    return p_ab, p_ba


def _bowl_ring(renderer, boundary, support):
    """The bowl's own shell-ring frequencies for one lip condition."""
    obs = canary_observations()["nest"]
    _, bowl, _ = renderer._contact_geometry(obs)
    bank = compile_body_resonator(
        material(bowl.material), replace(bowl, support_boundary=boundary),
        support_table=support)
    return bank.frequency_hz[np.asarray(bank.labels) == "shell"]


def _cantilever_render(renderer, monkeypatch):
    """A cantilever pluck rendered with a calibrated native-body tip pulse."""
    obs = replace(guided_observation("planar", "steel", "steel"), mechanism_kind="joint_lugre_and_seal",
                  joint_submode="cantilever_pluck", events=[DiscreteStrikeEvent(.05, .002, .42, .00012)],
                  power_w_48k=np.ones(SR//2))
    # Calibrated native-body output probe at the audit's reported peak.
    at = int(.05*SR)
    tip = np.zeros(obs.n_samples)
    tip[at:] = .95*np.arctanh(10**(-2.3/20)/.95)*np.exp(-np.arange(len(tip)-at)/(.03*SR))
    monkeypatch.setattr(renderer, "_render_modal_impacts", lambda *args, **kw: tip.copy())
    signal, _ = renderer.render_stream_window(obs)
    return obs, signal


def _contact_order():
    """Two contacts and their pulses in forward and reversed order."""
    _, _, _, _, _, p1 = _rail_strike()
    c_a = replace(p1.contacts[0], time_s=0.002, load_intervals=((0.0, 0.010, 15.0, 2.0e-6),))
    c_b = replace(p1.contacts[0], time_s=0.005, load_intervals=((0.0, 0.010, 25.0, 2.0e-6),))
    bk2 = replace(p1.body_b, per_event_pickup_gains=np.vstack([p1.body_b.per_event_pickup_gains, p1.body_b.per_event_pickup_gains]))
    p_fwd = replace(p1, body_b=bk2, contacts=(c_a, c_b))
    p_rev = replace(p1, body_b=bk2, contacts=(c_b, c_a))
    pf = np.zeros((2, 120)); pf[0, 48] = 40.0; pf[1, 48] = 60.0
    pr = pf[::-1].copy()
    return p_fwd, pf, p_rev, pr


def _high_energy_nest():
    """A nesting vessel struck twice at high energy."""
    nest = canary_observations()["nest"]
    first = nest.events[0]
    return replace(nest, events=[replace(first, energy_j=.50, time_s=.02),
                                 replace(first, energy_j=.06, time_s=.153)])


def _high_energy_tread():
    """A steel sphere landing on successively lower stone treads."""
    radius = (3*.10/(4*math.pi*material("steel").density_kg_m3))**(1/3)
    tread = extracted_contact([["impact", ["steel", "mineral_stone"]]], work=.14, speed=1., mass=.10,
                              config={"scene": {
                                  "specimen": {"shape": "solid_sphere",
                                               "spawn": {"radius": radius}},
                                  "support": {"shape": "solid_block",
                                              "spawn": {}}}})
    return replace(tread, events=[replace(tread.events[0], energy_j=e, time_s=s)
                                  for e, s in ((.14, .03), (.07, .17), (.035, .32))])


def _later_seated_pair():
    """A free strike alone and with a later seated strike."""
    al, wd, tab, ba, bb = _resting_block_pair()
    gl = material("glass")
    ba_free = BodyGeometrySpec(al.name, "solid_block", 0.2, (0.05, 0.05, 0.03), support_boundary="free")
    bg_rest = BodyGeometrySpec(gl.name, "solid_block", 0.2, (0.06, 0.06, 0.025), support_boundary="table_resting")
    e0_f = ImpactEvent(0.01, 0.5, (0.0, 0.0, 0.0), 0.01, a_on_support=False)
    e1_s = ImpactEvent(0.10, 0.5, (0.0, 0.0, 0.0), 0.01, a_on_support=True)
    p_one = compile_two_body_impact_plan(al, gl, ba_free, bg_rest, [e0_f], tab)
    p_two = compile_two_body_impact_plan(al, gl, ba_free, bg_rest, [e0_f, e1_s], tab)
    return p_one, p_two


def _loaded_slide_hit():
    """A wood strike during a loaded slide that starts at sample 300."""
    hit = observation("wood")
    n = hit.n_samples
    load = np.full(n, 1.1)
    speed = np.full(n, .18)
    load[:300] = speed[:300] = 0
    return replace(hit, events=[replace(hit.events[0], time_s=.21)],
                   load_n_48k=load, slip_speed_48k=speed)


def _nested_vessel():
    return canary_observations()["nest"]


def _rail_strike():
    """A punch strike on a rail-supported board: the plan the receiver tests share."""
    wd = material("hardwood")
    al = material("aluminum")
    punch = BodyGeometrySpec(al.name, "solid_cylinder", 0.318, (0.025, 0.06, 0.025))
    board = BodyGeometrySpec(
        wd.name, "flat_plate", 0.449, (0.24, 0.16, 0.018), 0.018, "rail_supported",
        rail_spacing_m=0.17, rail_radius_m=0.008, fixture_mass_kg=4.87,
        fixture_footprint_m=(0.3, 0.23), fixture_thickness_m=0.008, flexural_modulus_pa=1.2e9,
    )
    strike = ImpactEvent(0.01, 0.04, (0.0, 0.0, 0.0), 0.003)
    plan = compile_two_body_impact_plan(al, wd, punch, board, [strike], resolved_geometry=True)
    return al, wd, punch, board, strike, plan


def _resting_block_pair():
    """Two blocks of different materials resting on one shared table."""
    al = material("aluminum")
    wd = material("hardwood")
    tab = BodyGeometrySpec(wd.name, "flat_table", wd.density_kg_m3 * 1.0 * 0.6 * 0.04, (1.0, 0.6, 0.04))
    ba = BodyGeometrySpec(al.name, "solid_block", 0.2, (0.05, 0.05, 0.03), support_boundary="table_resting")
    bb = BodyGeometrySpec(wd.name, "solid_block", 0.2, (0.08, 0.08, 0.04), support_boundary="table_resting")
    return al, wd, tab, ba, bb


def _rim_and_floor_cup():
    """The recorded cup struck on the rim and on the inner floor."""
    return canary_observations()["cup"]


def _rolled_sphere_obs():
    return extracted_contact([["roll", ["phenolic_sphere", "hardwood"]],
                              ["impact", ["phenolic_sphere", "phenolic_sphere"]]],
                             work=.006, speed=.30, mass=.305, rolling=True)


def _rolling_sidecar(folder, source):
    """A rolling driver and its contact sidecar for one power source."""
    root = Path(folder)
    times = np.arange(12)*.025
    sidecar = root/"contact.npz"
    np.savez(sidecar, times=times, support_load_n=np.full(12, 1.8), slip_speed_m_s=np.zeros(12),
             rotational_surface_speed_m_s=np.full(12, .30))
    driver = root/"roll_driver.npz"
    power = np.where((times >= .05) & (times < .15), .15, 0.)
    np.savez(driver, times=times, power_w=power if source != "none" else np.zeros_like(power),
             events_json=json.dumps({"power_source": source}))
    row = {"driver": str(driver), "contact_npz_path": str(sidecar),
           "scene_channels": [["roll", ["wood", "hardwood"]]]}
    return row, {"canonical": folder, "contacts": folder}


def _table_amp(plan, ev_i):
    """The amplitude the shared table receives from one event."""
    tot = 0.0
    for bk in (plan.body_a, plan.body_b):
        mask = np.asarray(bk.labels) == "table"
        if mask.any():
            tot = tot + bk.per_event_pickup_gains[ev_i, mask] * bk.gain_rad[mask] / bk.mass_kg[mask]
    return tot


def _tape_measure_joint():
    """A steel tape sliding through a rigid chute with a recorded stop."""
    obs = replace(guided_observation("planar", "steel", "rigid_chute"),
                  mechanism_kind="joint_lugre_and_seal", joint_submode="tape_measure")
    return replace(obs, power_w_48k=np.full(obs.n_samples, .085),
                   slip_speed_48k=np.empty(0), load_n_48k=np.empty(0))


def _trailing_pulse_padding():
    """One pulse padded with trailing zeros to two lengths."""
    _, _, _, _, _, p1 = _rail_strike()
    pulse_short = np.zeros((1, 172))
    pulse_short[0, 48] = 50.0
    pulse_long = np.zeros((1, 330))
    pulse_long[0, 48] = 50.0
    return p1, pulse_short, p1, pulse_long


def _wood_drawer_joint():
    """A wood drawer runner sliding on a medium wood guide."""
    return replace(guided_observation("planar", "wood_drawer_runner", "wood_medium"),
                   mechanism_kind="joint_lugre_and_seal", joint_submode="wood_drawer")
