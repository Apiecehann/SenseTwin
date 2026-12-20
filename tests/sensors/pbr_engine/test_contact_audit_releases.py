import json
import math
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE,
    RHO_AIR,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import cantilever_bank
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from metadata_fixtures import observation
from physical_fixtures import renderer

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
    pcm = GLOBAL_MIC_GAIN * y
    assert 0.01 < max(abs(pcm)) < .65 and max(abs(np.diff(pcm))) < .5
    radiated = (np.sum(y.astype(float)**2)*4*math.pi
                /(SR*AIR_IMPEDANCE))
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
