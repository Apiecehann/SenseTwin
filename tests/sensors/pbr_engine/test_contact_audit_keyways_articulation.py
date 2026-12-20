import json
import math
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from sensetwin.sensors.audio.pbr_engine import distributed_contact
from metadata_fixtures import observation
from physical_fixtures import renderer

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
    assert GLOBAL_MIC_GAIN * np.max(abs(y)) < .17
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
