import json
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from fixtures import tape_observation
from metadata_fixtures import observation
from physical_fixtures import renderer
from golden import assert_canary, playback_canary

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
    pcm = playback_canary(renderer, tape_observation())
    assert_canary("tape", pcm)
