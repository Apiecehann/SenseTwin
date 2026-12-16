"""Bounded contact-membership crossfade and energy-accounting contracts."""
from copy import copy
from dataclasses import replace
import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import (
    AssemblySpec, ElementSpec, PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.model import GroupObject
from sensetwin.sensors.audio.pbr_engine.render.statistical_friction import (
    StatisticalFrictionRenderer,
)
from sensetwin.sensors.audio.pbr_engine.render.statistical_friction_energy \
    import radiated_pcm_energy
from sensetwin.sensors.audio.pbr_engine.render.statistical_friction_transition \
    import ContactStateMixer
from sensetwin.sensors.audio.pbr_engine.render.statistical_friction_mix import (
    _cap_total, membership,
)
from test_statistical_friction import OBJECTS, SPEC, _chunk, _row, _window


def test_membership_crossfade_uses_measured_onset_and_duration():
    mixer = ContactStateMixer(sample_rate=100)
    first = mixer.plan({"a": True}, {"a": 0}, {"a": 10}, 20)
    assert first["a"][-1] == pytest.approx(1.0)
    weights = mixer.plan({"a": True, "b": True}, {"a": 0, "b": 10},
                         {"a": 10, "b": 4}, 20, origin_sample=1000)
    assert weights["b"][:10] == pytest.approx(0.0)
    assert weights["b"][11] == pytest.approx(0.125)
    assert weights["b"][-1] == pytest.approx(0.5)
    assert mixer.last_transition["onset_s"] == pytest.approx(10.1)
    assert mixer.last_transition["duration_s"] == pytest.approx(0.04)
    again = mixer.plan({"a": True, "b": True}, {"a": 0, "b": 10},
                       {"a": 10, "b": 4}, 20, origin_sample=1020,
                       power={"a": 1.0, "b": 100.0})
    np.testing.assert_array_equal(again["a"], weights["a"][-1] * np.ones(20))
    assert mixer.transition_count == 1


def test_initial_simultaneous_membership_has_no_fabricated_transition():
    mixer = ContactStateMixer()
    weights = mixer.plan({"a": True, "b": True}, {"a": 0, "b": 0},
                         {"a": 10, "b": 10}, 10)
    assert mixer.transition_count == 0
    assert weights["a"][-1] == pytest.approx(0.5)
    assert weights["b"][-1] == pytest.approx(0.5)


def test_departure_renormalizes_without_entering_transition():
    mixer = ContactStateMixer()
    mixer.plan({"a": True, "b": True}, {"a": 0, "b": 0},
               {"a": 10, "b": 10}, 10)
    weights = mixer.plan({"a": True}, {"a": 0}, {"a": 10}, 10)
    assert weights["a"][-1] == pytest.approx(1.0)
    assert mixer.transition_count == 0


def test_departure_uses_measured_span_for_click_free_release():
    mixer = ContactStateMixer(sample_rate=100)
    mixer.plan({"a": True, "b": True}, {"a": 0, "b": 0},
               {"a": 10, "b": 20}, 30)
    weights = mixer.plan({"a": True}, {"a": 0}, {"a": 10}, 30)
    assert weights["b"][0] > 0.0
    assert weights["b"][-1] == pytest.approx(0.0)


def test_membership_requires_power_load_and_slip_together():
    row = _row(power=1.e-4, load=0.0, speed=0.1)
    chunk = _chunk((row,))
    active, _, _, _ = membership({"a": (chunk,)}, _window(), 48000)
    assert active == {"a": False}


def test_membership_onset_is_relative_to_observation_pcm_start():
    row = _row(start=2.9465, end=2.966666666666667)
    chunk = _chunk((row,))
    window = _window(start=96000, stop=192000, pre=96000)
    active, onsets, durations, _ = membership({"a": (chunk,)}, window, 48000)
    assert active == {"a": True}
    assert onsets["a"] == pytest.approx(2.9465 * 48000)
    assert durations["a"] == pytest.approx(0.020166666666667 * 48000)


def test_nearby_entries_share_the_measured_contact_cohort():
    mixer = ContactStateMixer(sample_rate=100)
    mixer.plan({"a": True}, {"a": 0}, {"a": 10}, 20)
    mixer.plan({"a": True, "b": True}, {"a": 0, "b": 10},
               {"a": 10, "b": 4}, 20)
    mixer.plan({"a": True, "b": True, "c": True},
               {"a": 0, "b": 10, "c": 12}, {"a": 10, "b": 4, "c": 2}, 20)
    assert mixer.last_transition["entering_sources"] == ["b", "c"]
    assert mixer.last_transition["incumbent_sources"] == ["a"]
    assert mixer.weights == pytest.approx({"a": 1.0 / 3.0,
                                           "b": 1.0 / 3.0,
                                           "c": 1.0 / 3.0})


def test_group_weights_use_measured_power_without_fixed_decibels():
    mixer = ContactStateMixer()
    weights = mixer.plan({"a": True, "b": True}, {"a": 0, "b": 0},
                         {"a": 10, "b": 10}, 10, power={"a": 16, "b": 1})
    total = 16.0 ** 0.1 + 1.0
    assert weights["a"][-1] == pytest.approx(16.0 ** 0.1 / total)
    assert weights["b"][-1] == pytest.approx(1.0 / total)


def test_running_texture_normalization_does_not_follow_window_drops():
    mixer = ContactStateMixer()
    wave = np.tile((1.0, -1.0), 50)[:, None]
    first = mixer.observe("a", wave)
    second = mixer.observe("a", wave * 2.0)
    assert first == pytest.approx(1.0)
    assert second == pytest.approx(np.sqrt(2.5))


def test_running_texture_normalization_ignores_dc_offset():
    mixer = ContactStateMixer()
    wave = np.tile((1.0, -1.0), 50)[:, None]
    assert mixer.observe("a", wave + 100.0) == pytest.approx(1.0)


def test_inactive_sources_do_not_join_membership():
    mixer = ContactStateMixer()
    weights = mixer.plan({"a": True, "b": False}, {"a": 0, "b": 0},
                         {"a": 10, "b": 10}, 10)
    assert mixer.membership == frozenset({"a"})
    assert "b" not in weights


def test_total_energy_cap_uses_committed_core_and_scales_once():
    raw = {"a": np.ones((100, 1))}
    mixed = np.full((100, 1), 2.0)
    gains = {"a": np.ones(100)}
    budget = 1.e-6
    _cap_total(raw, mixed, gains, 10, 20, budget, 48000)
    assert radiated_pcm_energy(mixed[10:20], 48000) <= budget + 1.e-15
    assert np.all(gains["a"] <= 1.0)


def test_contact_timescale_highpass_rejects_dc_and_keeps_texture():
    mixer = ContactStateMixer(sample_rate=100)
    dc = mixer.highpass("a", np.ones((1000, 1)), 10.0)
    assert np.max(np.abs(dc[100:])) < 1.e-6
    wave = np.sin(2.0 * np.pi * 0.2 * np.arange(1000))[:, None]
    clean = mixer.highpass("b", wave, 10.0)
    assert np.sqrt(np.mean(clean[100:] ** 2)) > 0.5


def test_window_join_removes_boundary_offset_over_measured_span():
    mixer = ContactStateMixer()
    first = np.zeros((4, 2))
    mixer.join_window(first, 2)
    second = np.ones((4, 2))
    mixer.join_window(second, 2)
    assert second[0, 0] == pytest.approx(0.0)
    assert second[1, 0] == pytest.approx(1.0)
    assert second[2, 0] == pytest.approx(1.0)


def _support_objects():
    port = PortSpec("p", "point", radius_m=0.01)
    element = ElementSpec("e", "solid", "wood", (0.03, 0.01, 0.01),
                          boundary="free", rigid_body=True, ports=(port,))
    support = GroupObject("support", AssemblySpec((element,), ()), 0.5)
    return OBJECTS + (support,)


def _two_sources():
    first = _row(source="a", segment="a", start=0.0, end=0.5)
    second = copy(_row(source="b", segment="b", start=0.1, end=0.5))
    second.port_a = "support.e.p"
    first_chunk = _chunk((first,))
    second_chunk = _chunk((second,))
    return first_chunk, replace(second_chunk, member_a="support")


def _render(chunks):
    renderer = StatisticalFrictionRenderer(_support_objects())
    renderer.render_window(_window(), (chunks[0],), np.zeros((24000, 1)))
    pcm = np.zeros((24000, 1))
    renderer.render_window(_window(index=1), chunks, pcm)
    return renderer, pcm


def test_window_mixer_is_deterministic_bounded_and_energy_closed():
    chunks = _two_sources()
    first, pcm = _render(chunks)
    second, repeated = _render(chunks)
    np.testing.assert_array_equal(pcm, repeated)
    assert first.mixer.transition_count == 1
    assert first.mixer.last_transition["entering_sources"] == ["b"]
    assert len(first.mixer.membership) == 2
    for row in first.meta["energy"]["pair_energy"]:
        total = sum(row[name] for name in (
            "R_tex", "R_mod", "L_mod", "V_mod", "W_unradiated"))
        assert total == pytest.approx(row["W_allowance"], abs=1.e-15)
        assert row["R_tex"] <= row["A_tex"] + 1.e-15


def test_mixer_never_adds_energy_over_independent_texture_sources():
    chunks = _two_sources()
    baseline = np.zeros((24000, 1))
    renderer = StatisticalFrictionRenderer(_support_objects())
    for chunk in chunks:
        renderer.render_chunk(chunk, baseline)
    _, mixed = _render(chunks)
    assert np.sum(mixed ** 2) <= np.sum(baseline ** 2) + 1.e-12
    assert np.isfinite(mixed).all()
