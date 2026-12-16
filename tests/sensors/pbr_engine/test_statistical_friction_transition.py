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
from sensetwin.sensors.audio.pbr_engine.render.statistical_friction_energy import (
    radiated_pcm_energy,
)
from sensetwin.sensors.audio.pbr_engine.render.statistical_friction_transition import (
    ContactStateMixer,
)
from sensetwin.sensors.audio.pbr_engine.render.statistical_friction_mix import (
    membership,
)
from test_statistical_friction import OBJECTS, SPEC, _chunk, _row, _window


def test_membership_crossfade_uses_measured_onset_and_duration():
    mixer = ContactStateMixer(sample_rate=100)
    first = mixer.plan({"a": True}, {"a": 0}, {"a": 10}, 20)
    assert first["a"][-1] == pytest.approx(1.0)
    weights = mixer.plan({"a": True, "b": True}, {"a": 0, "b": 10},
                         {"a": 10, "b": 4}, 20, origin_sample=1000)
    assert weights["b"][:10] == pytest.approx(0.0)
    assert weights["b"][11] == pytest.approx(0.25 / np.sqrt(2.0))
    assert weights["b"][-1] == pytest.approx(1.0 / np.sqrt(2.0))
    assert mixer.last_transition["onset_s"] == pytest.approx(10.1)
    assert mixer.last_transition["duration_s"] == pytest.approx(0.04)
    again = mixer.plan({"a": True, "b": True}, {"a": 0, "b": 10},
                       {"a": 10, "b": 4}, 20, origin_sample=1020)
    np.testing.assert_array_equal(again["a"], weights["a"][-1] * np.ones(20))
    assert mixer.transition_count == 1


def test_initial_simultaneous_membership_has_no_fabricated_transition():
    mixer = ContactStateMixer()
    weights = mixer.plan({"a": True, "b": True}, {"a": 0, "b": 0},
                         {"a": 10, "b": 10}, 10)
    assert mixer.transition_count == 0
    assert weights["a"][-1] == pytest.approx(1.0 / np.sqrt(2.0))
    assert weights["b"][-1] == pytest.approx(1.0 / np.sqrt(2.0))


def test_departure_renormalizes_without_entering_transition():
    mixer = ContactStateMixer()
    mixer.plan({"a": True, "b": True}, {"a": 0, "b": 0},
               {"a": 10, "b": 10}, 10)
    weights = mixer.plan({"a": True}, {"a": 0}, {"a": 10}, 10)
    assert weights["a"][-1] == pytest.approx(1.0)
    assert mixer.transition_count == 0


def test_membership_requires_power_load_and_slip_together():
    row = _row(power=1.e-4, load=0.0, speed=0.1)
    chunk = _chunk((row,))
    active, _, _ = membership({"a": (chunk,)}, _window(), 48000)
    assert active == {"a": False}


def test_membership_onset_is_relative_to_observation_pcm_start():
    row = _row(start=2.9465, end=2.966666666666667)
    chunk = _chunk((row,))
    window = _window(start=96000, stop=192000, pre=96000)
    active, onsets, durations = membership({"a": (chunk,)}, window, 48000)
    assert active == {"a": True}
    assert onsets["a"] == pytest.approx(2.9465 * 48000)
    assert durations["a"] == pytest.approx(0.020166666666667 * 48000)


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
    assert np.max(np.abs(mixed)) <= np.max(np.abs(baseline)) + 1.e-15
    assert np.isfinite(mixed).all()
