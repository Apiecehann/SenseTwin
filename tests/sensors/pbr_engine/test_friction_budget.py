"""Discrete impacts and continuous friction share one final work budget."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.friction_source import (
    ContinuousFrictionSource,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation, DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.render.friction import friction_credit
from sensetwin.sensors.audio.pbr_engine.render.friction_geometry import (
    frozen_traction_force,
)
from sensetwin.sensors.audio.pbr_engine.render.pressure_budget import (
    FULL_FIELD_CREDIT_SCALE, PressureBudgetMixin,
)


def _observation(n_samples=4):
    source = ContinuousFrictionSource(
        source_id="s", member_a="A", port_a="A.plate.p0",
        member_b="B", port_b="B.plate.p0", start_s=0.0,
        end_s=n_samples / 48000, n_samples=1, sample_times_s=(0.0,),
        normal=((0.0, 0.0, 1.0),), normal_load_n=(1.0,),
        slip_speed_m_s=(1.0,), power_w=(0.01,), material_a="steel",
        material_b="steel", segment_id="s", provenance="synthetic",
        tangential_force_world_n=((1.0, 0.0, 0.0),),
        position_world_m=((0.0, 0.0, 0.0),),
    )
    event = DiscreteStrikeEvent(1 / 48000, 0.02)
    return CausalSceneObservation(
        "group_impact", n_samples / 48000, n_samples, 7,
        contact_mu=0.35, events=(event,), friction_sources=(source,),
    )


def test_friction_and_impact_credit_are_added_once():
    obs = _observation()
    expected = friction_credit(obs)
    expected[1] += obs.events[0].energy_j * FULL_FIELD_CREDIT_SCALE
    np.testing.assert_allclose(
        PressureBudgetMixin._contact_credit(obs), expected, rtol=1.0e-15)


def test_credited_work_includes_friction_and_impact_joules():
    obs = _observation()
    _pcm, meta = PressureBudgetMixin()._finalize_pressure(
        np.zeros(obs.n_samples), obs)
    assert meta["pressure_budget"]["credited_work_j"] == pytest.approx(
        4 * 0.01 / 48000 + obs.events[0].energy_j, rel=1.0e-15)


def test_traction_stays_in_the_frozen_graph_group_frame():
    source = _observation().friction_sources[0]
    poses = np.array([[0., 0., 0., 0., 0., 0., 1.],
                      [0., 0., 0., 0., 0., 2 ** -0.5, 2 ** -0.5]])
    source = replace(
        source, n_samples=2, end_s=0.04, sample_times_s=(0.0, 0.02),
        normal=np.repeat(source.normal, 2, 0),
        normal_load_n=np.repeat(source.normal_load_n, 2),
        slip_speed_m_s=np.repeat(source.slip_speed_m_s, 2),
        power_w=np.repeat(source.power_w, 2),
        position_world_m=np.repeat(source.position_world_m, 2, 0),
        member_a_poses_xyzw=poses[:1].repeat(2, 0),
        member_b_poses_xyzw=poses,
        tangential_force_world_n=np.array([[1., 0., 0.]] * 2))
    np.testing.assert_allclose(
        frozen_traction_force(source), [[1., 0., 0.], [1., 0., 0.]],
        atol=1.0e-15)
