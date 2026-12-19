"""Signed simultaneous contact work limits a joint modal candidate."""
from dataclasses import replace

import numpy as np
import pytest

from test_friction_render import _observation, _prepare, _renderer, _source
from test_native_parity import native_lib  # noqa: F401
from sensetwin.sensors.audio.pbr_engine.core.contact_work import (
    ContactPointEvent, impulse_work_j, signed_work_j,
)
from sensetwin.sensors.audio.pbr_engine.physics.friction_work import (
    friction_prefixes,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
    ModalEnergyError, audit_bank,
)


def _event(work=(-2., 1.), counts=(2,)):
    n = len(work)
    dt = .1 / len(counts)
    motion = np.tile([1., 0., 0.], (n, 1))
    points = dict(
        duration_s=np.full(len(counts), dt),
        substep_time_s=np.arange(1, len(counts) + 1) * dt,
        point_count=np.asarray(counts),
        world=np.zeros(n, int), shape0=np.ones(n, int),
        shape1=np.full(n, 2), body0=np.full(n, 3), body1=np.full(n, 4),
        normal_a_to_b=np.tile([0., 0., 1.], (n, 1)),
        force_on_body0_world_n=motion * np.asarray(work)[:, None] / dt,
        torque_on_body0_contact_nm=np.zeros_like(motion),
        relative_velocity_m_s=motion,
        post_relative_velocity_m_s=motion.copy(),
        relative_angular_velocity_rad_s=np.zeros_like(motion),
        post_relative_angular_velocity_rad_s=np.zeros_like(motion),
    )
    return ContactPointEvent("s", "s", 0, (1, 2), 0., points)


def _obs(event):
    return replace(_observation((_source(),)), contact_points=event)


def test_stopping_unit_mass_requires_endpoint_motion():
    points = _event((-1.,), (1,)).points
    points["post_relative_velocity_m_s"][:] = 0.
    assert signed_work_j(points)[0, 1] == -1.
    assert impulse_work_j(points)[0, 1] == -.5
    del points["post_relative_velocity_m_s"]
    with pytest.raises(ValueError, match="post_relative"):
        impulse_work_j(points)


def test_small_sliding_and_rolling_survive_reversal():
    p = _event((-1.,), (1,)).points
    p["duration_s"][:] = 1.
    small = 2. ** -32
    p["force_on_body0_world_n"][:] = [small, 0., -1.]
    p["torque_on_body0_contact_nm"][:] = [-small, 0., 1.]
    for key in ("relative_velocity_m_s", "relative_angular_velocity_rad_s"):
        p[key][:] = [3 * small, 0., 1.]
        p["post_" + key][:] = [-small, 0., 1.]
    expected = [-1., small ** 2, -small ** 2, 1.]
    np.testing.assert_array_equal(impulse_work_j(p)[0], expected)


def test_signed_simultaneous_work_and_normal_return():
    event = _event()
    assert friction_prefixes(event, _source(), 4800)[1][0] == 1.
    event.points["torque_on_body0_contact_nm"][0, 2] = 5.
    event.points["post_relative_angular_velocity_rad_s"][0, 2] = 2.
    assert friction_prefixes(event, _source(), 4800)[1][0] == .5
    event.points["force_on_body0_world_n"][1, 2] = 5.
    event.points["relative_velocity_m_s"][1, 2] = 1.
    assert friction_prefixes(event, _source(), 4800)[1][0] == .25


def test_one_event_cannot_spend_another_pair():
    event = _event()
    event.points["shape0"][0] = 9
    with pytest.raises(ValueError, match="shape pair"):
        friction_prefixes(event, _source(), 4800)


def test_both_banks_share_one_constraint(native_lib):
    renderer = _renderer(native_lib)
    plan = _prepare(renderer, _obs(_event()))
    assert plan.sources[0].scale == 1.
    work = [audit_bank(renderer, b.bank, b.drive).max_work
            for b in plan.sources[0].banks]
    assert len(work) == 2 and min(work) > 0
    limit = (max(work) + sum(work)) / 2
    with pytest.raises(ModalEnergyError, match="infeasible"):
        _prepare(renderer, _obs(_event((-limit,), (1,))))


def test_later_work_cannot_fund_earlier_drive(native_lib):
    renderer = _renderer(native_lib)
    renderer.modal_state = {}
    with pytest.raises(ModalEnergyError, match="sample 1 "):
        _prepare(renderer, _obs(_event((0., -1.), (1, 1))))
    assert renderer.modal_state == {}


def test_missing_couple_motion_never_uses_scalar_power(native_lib):
    event = _event()
    del event.points["post_relative_angular_velocity_rad_s"]
    with pytest.raises(ValueError, match="post_relative"):
        _prepare(_renderer(native_lib), _obs(event))


def test_swapping_bodies_preserves_work():
    event = _event()
    p = event.points
    for a, b in (("shape0", "shape1"), ("body0", "body1")):
        p[a], p[b] = p[b], p[a]
    for name in ("normal_a_to_b", "force_on_body0_world_n",
                 "relative_velocity_m_s", "post_relative_velocity_m_s"):
        p[name] *= -1
    assert friction_prefixes(event, _source(), 4800)[1][0] == 1.


def test_recontact_cannot_spend_prior_work():
    with pytest.raises(ValueError, match="contiguous"):
        friction_prefixes(_event(counts=(1, 0, 1)), _source(), 4800)


def test_carried_state_cannot_use_rest_audit(native_lib):
    renderer = _renderer(native_lib)
    renderer.modal_state = {"bank": (1., 0.)}
    with pytest.raises(ModalEnergyError, match="rest"):
        _prepare(renderer, _obs(_event()))
    assert renderer.modal_state == {"bank": (1., 0.)}
