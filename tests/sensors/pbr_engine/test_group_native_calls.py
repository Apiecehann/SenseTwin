"""Group rendering keeps one native modal call per compiled group."""
from __future__ import annotations

import numpy as np
import pytest

import group_cases as cases
from fixtures import make_renderer
from sensetwin.sensors.audio.pbr_engine.physics.group import compile_group_plan
from sensetwin.sensors.audio.pbr_engine.render.group import render_group_plan
from test_group_plan import measured_preloads
from test_group_render import _bounded, _impact, _split_groups


@pytest.fixture
def renderer():
    return make_renderer()


def _native_calls(renderer):
    """Record the two banks of every native call, then render for real."""
    seen = []
    original = renderer._principled_native

    def spy(plan, n_samples, seating):
        seen.append(plan.body_a)
        assert plan.body_b.frequency_hz.size == 0
        assert plan.body_b.per_event_pickup_gains.shape[1] == 0
        return original(plan, n_samples, seating)

    renderer._principled_native = spy
    return seen


def test_two_disconnected_groups_get_one_native_call_each(renderer):
    objects, holds, events = _split_groups()
    plan = compile_group_plan(
        objects, holds, events, preloads=measured_preloads(objects, holds))
    impact = _impact((0.01, 0.02))
    rows = _bounded(plan, impact)
    seen = _native_calls(renderer)
    _, meta = render_group_plan(renderer, plan, impact, 9600, seed=3)
    assert meta["groups"] == 2
    assert len(seen) == 2
    for bank in seen:
        assert any(
            np.array_equal(bank.frequency_hz, item.compiled.bank.frequency_hz)
            and np.array_equal(bank.per_event_pickup_gains,
                               rows[item.group.id])
            for item in plan.groups
        )
    assert len({bank.frequency_hz.tobytes() for bank in seen}) == 2


def test_one_group_gets_one_native_call(renderer):
    event = cases.strike("B.block.p0", "A.block.p0", 0.01)
    objects, holds = cases.chain_objects(), cases.chain_holds()
    plan = compile_group_plan(
        objects, holds, (event,), preloads=measured_preloads(objects, holds))
    impact = _impact((0.01,))
    rows = _bounded(plan, impact)
    seen = _native_calls(renderer)
    _, meta = render_group_plan(renderer, plan, impact, 4800, seed=1)
    assert meta["groups"] == 1
    assert len(seen) == 1
    np.testing.assert_array_equal(
        seen[0].per_event_pickup_gains, rows[plan.groups[0].group.id])
