"""Group rendering shares one pulse preparation across additive banks."""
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
    """Record one shared preparation and each additive bank call."""
    seen = {"prepare": [], "banks": []}
    prepare = renderer._prepare_principled_pulses
    bank_call = renderer._render_principled_bank_from_pulses

    def prepare_spy(plan, n_samples, seating):
        result = prepare(plan, n_samples, seating)
        seen["prepare"].append((plan, result))
        return result

    def bank_spy(bank, rows, pulses, n_samples, seating):
        seen["banks"].append((bank, rows, pulses))
        return bank_call(bank, rows, pulses, n_samples, seating)

    renderer._prepare_principled_pulses = prepare_spy
    renderer._render_principled_bank_from_pulses = bank_spy
    return seen


def _assert_shared(seen, count):
    assert len(seen["prepare"]) == 1
    assert len(seen["banks"]) == count
    _, (_, pulses, derivatives) = seen["prepare"][0]
    for _, rows, bank_pulses in seen["banks"]:
        assert bank_pulses is pulses
        assert rows is seen["prepare"][0][1][0]
    return pulses, derivatives


def test_two_disconnected_groups_share_pulses(renderer):
    objects, holds, events = _split_groups()
    plan = compile_group_plan(
        objects, holds, events, preloads=measured_preloads(objects, holds))
    impact = _impact((0.01, 0.02))
    rows = _bounded(plan, impact)
    seen = _native_calls(renderer)
    _, meta = render_group_plan(renderer, plan, impact, 9600, seed=3)
    pulses, derivatives = _assert_shared(seen, 2)
    assert pulses.shape == derivatives.shape == (2, pulses.shape[1])
    assert meta["groups"] == 2
    for bank, _, _ in seen["banks"]:
        assert any(
            np.array_equal(bank.frequency_hz, item.compiled.bank.frequency_hz)
            and np.array_equal(bank.per_event_pickup_gains,
                               rows[item.group.id])
            for item in plan.groups
        )
    assert len({bank.frequency_hz.tobytes()
                for bank, _, _ in seen["banks"]}) == 2


def test_one_group_uses_one_preparation_and_one_additive_bank(renderer):
    event = cases.strike("B.block.p0", "A.block.p0", 0.01)
    objects, holds = cases.chain_objects(), cases.chain_holds()
    plan = compile_group_plan(
        objects, holds, (event,), preloads=measured_preloads(objects, holds))
    impact = _impact((0.01,))
    rows = _bounded(plan, impact)
    seen = _native_calls(renderer)
    _, meta = render_group_plan(renderer, plan, impact, 4800, seed=1)
    _assert_shared(seen, 1)
    assert meta["groups"] == 1
    np.testing.assert_array_equal(
        seen["banks"][0][0].per_event_pickup_gains,
        rows[plan.groups[0].group.id])


def test_empty_event_plan_makes_no_native_calls(renderer):
    objects, holds = cases.chain_objects(), cases.chain_holds()
    plan = compile_group_plan(
        objects, holds, (), preloads=measured_preloads(objects, holds))
    impact = _impact(())
    seen = _native_calls(renderer)
    audio, meta = render_group_plan(renderer, plan, impact, 4800, seed=1)
    assert np.all(audio == 0.0)
    assert meta["events"] == 0
    assert seen == {"prepare": [], "banks": []}
