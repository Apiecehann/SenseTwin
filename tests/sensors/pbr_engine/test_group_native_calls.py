"""Group rendering shares one pulse preparation across additive banks."""
from __future__ import annotations

import numpy as np
import pytest

import group_cases as cases
from fixtures import make_renderer
from sensetwin.sensors.audio.pbr_engine.physics.group import compile_group_plan
from sensetwin.sensors.audio.pbr_engine.render.group import render_group_plan
from sensetwin.sensors.audio.pbr_engine.render.native_batch import PbrJobKind
from test_group_plan import measured_preloads
from test_group_render import driven_pickups, _impact, _split_groups


@pytest.fixture
def renderer():
    return make_renderer()


def _native_calls(renderer):
    """Record generic preparation and additive pulse-bank descriptors."""
    seen = {"prepare": [], "banks": []}
    batch = renderer.native_batch

    class BatchSpy:
        def run(self, jobs):
            for job in jobs:
                self.record(job)
            return batch.run(jobs)

        def record(self, job):
            if job.kind == PbrJobKind.PREPARE_IMPACT_PULSES:
                seen["prepare"].append(job.data.prepare_pulses)
            if job.kind == PbrJobKind.PULSE_BANK:
                seen["banks"].append(job.data.pulse_bank)

    renderer.native_batch = BatchSpy()
    return seen


def _bank_arrays(data):
    """Expose descriptor arrays while NativeBatch still owns their storage."""
    events = np.ctypeslib.as_array(data.events, shape=(data.n_events, 6))
    pickup = np.ctypeslib.as_array(data.pickup, shape=(data.n_events,
                                                      data.n_modes))
    pulses = np.ctypeslib.as_array(data.pulses, shape=(data.n_events,
                                                      data.pulse_stride))
    modes = np.ctypeslib.as_array(data.modes, shape=(data.n_modes, 4))
    return modes[:, 0], pickup, events, pulses


def _assert_shared(seen, count):
    assert len(seen["prepare"]) == 1
    assert len(seen["banks"]) == count
    prepared = seen["prepare"][0]
    shape = prepared.n_events, prepared.pulse_stride
    rows = np.ctypeslib.as_array(prepared.events, shape=(prepared.n_events, 6))
    pulses = np.ctypeslib.as_array(prepared.out_pulses, shape=shape)
    derivatives = np.ctypeslib.as_array(prepared.out_derivatives, shape=shape)
    for bank in seen["banks"]:
        _, _, bank_rows, bank_pulses = _bank_arrays(bank)
        assert np.shares_memory(bank_rows, rows)
        assert np.shares_memory(bank_pulses, pulses)
    return pulses, derivatives


def test_two_disconnected_groups_share_pulses(renderer):
    objects, holds, events = _split_groups()
    plan = compile_group_plan(
        objects, holds, events, preloads=measured_preloads(objects, holds))
    impact = _impact((0.01, 0.02))
    rows = driven_pickups(plan, impact)
    seen = _native_calls(renderer)
    _, meta = render_group_plan(renderer, plan, impact, 9600, seed=3)
    pulses, derivatives = _assert_shared(seen, 2)
    assert pulses.shape == derivatives.shape == (2, pulses.shape[1])
    assert meta["groups"] == 2
    for bank in seen["banks"]:
        frequencies, pickup, _, _ = _bank_arrays(bank)
        assert any(
            np.array_equal(frequencies, item.compiled.bank.frequency_hz)
            and np.array_equal(pickup, rows[item.group.id])
            for item in plan.groups
        )
    assert len({_bank_arrays(bank)[0].tobytes()
                for bank in seen["banks"]}) == 2


def test_one_group_uses_one_preparation_and_one_additive_bank(renderer):
    event = cases.strike("B.block.p0", "A.block.p0", 0.01)
    objects, holds = cases.chain_objects(), cases.chain_holds()
    plan = compile_group_plan(
        objects, holds, (event,), preloads=measured_preloads(objects, holds))
    impact = _impact((0.01,))
    rows = driven_pickups(plan, impact)
    seen = _native_calls(renderer)
    _, meta = render_group_plan(renderer, plan, impact, 4800, seed=1)
    _assert_shared(seen, 1)
    assert meta["groups"] == 1
    frequencies, pickup, _, _ = _bank_arrays(seen["banks"][0])
    np.testing.assert_array_equal(frequencies,
                                  plan.groups[0].compiled.bank.frequency_hz)
    np.testing.assert_array_equal(pickup, rows[plan.groups[0].group.id])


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
