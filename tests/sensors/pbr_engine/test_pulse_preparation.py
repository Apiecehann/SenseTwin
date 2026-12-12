"""Compact native pulse preparation and forced prepared-group seating."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from fixtures import compile_obs, make_renderer, observation
from reference_kernel import ReferenceSymbol
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.render.native_batch import make_job
from sensetwin.sensors.audio.pbr_engine.render.rigid import pulse
from test_group_render import _authored_observation
from test_native_parity import native_lib as native_library


def _case(n_samples=960):
    obs = replace(observation("wood", [(0.0, 0.0, 0.0),
                                       (0.1, 0.0, 0.0)]),
                  duration_s=n_samples / SR, n_samples=n_samples)
    obs = replace(obs, events=[replace(obs.events[0], time_s=0.005),
                               replace(obs.events[1], time_s=0.010)])
    return compile_obs(obs), np.ones(n_samples)


def _double_empty_bank(plan, seating):
    """The former production path, retained only as a test oracle."""
    renderer = make_renderer()
    rows = pulse._contact_rows(plan)
    stride = max(renderer._contact_pulse_stride(c) for c in plan.contacts)
    pulses = np.zeros((len(rows), stride))
    derivatives = np.zeros_like(pulses)
    audio, force, df = (np.zeros(len(seating)) for _ in range(3))
    empty = np.empty((0, 4))
    pickup = np.empty((len(rows), 0))
    from sensetwin.sensors.audio.pbr_engine.render.native_batch import (
        NativeBatch, PbrJobKind,
    )
    job = make_job(
        PbrJobKind.IMPACT, sample_rate=SR,
        modes_a=empty, n_modes_a=0, pickup_a=pickup,
        modes_b=empty, n_modes_b=0, pickup_b=pickup,
        events=rows, n_events=len(rows), seating_decay=seating,
        out_audio=audio, out_force=force, out_dforce_dt=df,
        out_event_force=pulses, out_event_dforce_dt=derivatives,
        pulse_stride=stride, n_samples=len(seating))
    NativeBatch(renderer.sdt_so).run([job])
    return rows, pulses, derivatives


@pytest.mark.parametrize("n_samples", [960, 3840])
def test_compact_pulses_match_double_empty_bank(n_samples):
    plan, seating = _case(n_samples)
    actual = make_renderer()._prepare_principled_pulses(plan, n_samples,
                                                        seating)
    expected = _double_empty_bank(plan, seating)
    for actual_array, expected_array in zip(actual, expected):
        np.testing.assert_array_equal(actual_array, expected_array)


def test_compact_pulses_match_native_double_empty_bank(native_library):
    if not hasattr(native_library, "sdt_pbr_run_jobs"):
        pytest.skip("native library predates the generic pulse ABI")
    plan, seating = _case()
    renderer = make_renderer()
    renderer.sdt_so = native_library
    actual = renderer._prepare_principled_pulses(plan, len(seating), seating)
    expected = _double_empty_bank(plan, seating)
    for actual_array, expected_array in zip(actual, expected):
        np.testing.assert_allclose(actual_array, expected_array,
                                   rtol=1.0e-9, atol=1.0e-15)


def test_prepare_pulses_allocates_only_compact_tables(monkeypatch):
    plan, seating = _case()
    renderer = make_renderer()
    calls = []

    class BatchSpy:
        def run(self, jobs):
            assert len(jobs) == 1 and jobs[0].kind == 0
            data = jobs[0].data.prepare_pulses
            events = np.ctypeslib.as_array(
                data.events, shape=(data.n_events, 6))
            pulses = np.ctypeslib.as_array(
                data.out_pulses, shape=(data.n_events, data.pulse_stride))
            derivatives = np.ctypeslib.as_array(
                data.out_derivatives, shape=(data.n_events, data.pulse_stride))
            calls.append((events, data.n_events, jobs[0].sample_rate,
                          pulses, derivatives, data.pulse_stride,
                          data.n_samples))
            pulses[:] = 2.0
            derivatives[:] = 3.0
            return [0]

    renderer.native_batch = BatchSpy()
    allocations = []
    zeros = np.zeros

    def tracked_zeros(shape, *args, **kwargs):
        allocations.append(shape)
        return zeros(shape, *args, **kwargs)

    monkeypatch.setattr(pulse.np, "zeros", tracked_zeros)
    rows, pulses, derivatives = renderer._prepare_principled_pulses(
        plan, len(seating), seating)
    assert len(calls) == 1
    events, count, rate, out, dout, stride, n = calls[0]
    np.testing.assert_array_equal(events, rows)
    assert (count, rate, stride, n) == (len(rows), SR, pulses.shape[1],
                                        len(seating))
    assert np.shares_memory(out, pulses)
    assert np.shares_memory(dout, derivatives)
    assert out.shape == dout.shape == (len(rows), stride)
    assert np.all(pulses == 2.0) and np.all(derivatives == 3.0)
    assert allocations == [(len(rows), stride)]


def test_missing_native_batch_keeps_compact_allocation(monkeypatch):
    plan, seating = _case()
    renderer = make_renderer()
    renderer.native_batch = None
    zeros = np.zeros
    allocations = []

    def tracked_zeros(shape, *args, **kwargs):
        allocations.append(shape)
        return zeros(shape, *args, **kwargs)

    monkeypatch.setattr(pulse.np, "zeros", tracked_zeros)
    with pytest.raises(RuntimeError, match="native batch dispatcher"):
        renderer._prepare_principled_pulses(plan, len(seating), seating)
    assert allocations == [(len(plan.contacts),
                            max(renderer._contact_pulse_stride(contact)
                                for contact in plan.contacts))]


def test_prepare_pulses_preserves_solver_error():
    from sensetwin.sensors.audio.pbr_engine.render.native_batch import (
        NativeBatch,
    )

    plan, seating = _case()
    renderer = make_renderer()

    class Export:
        def __call__(self, jobs, count, options, statuses):
            statuses[0] = 17
            return 0

    renderer.native_batch = NativeBatch(SimpleNamespace(
        sdt_pbr_run_jobs=Export()))
    with pytest.raises(RuntimeError, match="failed with code 17"):
        renderer._prepare_principled_pulses(plan, len(seating), seating)


def test_forced_prepared_group_uses_none_unit_seating(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render import group, group_prepared

    renderer = make_renderer()
    obs = _authored_observation("group_impact")
    plan, impact = group.authored_group_plan(renderer, obs)
    seating = group._seating
    calls = []

    def tracked_seating(values, n):
        calls.append(n)
        return seating(values, n)

    monkeypatch.setattr(group, "_seating", tracked_seating)
    forced = group_prepared.prepare_group_render(
        renderer, plan, impact, obs.n_samples, seed=obs.seed,
        direct=False, forced=True)
    legacy = group_prepared.prepare_group_render(
        renderer, plan, impact, obs.n_samples, seed=obs.seed, direct=False)
    assert forced.seating is None
    assert group_prepared._unit_seating(forced)
    assert calls == [obs.n_samples]
    assert legacy.seating.shape == (obs.n_samples,)
    assert group_prepared._unit_seating(legacy)
    assert np.all(legacy.seating == 1.0)
    assert not legacy.seating.flags.writeable
    for array in (forced.rows, forced.pulses, forced.derivatives):
        assert not array.flags.writeable


def test_empty_forced_group_uses_none_unit_seating(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render import group, group_prepared

    renderer = make_renderer()
    obs = _authored_observation("group_impact")
    plan, impact = group.authored_group_plan(renderer, obs)

    def forbidden_seating(*args):
        raise AssertionError("forced preparation requested seating storage")

    monkeypatch.setattr(group, "_seating", forbidden_seating)
    prepared = group_prepared.prepare_group_render(
        renderer, replace(plan, events=()), impact, obs.n_samples,
        seed=obs.seed, direct=False, forced=True)
    assert prepared.seating is None
    assert prepared.pulses is None
