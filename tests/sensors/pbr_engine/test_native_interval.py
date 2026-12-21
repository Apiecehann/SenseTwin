"""Causal native observations, including moving readout and silent spans."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_point_scene import (
    render_measured_interval,
)
from sensetwin.sensors.audio.automatic_contact_point_stream import (
    render_point_interval,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import (
    NativeBatch, PbrJobKind,
)
from sensetwin.sensors.audio.pbr_engine.render.native_interval import (
    measure_interval,
)
from sensetwin.sensors.audio.pbr_engine.render.point_interval import (
    advance_interval,
)
from sensetwin.sensors.audio.pbr_engine.render.point_trial import fixed_step
from sensetwin.sensors.audio.pbr_engine.render.shared_work import Drive
from test_measured_point_scene import _record
from test_native_parity import native_lib
from test_point_recovery import _batch, _render
from test_point_scene import observations
from test_point_stream import _observation
from test_point_trial import _data, scene
from test_shared_bridge import A, B, BANK, LEFT, MOVING, RIGHT, run


def _counting(lib):
    batch = NativeBatch(lib)
    dispatch = batch._run_jobs
    calls = []

    def trace(items, count, options, statuses):
        assert all(job.kind == PbrJobKind.PORT_INTERVAL for job in items)
        calls.append([job.data.port_interval.n_steps for job in items])
        return dispatch(items, count, options, statuses)

    batch._run_jobs = trace
    return batch, calls


def _compare_steps(lib, actual):
    previous = None
    batch = NativeBatch(lib)
    for item in actual:
        mapped = item.normals
        binding = mapped.binding
        index = item.verified.trial.substep_index
        step = fixed_step(batch, binding, index, binding.original_rows,
                          mapped.scenes, previous=previous, normals=mapped)
        _same(item.verified, step)
        for key, wave in step.audio.items():
            np.testing.assert_allclose(item.verified.audio[key], wave,
                                       atol=1.e-13, rtol=1.e-12)
        previous = step


def _same(a, b):
    assert a.span == b.span
    assert a.state == b.state
    assert a.trial == b.trial
    for key, state in b.measurement.terminal.items():
        np.testing.assert_array_equal(state, a.measurement.terminal[key])
        np.testing.assert_array_equal(b.measurement.motion[key],
                                      a.measurement.motion[key])
    for key, wave in b.pressure.items():
        np.testing.assert_allclose(wave, a.pressure[key], atol=1.e-13,
                                   rtol=1.e-12)


@pytest.mark.parametrize("loaded", [0, 150])
def test_two_hundred_steps_one_call(native_lib, scene, loaded):
    batch, calls = _counting(native_lib)
    rows = tuple(_batch(i, i * 8, 8, "valid" if i < loaded else "quiet")
                 for i in range(200))
    result = _render(batch, scene, rows, reconstruct=lambda n, i, w: w)
    assert calls == [[200]]
    assert len(result) == 200
    assert result[-1].verified.span.stop == 1600
    _compare_steps(native_lib, result)


def _flat(member):
    element, = member.spec.elements
    ports = tuple(replace(p, radius_m=None) for p in element.ports)
    spec = replace(member.spec, elements=(replace(element, ports=ports),))
    return replace(member, spec=spec)


def test_moving_two_banks_share_dispatch(native_lib, observations):
    batch, calls = _counting(native_lib)
    first, second = map(_record, observations)
    both = first.point_bindings + second.point_bindings
    members = tuple(map(_flat, first.group_objects))
    obs = replace(first, point_bindings=both, group_objects=members)
    result = render_measured_interval(batch, obs, observation_start_s=0.,
                                      reconstruct=lambda n, i, w: w)
    assert calls == [[24, 24]]
    _compare_steps(native_lib, result)


def _sources(n):
    z = np.zeros((len(BANK.modes), n))
    f = np.linspace(-.5, .5, n) + z
    return {LEFT: {A: Drive(z, f), B: Drive(-.25 * f, z)}}


def test_changing_lengths_and_channels(native_lib):
    lengths = (9, 1, 16, 5)
    drives = [_sources(n) for n in lengths]
    drives[1] = {}
    del drives[-1][LEFT][A]
    banks = {LEFT: BANK, RIGHT: replace(BANK, initial=MOVING)}
    batch, calls = _counting(native_lib)
    measured = measure_interval(batch, banks, drives, lengths)
    assert calls == [[4, 4]]
    for row, n, d in zip(measured, lengths, drives, strict=True):
        expected = run(native_lib, banks, d, n=n)
        assert row.banks == expected.banks
        _same_states(row, expected)
        banks = {k: replace(b, initial=row.terminal[k])
                 for k, b in banks.items()}


def _same_states(row, expected):
    for key, state in expected.terminal.items():
        np.testing.assert_array_equal(row.terminal[key], state)


def test_reconstruction_applied_once(native_lib, observations):
    batch = NativeBatch(native_lib)
    obs = _record(observations[0])
    calls = []

    def reconstruct(normals, index, loads):
        calls.append((normals.binding.sample_index, index))
        weights = np.tile([.5, 1.5, 1.5, .5], 20)
        return {k: w * weights for k, w in loads.items()}

    baseline = render_measured_interval(batch, obs, observation_start_s=0.)
    result = render_measured_interval(batch, obs, observation_start_s=0.,
                                      reconstruct=reconstruct)
    assert calls == [(c, i) for c in range(2) for i in range(6)]
    for a, b in zip(baseline, result, strict=True):
        _same_impulse(a.verified, b.verified)
    assert baseline[-1].verified.state != result[-1].verified.state


def _same_impulse(a, b):
    for key, sources in a.drives.items():
        for event, drive in sources.items():
            ref = np.asarray(drive).sum(axis=-1)
            actual = np.asarray(b.drives[key][event]).sum(axis=-1)
            np.testing.assert_allclose(ref, actual, atol=1.e-14)


def test_bad_partition_rejects_every_bank(native_lib):
    batch = NativeBatch(native_lib)
    dispatch = batch._run_jobs
    outputs = []

    def corrupt(jobs, count, options, statuses):
        jobs[1].data.port_interval.lengths[1] = 0
        for job in jobs:
            output = job.data.port_interval.terminal
            output[0] = 42.
        status = dispatch(jobs, count, options, statuses)
        outputs.extend(j.data.port_interval.terminal[0] for j in jobs)
        return status

    batch._run_jobs = corrupt
    with pytest.raises(ValueError, match="rejected"):
        measure_interval(batch, {LEFT: BANK, RIGHT: BANK}, [{}, {}], [4, 3])
    assert outputs == [42., 42.]


def test_no_microphone_preserves_diagnostic_clock(native_lib, scene):
    batch, calls = _counting(native_lib)
    obs = _observation(scene, _data())
    result = render_point_interval(batch, obs, {0: scene})
    assert calls == [[2]]
    _compare_steps(native_lib, result)


def test_reconstruction_cannot_extend_prediction(native_lib, scene):
    batch = NativeBatch(native_lib)
    rows = (_batch(0, 0, 8, "valid"), _batch(1, 8, 56, "fault"))
    start, gap = _render(batch, scene, rows)
    items = [(gap.normals, 0)]

    def corrupt(normals, index, loads):
        loads[-1][:, -1] = 42.
        return loads

    with pytest.raises(ValueError, match="changed predicted load"):
        advance_interval(batch, items, start.verified, corrupt)
    retry, = advance_interval(batch, items, start.verified)
    _same(retry, gap.verified)
