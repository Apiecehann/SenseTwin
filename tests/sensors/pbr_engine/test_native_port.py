"""Held load projection, signed work and selected sample motion."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.point_binding import (
    Column, CoupledSolve,
)
from sensetwin.sensors.audio.pbr_engine.physics.prefix_balance import (
    Contact, advance,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.native_port import measure_port
from sensetwin.sensors.audio.pbr_engine.render.point_trial import fixed_step
from sensetwin.sensors.audio.pbr_engine.render.shared_work import Drive
from test_native_parity import native_lib
from test_point_trial import _bind, _data, _row, scene
from test_shared_bridge import A, B, BANK, LEFT, MOVING, N, RIGHT, ZERO, run


ONE = np.ones_like(ZERO)


def test_full_motion_and_silent_decay(native_lib):
    banks = {LEFT: BANK, RIGHT: replace(BANK, initial=MOVING)}
    drives = {LEFT: {A: Drive(ONE, 2 * ONE)}}
    full = run(native_lib, banks, drives)
    result = measure_port(NativeBatch(native_lib), banks, drives, N)
    assert result.banks == full.banks
    for key in banks:
        np.testing.assert_array_equal(result.terminal[key], full.terminal[key])
    omega = 2 * np.pi * BANK.modes[:, 0]
    expected = 3j / BANK.modes[:, 2] / omega
    np.testing.assert_allclose(result.motion[LEFT][:, 0], expected)
    np.testing.assert_array_equal(result.motion[RIGHT][:, 0].real, MOVING[1])


def _continuous_binding(second_speed=-.1):
    data = _data()
    data["point_count"][:] = 1
    data["shape1"][:] = 1
    data["force_on_body0_world_n"][:] = [0., 0., -1.]
    for key in ("relative_velocity_m_s", "post_relative_velocity_m_s"):
        data[key][1] = [0., 0., second_speed]
    row = replace(_row(), power_w=0., shape_pairs=((0, 1),),
                  end_s=data["substep_time_s"][-1])
    binding = _bind(data, (row,))
    steps = []
    for t in binding.clock:
        key = t.points[0].interaction
        claim = CoupledSolve(5, 24, t.substep_index, t.start_s, t.end_s,
                             key, t.points, "verified")
        steps.append(replace(t, coupled_solves=(claim,)))
    return replace(binding, clock=tuple(steps))


def _sealed(binding):
    stamp = bytes(range(32))
    column = Column("solve_checksum", "uint8", (32,), stamp)
    clock = []
    for step in binding.clock:
        solve, = step.coupled_solves
        claim = replace(solve, solve_id="capture:" + stamp.hex())
        clock.append(replace(step, coupled_solves=(claim,)))
    return replace(binding, columns=(*binding.columns, column),
                   clock=tuple(clock))


@pytest.mark.parametrize("speed", [0., 1.e-10, -.1])
def test_sealed_loading_preserves_original_force(native_lib, scene, speed):
    binding = _sealed(_continuous_binding(speed))
    assert binding.clock[0].points[0].status == "zero_power"
    before = binding.contact_points()["force_on_body0_world_n"].copy()
    batch = NativeBatch(native_lib)
    args = binding.original_rows, {0: scene}
    first = fixed_step(batch, binding, 0, *args, previous=None)
    last = fixed_step(batch, binding, 1, *args, previous=first)
    assert not last.residuals(binding)
    for key, events in last.drives.items():
        for event, loads in events.items():
            np.testing.assert_array_equal(loads, first.drives[key][event])
            assert np.any(loads.normal)
    assert advance(first.state, binding, last.trial) == last.state
    after = binding.contact_points()["force_on_body0_world_n"]
    np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("field", ["sources", "partition"])
def test_malformed_descriptor_rejected(native_lib, field):
    class Broken(NativeBatch):
        def run(self, jobs):
            job, = jobs
            desc = job.data.port_work
            if field == "sources":
                desc.n_sources = 1
            else:
                desc.sizes[0] += 1
            super().run(jobs)

    with pytest.raises(ValueError):
        measure_port(Broken(native_lib), {LEFT: BANK},
                     {LEFT: {A: Drive(ONE, ZERO)}}, N)


def test_interleaved_pair_order(native_lib):
    third = A[0], (31, 33)
    banks = {LEFT: BANK, RIGHT: BANK}
    common = Drive(ONE * 1.e16, ONE)
    drives = {LEFT: {A: Drive(ONE, ONE), third: common},
              RIGHT: {B: Drive(-ONE * 1.e16, ONE * 2), third: common}}
    full = run(native_lib, banks, drives)
    result = measure_port(NativeBatch(native_lib), banks, drives, N,
                          order=(A, B, third))
    np.testing.assert_array_equal(result.terminal[RIGHT],
                                  full.terminal[RIGHT])


def test_opposing_external_loads_exchange_energy_from_rest(native_lib):
    banks = {LEFT: BANK}
    drives = {LEFT: {A: Drive(2 * ONE, ZERO), B: Drive(-ONE, ZERO)}}
    result = measure_port(NativeBatch(native_lib), banks, drives, N)
    assert result.banks == run(native_lib, banks, drives).banks
    sources = dict(dict(result.banks)[LEFT].sources)
    assert sources[B].normal_j < 0
    assert sources[A].normal_j == -2 * sources[B].normal_j


def test_external_source_cannot_replace_internal_claim(native_lib, scene):
    binding = _continuous_binding()
    step = fixed_step(NativeBatch(native_lib), binding, 0,
                      binding.original_rows, {0: scene}, previous=None)
    key = binding.clock[0].points[0].interaction
    invalid = replace(step.trial, contacts=((key, Contact(1.)),))
    with pytest.raises(ValueError, match="internal claims"):
        advance(step.opening, binding, invalid)


@pytest.mark.parametrize("row", [2, 3])
def test_decreasing_losses_rejected(native_lib, row):
    class Corrupt(NativeBatch):
        def run(self, jobs):
            super().run(jobs)
            job, = jobs
            job.data.port_work.prefixes[row * N] = 1.

    with pytest.raises(ValueError, match="decreasing"):
        measure_port(Corrupt(native_lib), {LEFT: BANK}, {}, N)
