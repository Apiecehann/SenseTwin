"""Fixed port transmission, signed work and selected sample motion."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.point_binding import Column
from sensetwin.sensors.audio.pbr_engine.physics.prefix_balance import advance
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.native_port import measure_port
from sensetwin.sensors.audio.pbr_engine.render.point_trial import fixed_step
from sensetwin.sensors.audio.pbr_engine.render.shared_work import Drive
from test_native_parity import native_lib
from test_pair_prefix import _continuous_binding
from test_point_trial import scene
from test_shared_bridge import A, B, BANK, LEFT, MOVING, N, RIGHT, ZERO, run


ONE = np.ones_like(ZERO)


def test_full_motion_and_silent_decay(native_lib):
    banks = {LEFT: BANK, RIGHT: replace(BANK, initial=MOVING)}
    drives = {LEFT: {A: Drive(ONE, 2 * ONE)}}
    full = run(native_lib, banks, drives)
    result = measure_port(NativeBatch(native_lib), banks, drives, N, {})
    assert result.banks == full.banks
    for key in banks:
        np.testing.assert_array_equal(result.terminal[key], full.terminal[key])
    omega = 2 * np.pi * BANK.modes[:, 0]
    expected = 3j / BANK.modes[:, 2] / omega
    np.testing.assert_allclose(result.motion[LEFT][:, 0], expected)
    np.testing.assert_array_equal(result.motion[RIGHT][:, 0].real, MOVING[1])


def test_local_maximum_and_unrelated_bank(native_lib):
    banks = {LEFT: BANK, RIGHT: BANK}
    drives = {LEFT: {A: Drive(ONE, ZERO)}, RIGHT: {B: Drive(ZERO, ONE)}}
    full = run(native_lib, banks, drives)
    cap = dict(dict(full.banks)[LEFT].sources)[A].normal_j / 4
    limited = measure_port(NativeBatch(native_lib), banks, drives, N,
                           {A: (cap, 0., cap) * 2})
    assert limited.transmission[B] == (1., 1.)
    assert limited.transmission[A][0] == pytest.approx(.5, abs=1.e-9)
    assert dict(dict(limited.banks)[LEFT].sources)[A].normal_j <= cap
    assert dict(limited.banks)[RIGHT] == dict(full.banks)[RIGHT]
    np.testing.assert_array_equal(drives[LEFT][A].normal, ONE)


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


@pytest.mark.parametrize("speed", [0., 1.e-10])
def test_sealed_loading_uses_current_budget(native_lib, scene, speed):
    binding = _sealed(_continuous_binding(speed))
    before = binding.contact_points()["force_on_body0_world_n"].copy()
    batch = NativeBatch(native_lib)
    args = binding.original_rows, {0: scene}
    first = fixed_step(batch, binding, 0, *args, previous=None)
    last = fixed_step(batch, binding, 1, *args, previous=first)
    pair, = last.measurement.transmission.values()
    assert 0. <= pair[0] < 1.
    assert last.state.unallocated >= first.state.unallocated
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
                     {LEFT: {A: Drive(ONE, ZERO)}}, N, {})


def test_interleaved_pair_order(native_lib):
    third = A[0], (31, 33)
    banks = {LEFT: BANK, RIGHT: BANK}
    common = Drive(ONE * 1.e16, ONE)
    drives = {LEFT: {A: Drive(ONE, ONE), third: common},
              RIGHT: {B: Drive(-ONE * 1.e16, ONE * 2), third: common}}
    full = run(native_lib, banks, drives)
    result = measure_port(NativeBatch(native_lib), banks, drives, N, {},
                          order=(A, B, third))
    np.testing.assert_array_equal(result.terminal[RIGHT],
                                  full.terminal[RIGHT])
