"""Synthetic CPU contracts for device-side acoustic pair accumulation."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from sensetwin.sim.backends import newton_contact_accumulator as module
from sensetwin.sim.backends.newton_contact_accumulator import (
    PairAcousticAccumulator,
)


def _array(values, dtype):
    return wp.array(np.asarray(values), dtype=dtype, device="cpu")


def _model(shape_body=(0, 1, 2, 3), shape_world=(7, 7, 7, 7)):
    return SimpleNamespace(
        shape_body=_array(shape_body, wp.int32),
        shape_world=_array(shape_world, wp.int32),
    )


def _state(linear=(0, 0, 0), angular=(0, 0, 0), positions=None):
    positions = positions or [(0, 0, 0)] * 4
    poses = [[*point, 1, 0, 0, 0] for point in positions]
    velocities = [[*linear, *angular]] + [[0] * 6 for _ in range(3)]
    return SimpleNamespace(
        body_q=_array(poses, wp.transform),
        body_qd=_array(velocities, wp.spatial_vector),
    )


def _contacts(shapes, forces, normals=None, points0=None, points1=None):
    count = len(shapes)
    size = max(4, count)
    normals = normals or [(0, 0, -1)] * count
    points0 = points0 or [(0, 0, 0)] * count
    points1 = points1 or [(0, 0, 0)] * count
    shape_rows = np.full((size, 2), -1, dtype=np.int32)
    force_rows = np.zeros((size, 6), dtype=np.float32)
    if count:
        shape_rows[:count] = shapes
        force_rows[:count] = forces

    def vectors(values):
        rows = np.zeros((size, 3), dtype=np.float32)
        if count:
            rows[:count] = values
        return _array(rows, wp.vec3)

    return SimpleNamespace(
        rigid_contact_max=size,
        rigid_contact_count=_array([count], wp.int32),
        rigid_contact_shape0=_array(shape_rows[:, 0], wp.int32),
        rigid_contact_shape1=_array(shape_rows[:, 1], wp.int32),
        rigid_contact_point0=vectors(points0),
        rigid_contact_point1=vectors(points1),
        rigid_contact_normal=vectors(normals),
        force=_array(force_rows, wp.spatial_vector),
    )


def _pair(shape0=0, shape1=1, force=(0, 0, 10)):
    return _contacts([(shape0, shape1)], [[*force, 0, 0, 0]])


def _accumulator(capacity=4):
    accumulator = PairAcousticAccumulator("cpu", capacity)
    accumulator.bind(_model())
    return accumulator


def test_manifold_rows_sum_once_with_canonical_reversed_endpoints():
    accumulator = _accumulator()
    contacts = _contacts(
        [(1, 0), (0, 1)],
        [(-3, 4, -10, 0, 0, 0), (1, 2, -10, 0, 0, 0)],
        normals=[(0, 0, 1), (0, 0, -1)],
        points0=[(0, 0, 0), (5, 0, 0)],
        points1=[(2, 0, 0), (0, 0, 0)],
    )
    state = _state(positions=[(1, 0, 0), (0, 0, 0)])
    accumulator.capture(contacts, state, 0, 0.1)
    drain = accumulator.read_summary()
    assert len(drain.summaries) == 1
    summary = drain.summaries[0]
    assert (summary.world, summary.shape0, summary.shape1) == (7, 0, 1)
    assert summary.substep_count == summary.occupied_substeps == 1
    assert summary.normal_impulse_ns == pytest.approx(1.0)
    assert summary.tangential_impulse_ns == pytest.approx((0.4, -0.2, 0))
    assert summary.first_midpoint_world_m == pytest.approx((1.5, 0, 0))
    assert summary.first_normal_a_to_b == pytest.approx((0, 0, -1))
    assert (drain.first_sequence, drain.last_sequence) == (1, 1)


def test_empty_substeps_count_leading_internal_and_trailing_absence():
    accumulator = _accumulator()
    state = _state()
    accumulator.capture(_pair(), state, 0, 0.1)
    accumulator.capture(_pair(2, 3), state, 1, 0.1)
    accumulator.capture(_pair(), state, 2, 0.1)
    accumulator.capture(_contacts([], []), state, 3, 0.1)
    accumulator.capture(_contacts([], []), state, 4, 0.1)
    drain = accumulator.read_summary(time_s=0.5)
    summaries = {item.shape0: item for item in drain.summaries}
    assert drain.substep_count == 5 and drain.time_s == 0.5
    assert summaries[0].occupied_substeps == 2
    assert summaries[0].first_occupied_substep == 0
    assert summaries[0].last_occupied_substep == 2
    assert summaries[0].longest_absent_substeps == 2
    assert summaries[2].first_occupied_substep == 1
    assert summaries[2].last_occupied_substep == 1
    assert summaries[2].longest_absent_substeps == 3


def test_leading_absence_without_trailing_gap():
    accumulator = _accumulator()
    state = _state()
    accumulator.capture(_contacts([], []), state, 0, 0.1)
    accumulator.capture(_contacts([], []), state, 1, 0.1)
    accumulator.capture(_pair(), state, 2, 0.1)
    accumulator.capture(_pair(), state, 3, 0.1)
    summary = accumulator.read_summary().summaries[0]
    assert summary.first_occupied_substep == 2
    assert summary.last_occupied_substep == 3
    assert summary.longest_absent_substeps == 2
    accumulator.close()


def test_sparse_indices_define_absence_horizon_and_duration():
    accumulator = _accumulator()
    state = _state()
    accumulator.capture(_pair(), state, 2, 0.1)
    accumulator.capture(_pair(2, 3), state, 3, 0.1)
    accumulator.capture(_pair(), state, 6, 0.1)
    drain = accumulator.read_summary()
    summaries = {item.shape0: item for item in drain.summaries}
    assert drain.substep_count == 7 and drain.duration_s == pytest.approx(0.7)
    assert (drain.first_sequence, drain.last_sequence) == (1, 7)
    assert summaries[0].substep_count == 7
    assert summaries[0].occupied_substeps == 2
    assert summaries[0].first_occupied_substep == 2
    assert summaries[0].last_occupied_substep == 6
    assert summaries[0].longest_absent_substeps == 2
    assert summaries[2].first_occupied_substep == 3
    assert summaries[2].last_occupied_substep == 3
    assert summaries[2].longest_absent_substeps == 3
    assert summaries[0].normal_impulse_ns == pytest.approx(2.0)
    accumulator.close()


@pytest.mark.parametrize("restart", ["drain", "reset"])
def test_substep_indices_restart_after_drain_or_reset(restart):
    accumulator = _accumulator()
    state = _state()
    accumulator.capture(_pair(), state, 4, 0.1)
    if restart == "drain":
        assert accumulator.read_summary().substep_count == 5
    else:
        accumulator.reset()
    accumulator.capture(_pair(), state, 0, 0.1)
    drain = accumulator.read_summary()
    assert drain.substep_count == 1 and drain.duration_s == pytest.approx(0.1)
    assert (drain.first_sequence, drain.last_sequence) == (1, 1)
    assert drain.summaries[0].first_occupied_substep == 0
    assert drain.summaries[0].last_occupied_substep == 0
    accumulator.close()


def test_capture_rejects_duplicate_or_regressed_indices():
    accumulator = _accumulator()
    state = _state()
    accumulator.capture(_pair(), state, 2, 0.1)
    for index in (2, 1, 0):
        with pytest.raises(ValueError, match="strictly increase"):
            accumulator.capture(_pair(), state, index, 0.1)
    drain = accumulator.read_summary()
    assert drain.substep_count == 3 and drain.last_sequence == 3
    assert drain.summaries[0].normal_impulse_ns == pytest.approx(1.0)
    accumulator.close()


def test_rotational_contact_velocity_drives_slip_work_and_closing_speed():
    accumulator = _accumulator()
    state = _state(
        linear=(0, 0, 3), angular=(0, 0, 2),
        positions=[(0, 0, 0), (0, 0, 0)],
    )
    contacts = _contacts(
        [(0, 1)], [(0, -4, 10, 0, 0, 0)],
        points0=[(1, 0, 0)], points1=[(1, 0, 0)],
    )
    accumulator.capture(contacts, state, 0, 0.5)
    summary = accumulator.read_summary().summaries[0]
    assert summary.normal_impulse_ns == pytest.approx(5.0)
    assert summary.tangential_impulse_ns == pytest.approx((0, -2, 0))
    assert summary.friction_work_j == pytest.approx(4.0)
    assert summary.slip_distance_m == pytest.approx(1.0)
    assert summary.first_closing_speed_m_s == pytest.approx(3.0)
    assert summary.first_midpoint_world_m == pytest.approx((1, 0, 0))


def test_overflow_is_explicit_and_destructive_drain_resets():
    accumulator = _accumulator(capacity=1)
    contacts = _contacts(
        [(0, 1), (2, 3)],
        [(0, 0, 10, 0, 0, 0), (0, 0, 10, 0, 0, 0)],
    )
    accumulator.capture(contacts, _state(), 0, 0.1)
    drain = accumulator.read_summary()
    assert drain.overflowed and drain.dropped_contact_rows == 1
    assert len(drain.summaries) == 1 and drain.substep_count == 1
    with pytest.raises(FrozenInstanceError):
        drain.overflowed = False
    empty = accumulator.read_summary()
    assert empty.summaries == () and empty.substep_count == 0
    assert not empty.overflowed and empty.dropped_contact_rows == 0
    assert (empty.first_sequence, empty.last_sequence) == (0, 0)
    accumulator.close()


def test_hash_collisions_and_self_pairs():
    accumulator = _accumulator(capacity=4)
    collision = _find_collision()
    assert collision is not None
    first, second = collision
    contacts = _contacts(
        [first[1:], second[1:], (0, 0)],
        [(0, 0, 10, 0, 0, 0)] * 3,
    )
    model = _model(shape_world=(first[0],) * 4)
    accumulator.close()
    accumulator = PairAcousticAccumulator("cpu", 4)
    accumulator.bind(model)
    accumulator.capture(contacts, _state(), 0, 0.1)
    drain = accumulator.read_summary()
    assert not drain.overflowed and drain.dropped_contact_rows == 0
    assert {(item.world, item.shape0, item.shape1)
            for item in drain.summaries} == {first, second}
    accumulator.close()


def test_capture_has_no_host_copy_and_reset_retains_allocations():
    accumulator = _accumulator()
    arrays = tuple(accumulator._arrays.values())

    def forbidden(_array):
        raise AssertionError("capture synchronized to the host")

    original = module._cpu
    module._cpu = forbidden
    try:
        accumulator.capture(_pair(), _state(), 3, 0.1)
    finally:
        module._cpu = original
    accumulator.reset()
    assert tuple(accumulator._arrays.values()) == arrays
    assert accumulator.read_summary().summaries == ()
    accumulator.close()


def _find_collision():
    for world in range(3):
        collision = _collision_for_world(world)
        if collision is not None:
            return collision
    return None


def _collision_for_world(world):
    keys = {}
    for shape0, shape1 in combinations(range(4), 2):
        key = (world, shape0, shape1)
        slot = _hash(*key) % 4
        if slot in keys:
            return keys[slot], key
        keys[slot] = key
    return None


def _hash(world, shape0, shape1):
    value = world * 73856093 ^ shape0 * 19349663 ^ shape1 * 83492791
    return value & 2147483647
