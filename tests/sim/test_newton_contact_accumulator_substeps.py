"""Synthetic contracts for opt-in device pair-substep force capture."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from sensetwin.sim.backends import newton_contact_accumulator as module
from sensetwin.sim.backends.newton_contact_accumulator import (
    PairAcousticAccumulator,
)


def _array(values, dtype, device="cpu"):
    return wp.array(np.asarray(values), dtype=dtype, device=device)


def _state(device="cpu"):
    return SimpleNamespace(
        body_q=_array([[0, 0, 0, 1, 0, 0, 0]] * 4, wp.transform, device),
        body_qd=_array([[0] * 6] * 4, wp.spatial_vector, device),
    )


def _contacts(pairs=((0, 1),), forces=None, device="cpu"):
    size = max(4, len(pairs))
    shapes = np.full((size, 2), -1, dtype=np.int32)
    shapes[:len(pairs)] = pairs
    values = np.zeros((size, 6), dtype=np.float32)
    forces = forces or [(1, 2, 10, 0, 0, 0)] * len(pairs)
    values[:len(pairs)] = forces
    vectors = np.zeros((size, 3), dtype=np.float32)
    vectors[:, 2] = -1
    return SimpleNamespace(
        rigid_contact_max=size,
        rigid_contact_count=_array([len(pairs)], wp.int32, device),
        rigid_contact_shape0=_array(shapes[:, 0], wp.int32, device),
        rigid_contact_shape1=_array(shapes[:, 1], wp.int32, device),
        rigid_contact_point0=_array(vectors, wp.vec3, device),
        rigid_contact_point1=_array(vectors, wp.vec3, device),
        rigid_contact_normal=_array(vectors, wp.vec3, device),
        force=_array(values, wp.spatial_vector, device),
    )


def _accumulator(capacity=8, ring=16, device="cpu"):
    result = PairAcousticAccumulator(
        device, capacity, capture_substeps=True, substep_force_capacity=ring)
    result.bind(SimpleNamespace(
        shape_body=_array([0, 1, 2, 3], wp.int32, device),
        shape_world=_array([7] * 4, wp.int32, device)))
    return result


def test_multiple_pairs_and_substeps_preserve_independent_impulses():
    accumulator = _accumulator()
    accumulator.seek(10.125, 3)
    accumulator.capture(_contacts(), _state(), 0, 0.01, state_post=_state())
    accumulator.capture(
        _contacts(((2, 3),)), _state(), 1, 0.01, state_post=_state())
    drain = accumulator.read_summary()
    forces = drain.substep_forces
    assert not forces.overflowed and len(forces) == 2
    arrays = forces.arrays
    assert arrays["world"].tolist() == [7, 7]
    assert arrays["shape0"].tolist() == [0, 2]
    assert arrays["sample_index"].tolist() == [3, 3]
    assert arrays["substep_index"].tolist() == [0, 1]
    assert arrays["sequence"].tolist() == [2, 2]
    assert arrays["substep_time_s"].tolist() == [10.135, 10.145]
    assert arrays["body0"].tolist() == [0, 2]
    assert arrays["normal_impulse_ns"] == pytest.approx([0.1, 0.1])
    np.testing.assert_allclose(
        arrays["tangential_impulse_ns"], [[0.01, 0.02, 0]] * 2)
    accumulator.close()


def test_sparse_substep_clock_uses_exact_indices():
    accumulator = _accumulator()
    accumulator.seek(2.0, 0)
    accumulator.capture(_contacts(), _state(), 4, 0.01, state_post=_state())
    accumulator.capture(_contacts(), _state(), 9, 0.01, state_post=_state())
    arrays = accumulator.read_summary().substep_forces.arrays
    assert arrays["substep_index"].tolist() == [4, 9]
    assert arrays["sequence"].tolist() == [10, 10]
    assert arrays["substep_time_s"] == pytest.approx([2.05, 2.10])
    accumulator.close()


@pytest.mark.parametrize("restart", ["drain", "reset"])
def test_substep_drain_and_reset_do_not_mix_sample_clocks(restart):
    accumulator = _accumulator()
    accumulator.seek(1.0, 0)
    accumulator.capture(_contacts(), _state(), 0, 0.01, state_post=_state())
    if restart == "drain":
        first = accumulator.read_summary().substep_forces.arrays
    else:
        accumulator.reset()
    accumulator.seek(5.0, 8)
    accumulator.capture(_contacts(), _state(), 0, 0.01, state_post=_state())
    arrays = accumulator.read_summary().substep_forces.arrays
    assert len(arrays["sequence"]) == 1
    assert arrays["sample_index"].tolist() == [8]
    assert arrays["substep_time_s"].tolist() == [5.01]
    if restart == "drain":
        assert first["sample_index"].tolist() == [0]
    accumulator.close()


def test_substep_overflow_is_explicit_and_not_silently_truncated():
    accumulator = _accumulator(ring=1)
    accumulator.capture(
        _contacts(((0, 1), (2, 3))), _state(), 0, 0.01, state_post=_state())
    drain = accumulator.read_summary()
    assert drain.substep_forces.overflowed
    assert accumulator.read_summary().substep_forces.arrays["sequence"].size == 0
    accumulator.close()


def test_many_control_drains_keep_global_capture_sequence():
    accumulator = _accumulator()
    contacts = _contacts(((0, 1), (2, 3)))
    observed = []
    for sample in range(6):
        accumulator.seek(sample * 0.03, sample)
        for substep in range(3):
            accumulator.capture(
                contacts, _state(), substep, 0.01, state_post=_state())
        drain = accumulator.read_summary()
        forces = drain.substep_forces
        arrays = forces.arrays
        expected = 3
        assert drain.last_sequence == expected
        assert forces.first_sequence == expected
        assert forces.last_sequence == expected
        assert arrays["sequence"].tolist() == [expected] * 6
        assert arrays["sample_index"].tolist() == [sample] * 6
        assert arrays["substep_index"].tolist() == [0, 0, 1, 1, 2, 2]
        observed.append((sample, arrays["substep_time_s"].min(),
                         arrays["substep_time_s"].max()))
    assert observed[0][1:] == pytest.approx((0.01, 0.03))
    assert observed[-1][1:] == pytest.approx((0.16, 0.18))
    accumulator.close()


def test_disabled_substep_capture_adds_no_host_copy():
    accumulator = PairAcousticAccumulator("cpu", 4, capture_substeps=False)
    accumulator.bind(SimpleNamespace(
        shape_body=_array([0, 1, 2, 3], wp.int32),
        shape_world=_array([7] * 4, wp.int32)))

    def forbidden(_array):
        raise AssertionError("capture synchronized to the host")

    original = module._cpu
    module._cpu = forbidden
    try:
        accumulator.capture(
            _contacts(), _state(), 0, 0.01, state_post=_state())
    finally:
        module._cpu = original
    assert accumulator.read_summary().substep_forces is None
    accumulator.close()


@pytest.mark.skipif(
    not any(device.is_cuda for device in wp.get_devices()),
    reason="CUDA device unavailable")
def test_cuda_substep_capture_uses_single_staging_drain():
    accumulator = _accumulator(device="cuda:0")
    accumulator.seek(0.5, 2)
    accumulator.capture(
        _contacts(device="cuda:0"), _state("cuda:0"), 0, 0.01,
        state_post=_state("cuda:0"))
    arrays = accumulator.read_summary().substep_forces.arrays
    assert arrays["substep_time_s"].tolist() == [0.51]
    assert arrays["normal_impulse_ns"] == pytest.approx([0.1])
    accumulator.close()


@pytest.mark.skipif(
    not any(device.is_cuda for device in wp.get_devices()),
    reason="CUDA device unavailable")
def test_cuda_graph_replay_advances_device_substep_clock():
    accumulator = _accumulator(device="cuda:0")
    stream = wp.Stream(device=accumulator.device)
    contacts = _contacts(device="cuda:0")
    state = _state("cuda:0")
    with wp.ScopedStream(stream):
        accumulator.seek(0.5, 2)
        wp.capture_begin(
            device=accumulator.device, stream=stream,
            force_module_load=False)
        accumulator.capture(contacts, state, None, 0.01, state_post=state)
        graph = wp.capture_end(device=accumulator.device, stream=stream)
        wp.capture_launch(graph, stream=stream)
        wp.capture_launch(graph, stream=stream)
        first = accumulator.read_summary().substep_forces.arrays
        assert first["substep_index"].tolist() == [0, 1]
        assert first["sequence"].tolist() == [2, 2]
        assert first["sample_index"].tolist() == [2, 2]
        np.testing.assert_allclose(first["substep_time_s"], [0.51, 0.52])
        accumulator.seek(1.0, 9)
        wp.capture_launch(graph, stream=stream)
        arrays = accumulator.read_summary().substep_forces.arrays
        assert arrays["substep_index"].tolist() == [0]
        assert arrays["sequence"].tolist() == [1]
        assert arrays["sample_index"].tolist() == [9]
        np.testing.assert_allclose(arrays["substep_time_s"], [1.01])
    accumulator.close()
