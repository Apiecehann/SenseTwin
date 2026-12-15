"""Teardown lifecycle regressions for contact snapshot staging."""
from __future__ import annotations

import gc
import math
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
import warp as wp

from sensetwin.sim.backends.newton_contact_snapshot import (
    LatestContactRecorder,
)

_DEVICES = ["cpu", pytest.param(
    "cuda:0", marks=pytest.mark.skipif(
        not wp.get_cuda_devices(), reason="CUDA device required"))]


def _array(values, dtype, device):
    return wp.array(np.asarray(values), dtype=dtype, device=device)


def _state(device):
    half = math.sqrt(0.5)
    poses = [[1, 2, 3, 0, 0, half, half], [10, 0, 0, 0, 0, 0, 1]]
    velocities = [[1, 2, 3, 0.1, 0.2, 0.3], [4, 5, 6, 0.4, 0.5, 0.6]]
    return SimpleNamespace(
        body_q=_array(poses, wp.transform, device),
        body_qd=_array(velocities, wp.spatial_vector, device),
    )


def _model(device):
    return SimpleNamespace(
        device=device, body_count=2,
        shape_label=("s0", "s1"), body_label=("A", "bench"),
        shape_body=_array([0, 1], wp.int32, device),
        shape_world=_array([0, 0], wp.int32, device),
        body_world=_array([2, 2], wp.int32, device),
    )


def _contacts(device):
    shapes = np.full((4, 2), -1, dtype=np.int32)
    shapes[0] = (0, 1)
    return SimpleNamespace(
        rigid_contact_count=_array([1], wp.int32, device),
        rigid_contact_max=4,
        rigid_contact_shape0=_array(shapes[:, 0], wp.int32, device),
        rigid_contact_shape1=_array(shapes[:, 1], wp.int32, device),
        rigid_contact_point0=_array([[1, 0, 0]] * 4, wp.vec3, device),
        rigid_contact_point1=_array([[2, 0, 0]] * 4, wp.vec3, device),
        rigid_contact_normal=_array([[0, 0, -1]] * 4, wp.vec3, device),
        force=_array([(1, 2, 3, 4, 5, 6)] * 4,
                     wp.spatial_vector, device),
    )


def _recorder(device):
    model = _model(device)
    manager = SimpleNamespace(
        model=model, _contacts=SimpleNamespace(rigid_contact_max=4),
        get_model=lambda: model, get_state_0=lambda: manager.state,
        state=_state(device),
    )
    deregistrations = []
    manager.register_callback = lambda *args, **kwargs: SimpleNamespace(
        deregister=lambda: deregistrations.append(True))
    recorder = LatestContactRecorder(
        manager, SimpleNamespace(PHYSICS_READY="ready"))
    recorder.bind_ready()
    return recorder, manager, deregistrations


def _assert_closed(recorder, manager, deregistrations):
    assert deregistrations == [True]
    assert manager.automatic_contact_recorder is None
    assert not recorder.ready
    assert recorder.solved is None
    assert recorder._acoustic_accumulator is None
    assert recorder._staging is None


@pytest.mark.parametrize("device_case", _DEVICES)
def test_close_is_idempotent_after_read(device_case):
    recorder, manager, deregistrations = _recorder(device_case)
    recorder.capture(_contacts(device_case), _state(device_case), 0.002)
    recorder.read(manager, 1.0, 0.02)
    recorder.close()
    recorder.close()
    _assert_closed(recorder, manager, deregistrations)


@pytest.mark.parametrize("device_case", _DEVICES)
def test_close_after_read_error_is_idempotent(device_case):
    recorder, manager, deregistrations = _recorder(device_case)
    contacts = _contacts(device_case)
    contacts.force = _array(
        [(math.nan, 2, 3, 4, 5, 6)] * 4,
        wp.spatial_vector, device_case)
    recorder.capture(contacts, _state(device_case), 0.002)
    with pytest.raises(ValueError, match="non-finite"):
        recorder.read(manager, 1.0, 0.02)
    recorder.close()
    recorder.close()
    _assert_closed(recorder, manager, deregistrations)


@pytest.mark.parametrize("device_case", _DEVICES)
def test_close_retries_after_acoustic_close_error(
        device_case, monkeypatch):
    recorder, manager, deregistrations = _recorder(device_case)
    original = recorder._close_acoustic
    calls = []

    def close_once():
        calls.append(True)
        if len(calls) == 1:
            raise RuntimeError("acoustic close failed")
        original()

    monkeypatch.setattr(recorder, "_close_acoustic", close_once)
    with pytest.raises(RuntimeError, match="acoustic close failed"):
        recorder.close()
    recorder.close()
    _assert_closed(recorder, manager, deregistrations)


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA device required")
def test_staging_retains_drain_streams_until_host_buffers_release():
    recorder, manager, _deregistrations = _recorder("cuda:0")
    recorder.capture(_contacts("cuda:0"), _state("cuda:0"), 0.002)
    contact_streams = [wp.Stream(device=recorder.device) for _ in range(2)]
    contact_refs = [weakref.ref(stream) for stream in contact_streams]
    for index in range(len(contact_streams)):
        with wp.ScopedStream(contact_streams[index]):
            recorder.read(manager, 1.0, 0.02)
    pair_stream = wp.Stream(device=recorder.device)
    pair_ref = weakref.ref(pair_stream)
    with wp.ScopedStream(pair_stream):
        recorder.read_acoustic_summary(0.02)
    del contact_streams, pair_stream
    gc.collect()
    refs = (*contact_refs, pair_ref)
    try:
        assert all(ref() is not None for ref in refs)
    finally:
        recorder.close()
    gc.collect()
    assert all(ref() is None for ref in refs)
