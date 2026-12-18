"""Pinned CUDA drain contracts and direct CPU fallback."""
from __future__ import annotations

from dataclasses import astuple
import gc
import math
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
import warp as wp

from sensetwin.sim.backends import newton_contact_snapshot as snapshot
from sensetwin.sim.backends import newton_contact_snapshot_kernels as kernels
from sensetwin.sim.backends.newton_contact_snapshot import (
    LatestContactRecorder,
)


@pytest.fixture(autouse=True)
def _close_recorders(monkeypatch):
    recorders = []
    original = LatestContactRecorder.__init__

    def init(recorder, *args, **kwargs):
        original(recorder, *args, **kwargs)
        recorders.append(recorder)

    monkeypatch.setattr(LatestContactRecorder, "__init__", init)
    yield
    for recorder in recorders:
        recorder.close()


def _array(values, dtype, device):
    return wp.array(np.asarray(values), dtype=dtype, device=device)


def _state(device, position=(1, 2, 3)):
    half = math.sqrt(0.5)
    rows = [[*position, 0, 0, half, half], [10, 0, 0, 0, 0, 0, 1]]
    qd = [[1, 2, 3, 0.1, 0.2, 0.3], [4, 5, 6, 0.4, 0.5, 0.6]]
    return SimpleNamespace(
        body_q=_array(rows, wp.transform, device),
        body_qd=_array(qd, wp.spatial_vector, device),
    )


def _model(device):
    return SimpleNamespace(
        device=device, body_count=2,
        shape_label=("s0", "s1"), body_label=("A", "bench"),
        shape_body=_array([0, 1], wp.int32, device),
        shape_world=_array([0, 0], wp.int32, device),
        body_world=_array([2, 2], wp.int32, device),
    )


def _contacts(device, count=2):
    shapes = np.full((4, 2), -1, dtype=np.int32)
    shapes[:count] = (0, 1)
    return SimpleNamespace(
        rigid_contact_count=_array([count], wp.int32, device),
        rigid_contact_max=4,
        rigid_contact_shape0=_array(shapes[:, 0], wp.int32, device),
        rigid_contact_shape1=_array(shapes[:, 1], wp.int32, device),
        rigid_contact_point0=_array([[1, 0, 0]] * 4, wp.vec3, device),
        rigid_contact_point1=_array([[2, 0, 0]] * 4, wp.vec3, device),
        rigid_contact_normal=_array([[0, 0, -1]] * 4, wp.vec3, device),
        force=_array([(1, 2, 3, 4, 5, 6)] * max(count, 1),
                     wp.spatial_vector, device),
    )


def _recorder(device):
    model = _model(device)
    manager = SimpleNamespace(
        model=model, _contacts=SimpleNamespace(rigid_contact_max=4),
        get_model=lambda: model, get_state_0=lambda: manager.state,
        state=_state(device, (100, 200, 300)),
    )
    manager.register_callback = lambda *args, **kwargs: SimpleNamespace(
        deregister=lambda: None)
    recorder = LatestContactRecorder(
        manager, SimpleNamespace(PHYSICS_READY="ready"))
    recorder.bind_ready()
    return recorder, manager


def _read(recorder, manager):
    return recorder.read(manager, 1.0, 0.02)


def _copy_spy(monkeypatch, staging, calls):
    original = staging._torch.Tensor.copy_

    def copy(tensor, source, *args, **kwargs):
        if tensor is staging.host_buffer:
            assert kwargs.get("non_blocking") is True
            # Avoid retaining the pinned buffer past its drain stream.
            calls.append(True)
        return original(tensor, source, *args, **kwargs)

    monkeypatch.setattr(staging._torch.Tensor, "copy_", copy)


def test_qd_preserved_and_summary_drain_restarts_substeps(monkeypatch):
    recorder, _manager = _recorder("cpu")
    state = _state("cpu")
    recorder.preserve_pre_step(state)
    expected = snapshot._cpu(state.body_qd).copy()
    changed = _array([[9, 9, 9, 9, 9, 9]] * 2, wp.spatial_vector, "cpu")
    wp.copy(state.body_qd, changed)
    np.testing.assert_array_equal(snapshot._cpu(recorder.contact_body_qd),
                                  expected)
    preserved = recorder._pre_step_state
    assert preserved.body_qd is recorder.contact_body_qd
    indices = []
    original = recorder._acoustic_accumulator.capture

    def capture(contacts, state_pre, index, dt):
        indices.append(index)
        return original(contacts, state_pre, index, dt)

    monkeypatch.setattr(recorder._acoustic_accumulator, "capture", capture)
    recorder.capture(_contacts("cpu"), preserved, 0.002)
    recorder.capture(_contacts("cpu"), preserved, 0.002)
    drained = recorder.read_acoustic_summary(0.02)
    assert drained.substep_count == 2
    assert drained.summaries[0].first_occupied_substep == 0
    assert drained.summaries[0].last_occupied_substep == 1
    recorder.capture(_contacts("cpu"), preserved, 0.002)
    assert indices == [None, None, None]


def test_cpu_fallback_keeps_fifteen_direct_buffer_reads(monkeypatch):
    recorder, manager = _recorder("cpu")
    assert recorder._staging is None
    recorder.capture(_contacts("cpu"), _state("cpu"), 0.002)
    calls = []
    original = snapshot._cpu

    def cpu(array):
        calls.append(array)
        return original(array)

    monkeypatch.setattr(snapshot, "_cpu", cpu)
    batch = _read(recorder, manager)
    assert len(calls) == 15
    assert len(batch.contacts) == 2
    assert batch.shape_body == (0, 1) and batch.body_world == (2, 2)


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA device required")
def test_cuda_drain_uses_one_pinned_copy_and_one_stream_sync(monkeypatch):
    recorder, manager = _recorder("cuda:0")
    recorder.capture(_contacts("cuda:0"), _state("cuda:0"), 0.002)
    staging = recorder._staging
    assert staging.host_buffer.is_pinned()
    launches, copies, syncs = [], [], []
    original_launch = wp.launch
    original_sync = wp.synchronize_stream

    def launch(kernel, **kwargs):
        launches.append(kernel.__name__)
        return original_launch(kernel, **kwargs)

    def synchronize(stream):
        assert len(copies) == 1
        assert staging.host_buffer.is_pinned()
        syncs.append(stream)
        return original_sync(stream)

    def forbidden_cpu(_array):
        raise AssertionError("CUDA drain used the direct per-buffer path")

    _copy_spy(monkeypatch, staging, copies)
    monkeypatch.setattr(wp, "launch", launch)
    monkeypatch.setattr(wp, "synchronize_stream", synchronize)
    monkeypatch.setattr(snapshot, "_cpu", forbidden_cpu)
    batch = _read(recorder, manager)
    assert launches == ["pack_latest_contacts"]
    assert len(copies) == 1 and len(syncs) == 1
    assert len(batch.contacts) == 2


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA device required")
def test_pinned_staging_lives_through_sync_and_rebind(monkeypatch):
    recorder, manager = _recorder("cuda:0")
    recorder.capture(_contacts("cuda:0"), _state("cuda:0"), 0.002)
    staging = recorder._staging
    device_ref = weakref.ref(staging.device_buffer)
    host_ref = weakref.ref(staging.host_buffer)
    original_sync = wp.synchronize_stream

    def synchronize(stream):
        assert device_ref() is staging.device_buffer
        assert host_ref() is staging.host_buffer
        return original_sync(stream)

    monkeypatch.setattr(wp, "synchronize_stream", synchronize)
    _read(recorder, manager)
    assert device_ref() is not None and host_ref() is not None
    recorder.reset()
    assert _read(recorder, manager).capture_sequence == 0
    old_ref = weakref.ref(staging)
    manager.model = _model("cuda:0")
    manager._contacts.rigid_contact_max = 2
    recorder._ready()
    assert recorder._staging is not staging
    assert recorder._staging.host_buffer.is_pinned()
    monkeypatch.setattr(wp, "synchronize_stream", original_sync)
    del staging, synchronize
    gc.collect()
    assert old_ref() is None
    recorder.capture(_contacts("cuda:0"), _state("cuda:0"), 0.002)
    assert len(_read(recorder, manager).contacts) == 2


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA device required")
def test_close_synchronizes_before_releasing_pinned_storage(monkeypatch):
    recorder, _manager = _recorder("cuda:0")
    staging = recorder._staging
    device_ref = weakref.ref(staging.device_buffer)
    host_ref = weakref.ref(staging.host_buffer)
    calls = []
    original = wp.synchronize

    def synchronize():
        assert device_ref() is staging.device_buffer
        assert host_ref() is staging.host_buffer
        calls.append(True)
        return original()

    monkeypatch.setattr(wp, "synchronize", synchronize)
    recorder.close()
    assert calls == [True, True]
    assert recorder._staging is None
    gc.collect()
    assert device_ref() is None and host_ref() is None


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA device required")
def test_staged_batch_matches_direct_cpu_batch_field_for_field():
    direct, direct_manager = _recorder("cpu")
    staged, staged_manager = _recorder("cuda:0")
    direct.capture(_contacts("cpu"), _state("cpu"), 0.002)
    staged.capture(_contacts("cuda:0"), _state("cuda:0"), 0.002)
    assert astuple(_read(staged, staged_manager)) == astuple(
        _read(direct, direct_manager))


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA device required")
def test_graph_capture_excludes_pack_copy_and_sync(monkeypatch):
    recorder, manager = _recorder("cuda:0")
    contacts = _contacts("cuda:0")
    state = _state("cuda:0")
    recorder.capture(contacts, state, 0.002)
    wp.synchronize()
    recorder.reset()
    stream = wp.Stream(device=recorder.device)
    launches, copies, syncs = [], [], []
    original_launch = wp.launch
    original_sync = wp.synchronize_stream

    def launch(kernel, **kwargs):
        launches.append(kernel.__name__)
        return original_launch(kernel, **kwargs)

    def synchronize(stream):
        syncs.append(stream)
        return original_sync(stream)

    _copy_spy(monkeypatch, recorder._staging, copies)
    monkeypatch.setattr(wp, "launch", launch)
    monkeypatch.setattr(wp, "synchronize_stream", synchronize)
    with wp.ScopedStream(stream):
        wp.capture_begin(
            device=recorder.device, stream=stream, force_module_load=False)
        recorder.capture(contacts, state, 0.002)
        with pytest.raises(RuntimeError, match="drain cannot run"):
            _read(recorder, manager)
        graph = wp.capture_end(device=recorder.device, stream=stream)
    assert launches == [
        "capture_latest_contacts", "begin_pair_capture",
        "accumulate_pair_rows", "finish_pair_capture",
    ]
    assert copies == [] and syncs == []
    with wp.ScopedStream(stream):
        wp.capture_launch(graph, stream=stream)
        wp.capture_launch(graph, stream=stream)
        batch = _read(recorder, manager)
    assert batch.capture_sequence == 2
    assert launches == [
        "capture_latest_contacts", "begin_pair_capture",
        "accumulate_pair_rows", "finish_pair_capture", "pack_latest_contacts",
    ]
    assert len(copies) == 1 and len(syncs) == 1
