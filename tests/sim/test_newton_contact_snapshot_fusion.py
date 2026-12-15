"""Fused latest-contact capture contracts on CPU and real CUDA."""
from __future__ import annotations

from dataclasses import fields
import math
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from sensetwin.sim.backends import newton_contact_snapshot as snapshot
from sensetwin.sim.backends import newton_contact_snapshot_kernels as kernels
from sensetwin.sim.backends.newton_contact_snapshot import LatestContactRecorder

_DEVICES = ["cpu", pytest.param(
    "cuda:0", marks=pytest.mark.skipif(
        not wp.get_cuda_devices(), reason="CUDA device required"))]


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


def _state(position=(1.0, 2.0, 3.0), device="cpu", body_count=2):
    half = math.sqrt(0.5)
    rows = [[*position, 0, 0, half, half]]
    rows += [[10 * body, 0, 0, 0, 0, 0, 1]
             for body in range(1, body_count)]
    qd = [[body + 1, 2, 3, 0.1, 0.2, 0.3]
          for body in range(body_count)]
    return SimpleNamespace(
        body_q=_array(rows, wp.transform, device),
        body_qd=_array(qd, wp.spatial_vector, device),
    )


def _model(device="cpu"):
    return SimpleNamespace(
        device=device, body_count=2,
        shape_label=("s0", "s1"), body_label=("A", "bench"),
        shape_body=_array([0, 1], wp.int32, device),
        shape_world=_array([0, 0], wp.int32, device),
        body_world=_array([2, 2], wp.int32, device),
    )


def _contacts(count=1, device="cpu"):
    shapes = np.full((4, 2), -1, dtype=np.int32)
    shapes[:count] = (0, 1)
    return SimpleNamespace(
        rigid_contact_count=_array([count], wp.int32, device),
        rigid_contact_max=4,
        rigid_contact_shape0=_array(shapes[:, 0], wp.int32, device),
        rigid_contact_shape1=_array(shapes[:, 1], wp.int32, device),
        rigid_contact_point0=_array([[1, 0, 0]] * 4, wp.vec3, device),
        rigid_contact_point1=_array([[2, 0, 0]] * 4, wp.vec3, device),
        rigid_contact_offset0=_array([[100, 0, 0]] * 4, wp.vec3, device),
        rigid_contact_offset1=_array([[-100, 0, 0]] * 4, wp.vec3, device),
        rigid_contact_normal=_array([[0, 0, -1]] * 4, wp.vec3, device),
        force=_array([(1, 2, 3, 4, 5, 6)] * max(count, 1),
                     wp.spatial_vector, device),
    )


def _recorder(device_case):
    device = device_case
    model = _model(device)
    manager = SimpleNamespace(
        model=model, _contacts=SimpleNamespace(rigid_contact_max=4),
        get_model=lambda: model, get_state_0=lambda: manager.state,
        state=_state((100.0, 200.0, 300.0), device),
    )
    manager.register_callback = lambda *args, **kwargs: SimpleNamespace(
        deregister=lambda: None)
    recorder = LatestContactRecorder(
        manager, SimpleNamespace(PHYSICS_READY="ready"))
    recorder.bind_ready()
    return recorder, manager


def _read(recorder, manager):
    return recorder.read(manager, 1.0, 0.02)


def _cpu(array):
    return wp.to_torch(array).detach().cpu().numpy()


@pytest.mark.parametrize("device_case", _DEVICES)
def test_zero_contact_replaces_slots_and_still_advances_once(device_case):
    recorder, manager = _recorder(device_case)
    recorder.capture(_contacts(device=recorder.device),
                     _state(device=recorder.device), 0.002)
    assert len(_read(recorder, manager).contacts) == 1
    recorder.capture(_contacts(0, recorder.device),
                     _state(device=recorder.device), 0.002)
    batch = _read(recorder, manager)
    assert batch.contacts == ()
    assert batch.contact_body_poses == ()
    assert int(_cpu(recorder.count)[0]) == 0
    assert int(_cpu(recorder.capture_sequence)[0]) == 2
    assert np.all(_cpu(recorder._arrays["shape0"]) == -1)


@pytest.mark.parametrize("device_case", _DEVICES)
@pytest.mark.parametrize("count", [0, 1, 4])
def test_count_zero_to_capacity_controls_published_contacts(device_case, count):
    recorder, manager = _recorder(device_case)
    recorder.capture(_contacts(count, recorder.device),
                     _state(device=recorder.device), 0.002)
    batch = _read(recorder, manager)
    assert len(batch.contacts) == count
    assert batch.capture_sequence == 1
    assert all(sample.shape0 == 0 and sample.shape1 == 1
               for sample in batch.contacts)


@pytest.mark.parametrize("device_case", _DEVICES)
def test_late_and_repeated_reads_share_latest_sequence(device_case):
    recorder, manager = _recorder(device_case)
    for _ in range(2):
        recorder.capture(_contacts(device=recorder.device),
                         _state(device=recorder.device), 0.002)
    first = _read(recorder, manager)
    repeated = _read(recorder, manager)
    recorder.capture(_contacts(0, recorder.device),
                     _state(device=recorder.device), 0.002)
    latest = _read(recorder, manager)
    assert (first.sample_index, first.capture_sequence) == (0, 2)
    assert (repeated.sample_index, repeated.capture_sequence) == (1, 2)
    assert (latest.sample_index, latest.capture_sequence) == (2, 3)
    assert len(repeated.contacts) == 1 and latest.contacts == ()


@pytest.mark.parametrize("device_case", _DEVICES)
def test_reset_and_rebind_restart_sequence_and_capacity(device_case):
    recorder, manager = _recorder(device_case)
    recorder.capture(_contacts(device=recorder.device),
                     _state(device=recorder.device), 0.002)
    recorder.preserve_pre_step(_state(device=recorder.device))
    recorder.reset()
    empty = _read(recorder, manager)
    assert empty.capture_sequence == 0 and empty.sample_index == 0
    assert recorder._pre_step_source is None
    manager.model = _model(recorder.device)
    manager._contacts.rigid_contact_max = 2
    recorder._ready()
    assert recorder.capacity == 2
    assert all(array.shape == (2,) for array in recorder._arrays.values())
    recorder.capture(_contacts(2, recorder.device),
                     _state(device=recorder.device), 0.002)
    batch = _read(recorder, manager)
    assert batch.capture_sequence == 1 and len(batch.contacts) == 2


@pytest.mark.parametrize("device_case", _DEVICES)
def test_multi_world_body_mapping_and_pre_step_poses(device_case):
    device = device_case
    model = _model(device)
    model.body_count = 4
    model.shape_label = ("a", "b", "c", "ground")
    model.body_label = ("A", "B", "C", "ground")
    model.shape_body = _array([0, 1, 2, -1], wp.int32, device)
    model.shape_world = _array([4, 4, 5, -1], wp.int32, device)
    model.body_world = _array([4, 4, 5, 5], wp.int32, device)
    manager = SimpleNamespace(
        model=model, _contacts=SimpleNamespace(rigid_contact_max=4),
        get_model=lambda: model, get_state_0=lambda: manager.state,
        state=_state((100, 200, 300), device, body_count=4),
    )
    manager.register_callback = lambda *args, **kwargs: SimpleNamespace(
        deregister=lambda: None)
    recorder = LatestContactRecorder(
        manager, SimpleNamespace(PHYSICS_READY="ready"))
    recorder.bind_ready()
    contacts = _contacts(3, device)
    pairs = np.array([[0, 1], [2, 3], [0, 3]], dtype=np.int32)
    contacts.rigid_contact_shape0 = _array(
        [*pairs[:, 0], -1], wp.int32, device)
    contacts.rigid_contact_shape1 = _array(
        [*pairs[:, 1], -1], wp.int32, device)
    contacts.force = _array([(1, 2, 3, 4, 5, 6)] * 3,
                            wp.spatial_vector, device)
    recorder.capture(contacts, _state(device=device, body_count=4), 0.002)
    batch = _read(recorder, manager)
    assert [sample.world for sample in batch.contacts] == [4, 5, 4]
    assert [(sample.body0, sample.body1) for sample in batch.contacts] == [
        (0, 1), (2, -1), (0, -1)]
    assert [pose.body_id for pose in batch.contact_body_poses] == [0, 1, 2]
    contact = {pose.body_id: pose for pose in batch.contact_body_poses}
    event = {pose.body_id: pose for pose in batch.event_body_poses}
    assert contact[0].position_world_m == pytest.approx((1, 2, 3))
    assert event[0].position_world_m == pytest.approx((100, 200, 300))
    assert batch.contacts[0].point0_world_m == pytest.approx((1, 3, 3))
    assert batch.contacts[0].point1_world_m == pytest.approx((12, 0, 0))


@pytest.mark.parametrize("device_case", _DEVICES)
def test_non_finite_contact_preserves_sample_index(device_case):
    recorder, manager = _recorder(device_case)
    contacts = _contacts(device=recorder.device)
    contacts.force = _array([(math.nan, 2, 3, 4, 5, 6)] + [
        (1, 2, 3, 4, 5, 6)] * 3, wp.spatial_vector, recorder.device)
    recorder.capture(contacts, _state(device=recorder.device), 0.002)
    with pytest.raises(ValueError, match="non-finite"):
        _read(recorder, manager)
    assert recorder.sample_index == 0


def test_capture_uses_expected_launches_without_sequence_kernel(monkeypatch):
    assert not hasattr(kernels, "advance_capture_sequence")
    calls = []
    original = wp.launch
    monkeypatch.setattr(wp, "launch", lambda kernel, **kwargs: (
        calls.append(kernel.__name__), original(kernel, **kwargs))[1])
    recorder, manager = _recorder("cpu")
    recorder.capture(_contacts(device=recorder.device),
                     _state(device=recorder.device), 0.002)
    assert calls == [
        "capture_latest_contacts", "begin_pair_capture",
        "accumulate_pair_rows", "finish_pair_capture",
    ]
    assert _read(recorder, manager).capture_sequence == 1


def test_public_batch_schema_includes_v5_evidence():
    names = tuple(field.name for field in fields(snapshot.ControlContactBatch))
    assert names == (
        "sample_index", "capture_sequence", "time_s", "duration_s", "contacts",
        "contact_body_poses", "event_body_poses", "shape_labels", "body_labels",
        "shape_body", "shape_world", "body_world", "pair_summaries",
        "pair_impact_runs", "dropped_samples", "member_motion")


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA device required")
def test_cuda_graph_replay_needs_no_python_capture_wrapper(monkeypatch):
    recorder, manager = _recorder("cuda:0")
    device = recorder.device
    stream = wp.Stream(device=device)
    contacts = _contacts(device=device)
    contact_state = _state(device=device)
    zero_contacts = _contacts(0, device=device)
    zero_state = _state(device=device)
    recorder.capture(contacts, contact_state, 0.002)
    recorder.capture(zero_contacts, zero_state, 0.002)
    wp.synchronize()
    recorder.reset()
    wp.synchronize()
    with wp.ScopedStream(stream):
        wp.capture_begin(
            device=device, stream=stream, force_module_load=False)
        recorder.capture(contacts, contact_state, 0.002)
        recorder.capture(zero_contacts, zero_state, 0.002)
        graph = wp.capture_end(device=device, stream=stream)

    def forbidden(*args, **kwargs):
        raise AssertionError("graph replay entered the capture wrapper")

    monkeypatch.setattr(recorder, "capture", forbidden)

    original_launch = wp.launch

    def forbidden_launch(*args, **kwargs):
        raise AssertionError("graph replay entered a Python launch wrapper")

    monkeypatch.setattr(wp, "launch", forbidden_launch)
    with wp.ScopedStream(stream):
        wp.capture_launch(graph, stream=stream)
        wp.capture_launch(graph, stream=stream)
        monkeypatch.setattr(wp, "launch", original_launch)
        batch = _read(recorder, manager)
        acoustic = recorder.read_acoustic_summary(0.008)
    assert batch.capture_sequence == 4
    assert batch.contacts == ()
    assert acoustic.substep_count == 4
    assert (acoustic.first_sequence, acoustic.last_sequence) == (1, 4)
    assert acoustic.duration_s == pytest.approx(0.008)
    assert acoustic.summaries[0].occupied_substeps == 2
    assert acoustic.summaries[0].first_occupied_substep == 0
    assert acoustic.summaries[0].last_occupied_substep == 2
