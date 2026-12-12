"""CPU contracts for the latest control-step contact snapshot."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import math
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from sensetwin.sim.backends import newton_contact_snapshot as snapshot
from sensetwin.sim.backends.newton_contact_snapshot import (
    ControlContactBatch, LatestContactRecorder, capture_solved_contacts,
    preserve_solved_contact_pre_step,
)
def _array(values, dtype):
    return wp.array(np.asarray(values), dtype=dtype, device="cpu")
def _state(position0=(1.0, 2.0, 3.0)):
    half = math.sqrt(0.5)
    rows = [[*position0, 0, 0, half, half], [10, 0, 0, 0, 0, 0, 1]]
    qd = [[1, 2, 3, 0.1, 0.2, 0.3], [4, 5, 6, 0.4, 0.5, 0.6]]
    return SimpleNamespace(body_q=_array(rows, wp.transform),
                           body_qd=_array(qd, wp.spatial_vector))
def _model(shape_body=(0, 1), shape_world=(0, 0)):
    return SimpleNamespace(
        device="cpu", body_count=2,
        shape_label=tuple(f"s{i}" for i in range(len(shape_body))),
        body_label=("A", "bench"),
        shape_body=_array(shape_body, wp.int32),
        shape_world=_array(shape_world, wp.int32),
        body_world=_array([2, 2], wp.int32),
    )
def _contacts(force=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), shapes=(0, 1)):
    return SimpleNamespace(
        rigid_contact_count=_array([1], wp.int32), rigid_contact_max=4,
        rigid_contact_shape0=_array([shapes[0], -1, -1, -1], wp.int32),
        rigid_contact_shape1=_array([shapes[1], -1, -1, -1], wp.int32),
        rigid_contact_point0=_array([[1, 0, 0]] * 4, wp.vec3),
        rigid_contact_point1=_array([[2, 0, 0]] * 4, wp.vec3),
        rigid_contact_offset0=_array([[100, 0, 0]] * 4, wp.vec3),
        rigid_contact_offset1=_array([[-100, 0, 0]] * 4, wp.vec3),
        rigid_contact_normal=_array([[0, 0, -1]] * 4, wp.vec3),
        force=_array([force], wp.spatial_vector),
    )
class _Handle:
    def __init__(self):
        self.deregistered = False

    def deregister(self):
        self.deregistered = True
class _Manager:
    def __init__(self, model):
        self.model = model
        self.state = _state((100.0, 200.0, 300.0))
        self._contacts = SimpleNamespace(rigid_contact_max=4)
        self.callbacks = []

    def register_callback(self, callback, event):
        handle = _Handle()
        self.callbacks.append((callback, event, handle))
        return handle

    def get_model(self):
        return self.model

    def get_state_0(self):
        return self.state
def _recorder(model=None):
    manager = _Manager(model or _model())
    event = SimpleNamespace(PHYSICS_READY="ready")
    recorder = LatestContactRecorder(manager, event)
    recorder._ready()
    return recorder, manager
def _update_contacts(calls, label, source, destination, state):
    calls.append((label, destination, state))
    wp.copy(destination.rigid_contact_count, source.rigid_contact_count)
    wp.copy(destination.rigid_contact_shape0, source.rigid_contact_shape0)
    for name in ("rigid_contact_shape1", "rigid_contact_point0",
                 "rigid_contact_point1", "rigid_contact_normal", "force"):
        wp.copy(getattr(destination, name), getattr(source, name))
def _finite_sample(sample):
    return all(math.isfinite(value) for vector in vars(sample).values()
               if isinstance(vector, tuple) for value in vector)
def _read(recorder, manager, time_s=1.0, duration_s=0.02):
    return recorder.read(manager, time_s, duration_s)
def test_raw_points_ignore_offsets_and_use_pre_step_pose():
    recorder, manager = _recorder()
    recorder.capture(_contacts(), _state(), 0.002)
    batch = _read(recorder, manager)
    sample = batch.contacts[0]
    assert sample.point0_world_m == pytest.approx((1, 3, 3))
    assert sample.point1_world_m == pytest.approx((12, 0, 0))
    assert sample.midpoint_world_m == pytest.approx((6.5, 1.5, 1.5))
    contact = {pose.body_id: pose for pose in batch.contact_body_poses}
    event = {pose.body_id: pose for pose in batch.event_body_poses}
    assert contact[0].position_world_m == pytest.approx((1, 2, 3))
    assert event[0].position_world_m == pytest.approx((100, 200, 300))
def test_force_and_contact_couple_are_preserved_without_duration_scaling():
    recorder, manager = _recorder()
    recorder.capture(_contacts(), _state(), 0.002)
    sample = _read(recorder, manager, duration_s=0.02).contacts[0]
    assert sample.force_on_body0_world_n == pytest.approx((1, 2, 3))
    assert sample.torque_on_body0_contact_nm == pytest.approx((4, 5, 6))
    moment = np.asarray(sample.torque_on_body0_contact_nm)
    moment += np.cross(sample.midpoint_world_m, sample.force_on_body0_world_n)
    assert moment == pytest.approx((5.5, -13, 17.5))
@pytest.mark.parametrize("shape_body,shape_world,shapes,world", [
    ((0, -1), (-1, 3), (0, 1), 3),
    ((0, -1), (2, -1), (0, 1), 2),
    ((0, -1), (-1, -1), (0, 1), -1),
])
def test_static_global_and_world_resolution(shape_body, shape_world,
                                           shapes, world):
    recorder, manager = _recorder(_model(shape_body, shape_world))
    contacts = _contacts(shapes=shapes)
    contacts.rigid_contact_point1 = _array([[7, 8, 9]] * 4, wp.vec3)
    recorder.capture(contacts, _state(), 0.002)
    batch = _read(recorder, manager)
    assert batch.contacts[0].world == world
    if shape_body[1] == -1:
        assert batch.contacts[0].body1 == -1
        assert batch.contacts[0].point1_world_m == pytest.approx((7, 8, 9))
        assert [pose.body_id for pose in batch.contact_body_poses] == [0]
def test_sample_index_and_capture_sequence_expose_missing_or_late_reads():
    recorder, manager = _recorder()
    recorder.capture(_contacts(), _state(), 0.002)
    recorder.capture(_contacts(), _state(), 0.002)
    first = _read(recorder, manager)
    repeated = _read(recorder, manager)
    recorder.capture(_contacts(), _state(), 0.002)
    latest = _read(recorder, manager)
    assert (first.sample_index, first.capture_sequence) == (0, 2)
    assert (repeated.sample_index, repeated.capture_sequence) == (1, 2)
    assert (latest.sample_index, latest.capture_sequence) == (2, 3)
def test_reset_and_persistent_rebind_replace_the_latest_snapshot():
    recorder, manager = _recorder()
    recorder.capture(_contacts(), _state(), 0.002)
    recorder.preserve_pre_step(_state())
    recorder.reset()
    assert recorder._pre_step_source is None
    assert recorder._pre_step_state is None
    empty = _read(recorder, manager)
    assert empty.contacts == ()
    assert (empty.sample_index, empty.capture_sequence) == (0, 0)
    manager.model = _model()
    manager._contacts.rigid_contact_max = 2
    recorder._ready()
    assert not manager.callbacks[0][2].deregistered
    assert recorder.capacity == 2
    recorder.capture(_contacts(), _state(), 0.002)
    assert len(_read(recorder, manager).contacts) == 1
def test_latest_capture_replaces_previous_contact_slots():
    recorder, manager = _recorder()
    contacts = _contacts()
    contacts.rigid_contact_count = _array([2], wp.int32)
    contacts.rigid_contact_shape0 = _array([0, 0, -1, -1], wp.int32)
    contacts.rigid_contact_shape1 = _array([1, 1, -1, -1], wp.int32)
    contacts.force = _array([(1, 2, 3, 4, 5, 6)] * 2, wp.spatial_vector)
    recorder.capture(contacts, _state(), 0.002)
    assert len(_read(recorder, manager).contacts) == 2
    recorder.capture(_contacts(), _state(), 0.002)
    latest = _read(recorder, manager)
    assert len(latest.contacts) == 1
    assert latest.capture_sequence == 2
def test_capture_performs_no_host_copy():
    recorder, manager = _recorder()

    def forbidden(_array):
        raise AssertionError("capture synchronized to the host")

    original = snapshot._cpu
    snapshot._cpu = forbidden
    try:
        recorder.capture(_contacts(), _state(), 0.002)
    finally:
        snapshot._cpu = original
    assert len(_read(recorder, manager).contacts) == 1
def test_in_place_solve_uses_preserved_pre_step_poses(monkeypatch):
    recorder, manager = _recorder()
    source = _contacts()
    seen = []
    manager._solver = SimpleNamespace(
        update_contacts=lambda contacts, state:
        _update_contacts(seen, "solver", source, contacts, state))
    monkeypatch.setattr(snapshot, "resolve_symbol", lambda _name: (manager,))
    state = _state()
    preserve_solved_contact_pre_step(state)
    wp.copy(state.body_q, manager.state.body_q)
    capture_solved_contacts(state, 0.002)
    batch = _read(recorder, manager)
    contact = {pose.body_id: pose for pose in batch.contact_body_poses}
    event = {pose.body_id: pose for pose in batch.event_body_poses}
    assert contact[0].position_world_m == pytest.approx((1, 2, 3))
    assert event[0].position_world_m == pytest.approx((100, 200, 300))
    assert seen[0][2].body_q is recorder.contact_body_q
def test_no_recorder_is_a_no_op(monkeypatch):
    manager = _Manager(_model())
    monkeypatch.setattr(snapshot, "resolve_symbol", lambda _name: (manager,))
    preserve_solved_contact_pre_step(_state())
    capture_solved_contacts(_state(), 0.002)
def test_helper_chooses_rigid_coupler_solver(monkeypatch):
    recorder, manager = _recorder()
    calls = []
    source = _contacts()
    rigid = SimpleNamespace(
        update_contacts=lambda contacts, state:
        _update_contacts(calls, "rigid", source, contacts, state))
    coupled = SimpleNamespace(
        update_contacts=lambda contacts, state:
        _update_contacts(calls, "coupled", source, contacts, state))
    manager._entry_solvers = {"rigid": rigid}
    manager._solver = coupled
    state = _state()
    monkeypatch.setattr(snapshot, "resolve_symbol", lambda _name: (manager,))
    capture_solved_contacts(state, 0.002)
    assert calls == [("rigid", recorder.solved, state)]
    assert len(_read(recorder, manager).contacts) == 1
def test_helper_falls_back_to_canonical_solver(monkeypatch):
    recorder, manager = _recorder()
    calls = []
    source = _contacts()
    manager._solver = SimpleNamespace(
        update_contacts=lambda contacts, state:
        _update_contacts(calls, "solver", source, contacts, state))
    monkeypatch.setattr(snapshot, "resolve_symbol", lambda _name: (manager,))
    capture_solved_contacts(_state(), 0.002)
    assert calls[0][1] is recorder.solved
    assert len(_read(recorder, manager).contacts) == 1
def test_batch_is_frozen_with_cpu_tuples_and_normalized_poses():
    recorder, manager = _recorder()
    recorder.capture(_contacts(), _state(), 0.002)
    batch = _read(recorder, manager)
    assert isinstance(batch, ControlContactBatch)
    with pytest.raises(FrozenInstanceError):
        batch.time_s = 2.0
    for values in (batch.contacts, batch.contact_body_poses,
                   batch.event_body_poses, batch.shape_labels,
                   batch.body_labels, batch.shape_body, batch.shape_world,
                   batch.body_world):
        assert isinstance(values, tuple)
    assert all(_finite_sample(sample) for sample in batch.contacts)
    poses = (*batch.contact_body_poses, *batch.event_body_poses)
    for pose in poses:
        assert all(math.isfinite(value) for value in pose.position_world_m)
        assert math.hypot(*pose.quaternion_world_xyzw) == pytest.approx(1.0)
def test_close_deregisters_and_clears_canonical_publication():
    recorder, manager = _recorder()
    assert manager.automatic_contact_recorder is recorder
    recorder.close()
    assert manager.callbacks[0][2].deregistered
    assert manager.automatic_contact_recorder is None
    assert not recorder.ready
def test_bind_requires_body_world_map():
    model = _model()
    model.body_world = None
    manager = _Manager(model)
    event = SimpleNamespace(PHYSICS_READY="ready")
    recorder = LatestContactRecorder(manager, event)
    with pytest.raises(RuntimeError, match="body/shape"):
        recorder._ready()


def test_second_recorder_is_rejected_without_another_callback():
    recorder, manager = _recorder()
    event = SimpleNamespace(PHYSICS_READY="ready")
    with pytest.raises(RuntimeError, match="already installed"):
        LatestContactRecorder(manager, event)
    assert manager.automatic_contact_recorder is recorder
    assert len(manager.callbacks) == 1


def test_read_rejects_non_finite_contact_data():
    recorder, manager = _recorder()
    contacts = _contacts()
    contacts.force = _array([(math.nan, 0, 0, 0, 0, 0)], wp.spatial_vector)
    recorder.capture(contacts, _state(), 0.002)
    with pytest.raises(ValueError, match="non-finite"):
        _read(recorder, manager)
    assert recorder.sample_index == 0


@pytest.mark.parametrize("normal", [(0, 0, 2), (0, 0, 0)])
def test_read_rejects_non_unit_contact_normals(normal):
    recorder, manager = _recorder()
    contacts = _contacts()
    contacts.rigid_contact_normal = _array([normal] * 4, wp.vec3)
    recorder.capture(contacts, _state(), 0.002)
    with pytest.raises(ValueError, match="unit length"):
        _read(recorder, manager)
    assert recorder.sample_index == 0


def test_invalid_capture_inputs_fail_explicitly():
    recorder, _manager = _recorder()
    with pytest.raises(RuntimeError, match="solved contact forces"):
        recorder.capture(SimpleNamespace(force=None), _state(), 0.002)
    with pytest.raises(ValueError, match="positive substep"):
        recorder.capture(_contacts(), _state(), 0.0)
