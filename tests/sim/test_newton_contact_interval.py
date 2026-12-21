"""Interval capture keeps fault provenance separate from measured drives."""
from types import SimpleNamespace

import newton
import numpy as np
import pytest
import warp as wp

from sensetwin.sim.backends import newton_contact_snapshot as snapshot
from sensetwin.sim.backends.newton_contact_accumulator import (
    PairAcousticAccumulator,
)
from sensetwin.sim.backends.newton_contact_inactivity import solver_evidence
from tests.sim import test_newton_contact_snapshot as latest
from tests.sim import test_newton_contact_accumulator_substeps as substeps
from tests.sim.test_contact_observability import DT, _box
from tests.sim.test_newton_contact_accumulator import (
    _contacts, _model, _state,
)
from tests.sim.test_newton_contact_inactivity import (
    EMPTY, LOADED, ZERO, _solver,
)


def _recorder(manager):
    recorder = snapshot.LatestContactRecorder(
        manager, SimpleNamespace(PHYSICS_READY="ready"), 8, 8,
        capture_substeps=True, substep_force_capacity=16,
        tolerate_invalid=True)
    assert recorder.bind_ready()
    return recorder


def _capture(capacity=16):
    result = PairAcousticAccumulator(
        "cpu", 8, capture_substeps=True, substep_force_capacity=capacity,
        tolerate_invalid=True)
    result.bind(_model())
    return result


def test_snapshot_and_summaries_exclude_only_faulty_rows():
    manager = latest._Manager(latest._model())
    recorder = _recorder(manager)
    contacts = _contacts([(1, 0)] * 4, [LOADED] * 4)
    contacts.rigid_contact_normal.numpy()[1] = ZERO
    contacts.rigid_contact_point0.numpy()[2, 2] = np.nan
    contacts.force.numpy()[3, 3] = np.inf
    contacts.rigid_contact_point1.numpy()[:, 1] = 4.
    before = latest._state()
    recorder.capture(contacts, before, DT, state_post=latest._state())
    assert len(latest._read(recorder, manager).contacts) == 1
    drain = recorder.read_acoustic_summary(DT)
    recorder.close()
    assert drain.invalid_contact_normals == 1
    assert drain.summaries[0].normal_impulse_ns == pytest.approx(10 * DT)
    data = drain.substep_forces.contact_points
    assert data["fault_count"].tolist() == [3]
    assert data["fault_code"].tolist() == [1, 2, 3]
    assert data["fault_solver_row"].tolist() == [1, 2, 3]
    assert data["fault_shape0"].tolist() == [0] * 3
    assert data["fault_shape1"].tolist() == [1] * 3
    assert data["fault_world"].tolist() == [0] * 3
    assert np.isnan(data["fault_point1_local_m"][1, 2])
    assert np.isneginf(data["fault_torque_on_body0_contact_nm"][2, 0])
    assert data["point_count"].tolist() == [1]
    assert data["point0_local_m"].tolist() == [[0, 4, 0]]
    assert data["raw_normal_a_to_b"].tolist() == [[0, 0, 1]]
    np.testing.assert_array_equal(data["pose0"][0], before.body_q.numpy()[0])
    assert data["gap_valid"].tolist() == [0]
    assert data["signed_gap_m"].tolist() == [0.]
    assert data["inclusion_margin_m"].tolist() == [0.]


def test_proven_inactive_row_does_not_fault_or_poison_latest():
    manager = latest._Manager(latest._model())
    recorder = _recorder(manager)
    contacts = _contacts([(0, 1)], [EMPTY], [ZERO])
    for world, faults in ((0, 0), (1, 1)):
        recorder.capture(contacts, latest._state(), DT,
                         state_post=latest._state(),
                         evidence=solver_evidence(_solver(world=world)))
        assert latest._read(recorder, manager).contacts == ()
        drain = recorder.read_acoustic_summary(DT)
        data = drain.substep_forces.contact_points
        assert data["duration_s"].tolist() == [DT]
        assert data["fault_count"].tolist() == [faults]
        assert data["point_count"].tolist() == [0]
    recorder.close()


def test_mixed_steps_keep_elapsed_time_and_recover_after_drain():
    capture = _capture()
    post = _state()
    post.body_qd.numpy()[0, 3] = np.nan
    capture.seek(10., 1)
    capture.capture(_contacts([], []), _state(), dt=DT, state_post=post)
    mixed = _contacts([(0, 1), (2, 3), (1, 99)], [LOADED] * 3)
    capture.capture(mixed, _state(), dt=2 * DT, state_post=post)
    first = capture.read_summary().substep_forces
    capture.seek(10. + 3 * DT, 2)
    capture.capture(mixed, _state(), dt=DT, state_post=_state())
    second = capture.read_summary().substep_forces
    capture.close()
    assert first.arrays["substep_time_s"] == pytest.approx([10. + 3 * DT])
    assert first.contact_points["fault_count"].tolist() == [0, 2]
    assert first.contact_points["fault_code"].tolist() == [4, 5]
    assert first.contact_points["point_count"].tolist() == [0, 1]
    assert second.contact_points["fault_count"].tolist() == [1]
    assert second.contact_points["point_count"].tolist() == [2]
    assert second.arrays["substep_time_s"] == pytest.approx([10.008] * 2)


def test_fault_capacity_loss_stays_explicit():
    capture = _capture(1)
    contacts = _contacts([(0, 1)] * 2, [EMPTY] * 2, [ZERO] * 2)
    capture.capture(contacts, _state(), dt=DT, state_post=_state())
    forces = capture.read_summary().substep_forces
    assert forces.overflowed and forces.contact_points is None
    capture.close()


def test_missing_step_fails_and_reset_forgets_previous_clock():
    capture = _capture()
    contacts = _contacts([(0, 1)], [LOADED])
    capture.capture(contacts, _state(), 1, DT, state_post=_state())
    with pytest.raises(ValueError, match="missing interval"):
        capture.read_summary()
    for i in range(3):
        capture.capture(contacts, _state(), dt=DT, state_post=_state())
        drain = capture.read_summary()
        assert drain.time_s == (i + 1) * DT
        assert drain.substep_forces.arrays["substep_time_s"] == [drain.time_s]
    capture.reset()
    assert capture.read_summary().time_s == 0.
    capture.close()


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA required")
def test_device_graph_replay_isolates_current_fault_and_keeps_clock():
    device = "cuda:0"
    capture = PairAcousticAccumulator(
        device, 8, capture_substeps=True, substep_force_capacity=16,
        tolerate_invalid=True)
    capture.bind(SimpleNamespace(
        shape_body=substeps._array([0, 1], wp.int32, device),
        shape_world=substeps._array([7, 7], wp.int32, device)))
    state = substeps._state(device)
    contacts = substeps._contacts(device=device)
    capture.capture(contacts, state, dt=DT, state_post=state)
    capture.reset()
    with wp.ScopedCapture(device=device) as stream:
        capture.capture(contacts, state, dt=DT, state_post=state)
    wp.capture_launch(stream.graph)
    contacts.rigid_contact_normal.zero_()
    wp.capture_launch(stream.graph)
    data = capture.read_summary().substep_forces.contact_points
    capture.close()
    assert data["point_count"].tolist() == [1, 0]
    assert data["fault_count"].tolist() == [0, 1]
    assert data["duration_s"].tolist() == [DT, DT]


def _scene():
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    builder.begin_world()
    _box(builder, 0.099)
    builder.end_world()
    model = builder.finalize(device="cpu")
    manager = latest._Manager(model)
    manager.state = model.state()
    manager._solver = newton.solvers.SolverMuJoCo(
        model, cone="elliptic", use_mujoco_contacts=False,
        nconmax=16, njmax=64)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=32)
    manager._contacts = pipeline.contacts()
    pipeline.collide(manager.state, manager._contacts)
    return manager


def test_real_export_keeps_gap_margin_and_trajectory_distinct(monkeypatch):
    with wp.ScopedDevice("cpu"):
        manager = _scene()
        monkeypatch.setattr(snapshot, "resolve_symbol", lambda _: (manager,))
        model = manager.model
        solver = manager._solver
        recorder = _recorder(manager)
        before = manager.state
        after = model.state()
        solver.step(before, after, model.control(), manager._contacts, DT)
        q, qd = after.body_q.numpy().copy(), after.body_qd.numpy().copy()
        snapshot.capture_solved_contacts(before, DT, state_post=after)
        data = recorder.read_acoustic_summary(DT).substep_forces.contact_points
        recorder.close()
    assert data["gap_valid"].tolist() == [1] * 4
    assert np.all(data["signed_gap_m"] < 0)
    contact = solver.mjw_data.contact
    np.testing.assert_array_equal(data["signed_gap_m"],
                                  contact.dist.numpy()[:4])
    np.testing.assert_array_equal(data["inclusion_margin_m"],
                                  contact.includemargin.numpy()[:4])
    np.testing.assert_array_equal(after.body_q.numpy(), q)
    np.testing.assert_array_equal(after.body_qd.numpy(), qd)
