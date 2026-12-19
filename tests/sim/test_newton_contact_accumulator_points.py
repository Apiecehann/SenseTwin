"""CPU checks of raw point evidence against solver and synthetic rows."""
import numpy as np
import pytest
import warp as wp

from tests.sim.test_contact_observability import DT, _mjwarp, _rigid
from tests.sim.test_newton_contact_accumulator import (
    _array, _contacts, _model, _state,
)
from tests.sim.test_newton_contact_accumulator_substeps import _accumulator
from tests.sim.test_newton_contact_accumulator_work import _capture


def test_opposing_and_assisting_points_include_real_empty_steps():
    model = _model(shape_body=(0, -1))
    model.body_com = _array([(1, 0, 0)], wp.vec3)
    capture = _capture(model)
    state = _state(linear=(0, 1, 0), angular=(0, 0, 3))
    post = _state(linear=(0, 2, 0), angular=(0, 0, -1),
                  positions=[(42, 0, 0)] * 4)
    xyz = [(1, 0, 0), (2, 0, 0)]
    contacts = _contacts(
        [(0, 1), (1, 0)],
        [(0, -2, 1, 0, 0, -3), (0, -1, -2, 0, 0, -4)],
        normals=[(0, 0, -1), (0, 0, 1)], points0=xyz, points1=xyz)
    capture.capture(_contacts([], []), state, dt=0.001, state_post=_state())
    capture.capture(contacts, state, dt=0.002, state_post=post)
    capture.capture(_contacts([], []), state, dt=0.003, state_post=_state())
    points = capture.read_summary().substep_forces.contact_points
    capture.close()
    assert points["duration_s"].tolist() == [0.001, 0.002, 0.003]
    assert points["substep_index"].tolist() == [0, 1, 2]
    assert points["point_count"].tolist() == [0, 2, 0]
    assert points["body1"].tolist() == [-1, -1]
    np.testing.assert_array_equal(points["point_world_m"], xyz)
    assert points["force_on_body0_world_n"][:, 1].tolist() == [-2, 1]
    assert points["torque_on_body0_contact_nm"][:, 2].tolist() == [-3, 4]
    assert points["relative_velocity_m_s"][:, 1].tolist() == [1, 4]
    assert points["relative_angular_velocity_rad_s"][:, 2].tolist() == [3, 3]
    assert points["post_relative_velocity_m_s"][:, 1].tolist() == [2, 1]
    omega = points["post_relative_angular_velocity_rad_s"]
    assert omega[:, 2].tolist() == [-1, -1]


def test_point_capture_requires_output_twist_before_advancing():
    capture = _accumulator()
    with pytest.raises(ValueError, match="post-step"):
        capture.capture(_contacts([], []), _state(), dt=DT)
    assert capture.read_summary().last_sequence == 0
    capture.close()


def test_point_capacity_fails_even_when_pair_fits_then_resets():
    capture = _accumulator(ring=1)
    contacts = _contacts([(0, 1)] * 2, [(0, 0, 1, 0, 0, 0)] * 2)
    capture.capture(contacts, _state(), dt=DT, state_post=_state())
    forces = capture.read_summary().substep_forces
    assert forces.overflowed
    assert forces.contact_points is None
    capture.capture(_contacts([], []), _state(), dt=DT, state_post=_state())
    points = capture.read_summary().substep_forces.contact_points
    assert points["point_count"].tolist() == [0]
    assert points["force_on_body0_world_n"].shape == (0, 3)
    capture.close()


def test_cpu_mjwarp_rows_match_newton_export_bitwise():
    import newton

    with wp.ScopedDevice("cpu"):
        model = _rigid()
        model.request_contact_attributes("force")
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=32)
        live, solved = pipeline.contacts(), pipeline.contacts()
        solver = _mjwarp(model)
        before = model.state()
        pipeline.collide(before, live)
        post = model.state()
        solver.step(before, post, model.control(), live, DT)
        solver.update_contacts(solved, before)
        capture = _capture(model)
        capture.capture(solved, before, dt=DT, state_post=post)
        points = capture.read_summary().substep_forces.contact_points
        capture.close()
    assert points["point_count"].tolist() == [4]
    raw = solved.force.numpy()[:4]
    assert np.all(raw[:, 2] < 0)
    assert points["force_on_body0_world_n"].tobytes() == raw[:, :3].tobytes()
    torque = points["torque_on_body0_contact_nm"]
    assert torque.tobytes() == raw[:, 3:].tobytes()
