"""Work and speed contracts for solved Newton spatial wrenches."""
import pytest
import warp as wp

from sensetwin.sim.backends.newton_contact_accumulator import (
    PairAcousticAccumulator,
)
from tests.sim.test_newton_contact_accumulator import (
    _array, _contacts, _model, _state,
)


def _capture(model, device="cpu"):
    accumulator = PairAcousticAccumulator(
        device, 2, capture_substeps=True, substep_force_capacity=8)
    accumulator.bind(model)
    accumulator.seek(0.0, 0)
    return accumulator


@pytest.mark.parametrize("sign", [1, -1])
def test_midpoint_com_and_independent_couples(sign):
    model = _model(shape_body=(0, -1))
    model.body_com = _array([(1, 0, 0)], wp.vec3)
    accumulator = _capture(model)
    shapes = (0, 1) if sign > 0 else (1, 0)
    contacts = _contacts(
        [shapes], [[sign * x for x in (0, -4, 10, -5, 0, -6)]],
        normals=[(0, 0, -sign)],
        # The fixture rotates the mobile body 180 degrees about x.
        points0=[(1, 0, 1)], points1=[(1, 0, 1)])
    state = _state(linear=(0, 1, 0), angular=(2, 0, 3))
    accumulator.capture(contacts, state, 0, 0.5, state_post=_state())
    drain = accumulator.read_summary()
    summary = drain[0]
    arrays = drain.substep_forces.arrays
    assert summary.friction_work_j == 2
    assert summary.rolling_work_j == 5
    assert summary.spin_work_j == 9
    assert summary.slip_speed_m_s == 1
    assert summary.rolling_speed_rad_s == 2
    assert summary.spin_speed_rad_s == 3
    for field in ("friction_work_j", "rolling_work_j", "spin_work_j",
                  "slip_speed_m_s", "rolling_speed_rad_s",
                  "spin_speed_rad_s"):
        assert arrays[field].tolist() == [getattr(summary, field)]
    accumulator.close()


def test_weight_speeds_and_sum_pointwise_work_before_aggregation():
    accumulator = _capture(_model())
    points = [(1, 0, 0), (-3, 0, 0)]
    contacts = _contacts(
        [(0, 1)] * 2,
        [(0, -1, 1, 0, 0, 0), (0, 1, 3, 0, 0, 0)],
        points0=points, points1=points)
    accumulator.capture(
        contacts, _state(angular=(0, 0, 1)), 0, 0.5, state_post=_state())
    accumulator.capture(contacts, _state(), 1, 0.5, state_post=_state())
    drain = accumulator.read_summary()
    summary = drain[0]
    arrays = drain.substep_forces.arrays
    assert summary.tangential_impulse_ns == (0, 0, 0)
    assert summary.friction_work_j == 2
    assert summary.spin_work_j == 0
    assert summary.slip_speed_m_s == 1.25
    assert summary.slip_distance_m == 1.25
    assert arrays["slip_speed_m_s"].tolist() == [2.5, 0]
    assert arrays["spin_speed_rad_s"].tolist() == [1, 0]
    assert arrays["friction_work_j"].tolist() == [2, 0]
    accumulator.close()


def test_assisting_wrench_and_zero_load_speed():
    accumulator = _capture(_model())
    contacts = _contacts([(0, 1)], [(0, 2, 0, 4, 0, 6)])
    state = _state(linear=(0, 1, 0), angular=(2, 0, 3))
    accumulator.capture(contacts, state, 0, 0.5, state_post=_state())
    summary = accumulator.read_summary()[0]
    assert summary.friction_work_j == 0
    assert summary.rolling_work_j == 0
    assert summary.spin_work_j == 0
    assert summary.slip_speed_m_s == 0
    assert summary.rolling_speed_rad_s == 0
    assert summary.spin_speed_rad_s == 0
    accumulator.close()


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA device required")
def test_mjwarp_wrench_is_on_ground_and_has_no_lever_arm():
    newton = pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    from newton.solvers import SolverMuJoCo

    with wp.ScopedDevice("cuda:0"):
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        cfg = builder.ShapeConfig(
            mu=0.5, mu_rolling=0.005, mu_torsional=0.01)
        builder.add_ground_plane(cfg=cfg)
        pose = wp.transform(wp.vec3(0.0, 0.0, 0.099), wp.quat_identity())
        body = builder.add_body(xform=pose)
        builder.add_shape_sphere(
            body=body, radius=0.1, cfg=cfg,
            custom_attributes={"mujoco:condim": 6})
        model = builder.finalize()
        model.request_contact_attributes("force")
        solver = SolverMuJoCo(model, cone="elliptic")
        state = model.state()
        state.joint_qd.assign([0., 0., 0., 1., 0., 2.])
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        contacts = newton.CollisionPipeline(model).contacts()
        dt = 0.001
        post = model.state()
        solver.step(state, post, model.control(), contacts, dt)
        solver.update_contacts(contacts, state)
        accumulator = _capture(model, model.device)
        accumulator.capture(contacts, state, dt=dt, state_post=post)
        drain = accumulator.read_summary()
        wrench = contacts.force.numpy()[0]
        assert wrench[2] < 0
        assert min(wrench[1], wrench[3], wrench[5]) > 0
        summary = drain[0]
        assert summary.friction_work_j == pytest.approx(
            wrench[1] * 0.0995 * dt)
        assert summary.rolling_work_j == pytest.approx(wrench[3] * dt)
        assert summary.spin_work_j == pytest.approx(wrench[5] * 2 * dt)
        arrays = drain.substep_forces.arrays
        assert arrays["rolling_work_j"][0] == summary.rolling_work_j
        assert arrays["spin_work_j"][0] == summary.spin_work_j
        accumulator.close()
