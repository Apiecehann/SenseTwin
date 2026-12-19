"""Check native MJWarp evidence against an isolated sliding sphere."""

import os
from types import SimpleNamespace

import newton
import numpy as np
import pytest
import warp as wp

from sensetwin.sim.backends.newton_solver_diagnostics import (
    _jacobian, diagnose_point, quadratic_comparison,
)
from tests.sim.test_contact_observability import DT


def test_sparse_jacobian_uses_row_addresses():
    def array(values):
        return wp.array(np.array(values), device="cpu")

    efc = SimpleNamespace(
        J=array([[[8., 0., 1., -2., 99.]]]),
        J_rowadr=array([[2, 0, 4]]),
        J_rownnz=array([[2, 1, 1]]),
        J_colind=array([[[1, 0, 0, 2, 0]]]),
    )
    data = SimpleNamespace(efc=efc, qvel=np.empty((1, 3)))
    np.testing.assert_array_equal(
        _jacobian(data, 0, 2), [[1., 0., -2.], [0., 8., 0.]])


def _sphere():
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    pose = wp.transform(wp.vec3(0.0, 0.0, 0.099), wp.quat_identity())
    body = builder.add_body(xform=pose)
    builder.add_shape_sphere(body=body, radius=0.1)
    model = builder.finalize(device="cpu")
    model.request_contact_attributes("force")
    return model


@pytest.fixture
def slide():
    with wp.ScopedDevice("cpu"):
        model = _sphere()
        solver = newton.solvers.SolverMuJoCo(
            model, cone="elliptic", use_mujoco_contacts=False,
            nconmax=16, njmax=64,
        )
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=32)
        live = pipeline.contacts()
        solved = pipeline.contacts()
        before, after = model.state(), model.state()
        before.joint_qd.assign([2., 0., 0., 0., 0., 0.])
        newton.eval_fk(model, before.joint_q, before.joint_qd, before)
        pipeline.collide(before, live)
        solver.step(before, after, model.control(), live, DT)
        solver.update_contacts(solved, before)
        assert solved.rigid_contact_count.numpy()[0] == 1
        yield solver, solved, model, after.body_qd.numpy()[0].astype(float)


def test_sliding_coulomb_contact(slide):
    solver, solved, model, final = slide
    point = diagnose_point(solver, solved, 0, DT)
    np.testing.assert_array_equal(point.rows, [0, 1, 2])
    np.testing.assert_allclose(point.export_error, 0, atol=1e-8)
    np.testing.assert_allclose(point.velocity, [0, 0, -2], atol=1e-8)
    assert point.iterations > 0
    normal, lateral, drag = point.impulse
    assert drag == pytest.approx(normal, rel=1e-6)
    assert normal > 0
    assert lateral == pytest.approx(0, abs=1e-7)
    mass = float(model.body_mass.numpy()[0])
    inertia = 0.4 * mass * 0.1 ** 2
    arm = 0.0995
    inverse = 1 / mass + arm ** 2 / inertia
    np.testing.assert_allclose(
        point.inverse_inertia, np.diag([1 / mass, inverse, inverse]),
        rtol=1e-6, atol=1e-8)
    slip = final[0] - arm * final[4]
    assert slip > 0
    np.testing.assert_allclose(
        point.post_projection, [final[2], 0, -slip], atol=1e-6)
    gravity = mass * DT * float(model.gravity.numpy()[0, 2])
    expected = np.array([-drag, 0, normal, 0, arm * drag, 0])
    np.testing.assert_allclose(point.constraint_impulse, expected, atol=2e-6)
    np.testing.assert_allclose(point.assembly_error, 0, atol=2e-6)
    np.testing.assert_allclose(point.dynamics_error, 0, atol=2e-6)
    momentum = np.r_[mass * final[:3], inertia * final[3:]]
    delta = momentum - [2 * mass, 0, gravity, 0, 0, 0]
    np.testing.assert_allclose(delta, expected, atol=2e-6)
    kinetic_change = momentum @ final / 2 - 2 * mass
    work = point.midpoint_work.sum() + gravity * final[2] / 2
    assert kinetic_change == pytest.approx(work, abs=3e-6)


def test_stale_point_rejected(slide):
    solver, solved, _, _ = slide
    with pytest.raises(ValueError, match="outside live"):
        diagnose_point(solver, solved, 1, DT)
    with pytest.raises(ValueError, match="quadratic"):
        quadratic_comparison(solver, 0, DT)


class _Captured(Exception):
    """Exit collection before rendering or draining the incomplete step."""


def _capture_pair(solver, contacts, dt):
    count = int(contacts.rigid_contact_count.numpy()[0])
    first = contacts.rigid_contact_shape0.numpy()[:count]
    second = contacts.rigid_contact_shape1.numpy()[:count]
    pair = np.flatnonzero((first == 72) & (second == 75))
    addresses = solver.mjw_data.contact.efc_address.numpy()
    return [
        diagnose_point(solver, contacts, i, dt)
        for i in pair if addresses[i, 0] >= 0
    ]


def _interior_comparison(solver, dt):
    result = quadratic_comparison(solver, 0, dt)
    data = solver.mjw_data
    count = int(data.nacon.numpy()[0])
    addresses = data.contact.efc_address.numpy()[:count, :3]
    np.testing.assert_array_equal(
        np.sort(addresses.ravel()), np.arange(1, len(result.force)))
    assert data.efc.type.numpy()[0, 0] == 0
    np.testing.assert_array_equal(data.efc.type.numpy()[0, addresses], 7)
    force = result.force[addresses]
    mu = data.contact.friction.numpy()[:count, :2]
    if not np.all(np.linalg.norm(force[:, 1:] / mu, axis=1) < force[:, 0]):
        return None
    np.testing.assert_allclose(result.residual, 0, atol=1e-9)
    return result


def _check_quadratic(solver, points, dt):
    result = _interior_comparison(solver, dt)
    assert result is not None
    work = np.sum([result.work[p.rows] for p in points], axis=0)
    print("Frozen quadratic normal and tangent work (J)", work)
    assert work[0] < 0
    assert np.isfinite(work).all()


def _observe(monkeypatch, samples):
    from sensetwin.sim.backends import newton_contact_snapshot as snapshot

    manager = snapshot.resolve_symbol("NewtonManager")[0]
    recorder = manager.automatic_contact_recorder
    solver = snapshot._rigid_solver(manager)
    capture = recorder.capture

    def record(contacts, before, dt, **kwargs):
        capture(contacts, before, dt, **kwargs)
        samples.append(_capture_pair(solver, contacts, dt))
        if len(samples) == 7:
            _check_quadratic(solver, samples[-1], dt)
            raise _Captured

    monkeypatch.setattr(recorder, "capture", record)


def _collide(monkeypatch, tmp_path, samples, observe=_observe, factor=1):
    from scripts import collect_setup
    from scripts.collect import build_parser, run_collection

    configure = collect_setup._configure_task

    def eager(*args, **kwargs):
        cfg = configure(*args, **kwargs)
        cfg.sim.physics.use_cuda_graph = False
        cfg.sim.dt /= factor
        cfg.decimation *= factor
        return cfg

    monkeypatch.setattr(collect_setup, "_configure_task", eager)
    args = build_parser().parse_args([
        "--task", "SenseTwin-Sonic-Collide-v0",
        "--controller", "audio_collide", "--episodes", "1",
        "--seed", "42", "--max-steps", "540", "--robot", "franka_panda",
        "--no-tactile", "--audio-renderer", "pbr", "--out", str(tmp_path),
    ])
    setup = collect_setup.prepare_collection(args)
    try:
        observe(monkeypatch, samples)
        with pytest.raises(_Captured):
            run_collection(setup)
    finally:
        setup.env.close()


@pytest.mark.skipif(
    os.environ.get("SENSETWIN_SOLVER_DIAGNOSTICS") != "1",
    reason="requires Collide assets and CUDA",
)
def test_collide_native_rows(monkeypatch, tmp_path):
    samples = []
    _collide(monkeypatch, tmp_path, samples)
    points = samples[6]
    assert len(points) == 4
    for point in points:
        np.testing.assert_allclose(point.export_error, 0, atol=1e-11)
        print(point)
    work = np.sum([p.midpoint_work for p in points], axis=0)
    print("Native normal and tangent work (J)", work)
    assert work[0] < 0
    assert np.isfinite(work).all()
