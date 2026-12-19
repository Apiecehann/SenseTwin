"""Probe public Newton contact evidence on CPU without scene assets."""

from dataclasses import fields

import newton
import numpy as np
import pytest
import warp as wp
from newton.geometry import HydroelasticSDF


DT = 0.002


@pytest.fixture(autouse=True)
def cpu_device():
    with wp.ScopedDevice("cpu"):
        yield


def _box(builder, height):
    pose = wp.transform(wp.vec3(0.0, 0.0, height), wp.quat_identity())
    body = builder.add_body(xform=pose)
    builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1)


def _rigid():
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    _box(builder, 0.099)
    return builder.finalize(device="cpu")


def _mjwarp(model):
    return newton.solvers.SolverMuJoCo(
        model,
        use_mujoco_cpu=False,
        use_mujoco_contacts=False,
        nconmax=16,
        njmax=64,
    )


def _check_impulse(model, solved, before, after):
    count = int(solved.rigid_contact_count.numpy()[0])
    assert count == 4
    np.testing.assert_array_equal(solved.rigid_contact_shape0.numpy()[:4], 0)
    np.testing.assert_array_equal(solved.rigid_contact_shape1.numpy()[:4], 1)
    ground_forces = solved.force.numpy()[:count, :3]
    assert np.all(ground_forces[:, 2] < 0)
    mass = model.body_mass.numpy()[0]
    gravity = model.gravity.numpy().reshape(-1, 3)[0]
    dv = after.body_qd.numpy()[0, :3] - before.body_qd.numpy()[0, :3]
    np.testing.assert_allclose(
        -ground_forces.sum(axis=0) * DT,
        mass * (dv - gravity * DT),
        atol=1e-6,
    )


def _observer(model, pipeline, observe):
    if not observe:
        return None
    model.request_contact_attributes("force")
    return pipeline.contacts()


def _rigid_trace(observe):
    model = _rigid()
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=32)
    live = pipeline.contacts()
    solved = _observer(model, pipeline, observe)
    solver = _mjwarp(model)
    before, after = model.state(), model.state()
    trace = []
    for _ in range(3):
        pipeline.collide(before, live)
        assert live.rigid_contact_count.numpy()[0] == 4
        solver.step(before, after, model.control(), live, DT)
        if solved is not None:
            solver.update_contacts(solved, before)
            _check_impulse(model, solved, before, after)
        trace.append(np.hstack((after.body_q.numpy(), after.body_qd.numpy())))
        before, after = after, before
    return np.stack(trace)


def test_rigid_observation_preserves_motion():
    np.testing.assert_array_equal(_rigid_trace(False), _rigid_trace(True))


def test_collision_overflow_is_visible_before_solve():
    model = _rigid()
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=1)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    assert contacts.rigid_contact_count.numpy()[0] == 4
    assert contacts.rigid_contact_max == 1


def test_solved_buffer_too_small():
    model = _rigid()
    model.request_contact_attributes("force")
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=32)
    live = pipeline.contacts()
    small = newton.CollisionPipeline(model, rigid_contact_max=1).contacts()
    solver = _mjwarp(model)
    state = model.state()
    pipeline.collide(state, live)
    solver.step(state, model.state(), model.control(), live, DT)
    with pytest.raises(ValueError, match="exceeds contacts.rigid_contact_max"):
        solver.update_contacts(small, state)


def _particles():
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    for x in (0.0, 0.1):
        builder.add_particle(
            wp.vec3(x, 0.0, 0.009), wp.vec3(0.2, 0.0, 0.0), 0.1, radius=0.01
        )
    builder.color()
    return builder.finalize(device="cpu")


def test_soft_collision_overflow():
    model = _particles()
    pipeline = newton.CollisionPipeline(model, soft_contact_max=1)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    assert contacts.soft_contact_count.numpy()[0] == 2
    assert contacts.soft_contact_max == 1


def _vbd_trace(observe):
    model = _particles()
    if observe:
        model.request_contact_attributes("force")
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverVBD(model)
    before, after = model.state(), model.state()
    pipeline.collide(before, contacts)
    assert contacts.soft_contact_count.numpy()[0] == 2
    initial = before.particle_qd.numpy().copy()
    solver.step(before, after, model.control(), contacts, DT)
    velocity = after.particle_qd.numpy()
    assert np.all(velocity[:, 0] < initial[:, 0])
    if observe:
        np.testing.assert_array_equal(contacts.force.numpy(), 0)
        with pytest.raises(NotImplementedError):
            solver.update_contacts(contacts, before)
    return np.hstack((after.particle_q.numpy(), velocity))


def test_vbd_motion_without_published_soft_forces():
    np.testing.assert_array_equal(_vbd_trace(False), _vbd_trace(True))


def test_hydroelastic_surface_and_cpu_limit():
    data = HydroelasticSDF.ContactSurfaceData
    surface = {field.name for field in fields(data)}
    assert surface == {
        "contact_surface_point",
        "contact_surface_depth",
        "contact_surface_shape_pair",
        "face_contact_count",
        "max_num_face_contacts",
    }
    builder = newton.ModelBuilder()
    builder.default_shape_cfg = builder.ShapeConfig(
        is_hydroelastic=True, sdf_max_resolution=32
    )
    builder.add_shape_box(body=-1, hx=0.1, hy=0.1, hz=0.1)
    _box(builder, 0.199)
    with pytest.raises(ValueError, match="texture SDFs requires a CUDA"):
        builder.finalize(device="cpu")
