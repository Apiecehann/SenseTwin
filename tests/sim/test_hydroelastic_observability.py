"""Compare CUDA hydroelastic collision faces and solved MJWarp points."""

import newton
import numpy as np
import pytest
import warp as wp
from newton.geometry import HydroelasticSDF


DT = 0.002
CAPACITY = 256


def _scene(observe):
    builder = newton.ModelBuilder()
    builder.default_shape_cfg = builder.ShapeConfig(
        is_hydroelastic=True, sdf_max_resolution=32
    )
    builder.add_shape_box(body=-1, hx=0.1, hy=0.1, hz=0.1)
    pose = wp.transform(wp.vec3(0.0, 0.0, 0.197), wp.quat_identity())
    body = builder.add_body(xform=pose)
    builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device="cuda:0")
    config = HydroelasticSDF.Config(output_contact_surface=observe)
    pipeline = newton.CollisionPipeline(
        model,
        rigid_contact_max=CAPACITY,
        reduce_contacts=True,
        deterministic=True,
        sdf_hydroelastic_config=config,
    )
    return model, pipeline


def _surface_count(pipeline):
    data = pipeline.hydroelastic_sdf.get_contact_surface()
    count = int(data.face_contact_count.numpy()[0])
    assert 0 < count <= data.max_num_face_contacts
    vertices = data.contact_surface_point.numpy()[:3 * count]
    assert np.isfinite(vertices).all()
    assert np.isfinite(data.contact_surface_depth.numpy()[:count]).all()
    pairs = data.contact_surface_shape_pair.numpy()[:count]
    assert (np.sort(pairs, axis=1) == [0, 1]).all()
    return count


def _verify(model, solved, before, after, faces, live_count):
    count = int(solved.rigid_contact_count.numpy()[0])
    assert 0 < count == live_count < faces
    a = solved.rigid_contact_shape0.numpy()[:count]
    b = solved.rigid_contact_shape1.numpy()[:count]
    assert (np.sort(np.column_stack((a, b)), axis=1) == [0, 1]).all()
    assert np.isfinite(solved.rigid_contact_point0.numpy()[:count]).all()
    assert np.isfinite(solved.rigid_contact_point1.numpy()[:count]).all()
    wrench = solved.force.numpy()[:count]
    assert np.isfinite(wrench).all()
    forces = wrench[:, :3]
    impulse = np.where(a[:, None] == 1, forces, -forces).sum(axis=0) * DT
    assert impulse[2] > 0
    gravity = model.gravity.numpy().reshape(-1, 3)[0]
    dv = after.body_qd.numpy()[0, :3] - before.body_qd.numpy()[0, :3]
    momentum = model.body_mass.numpy()[0] * (dv - gravity * DT)
    print(f"{faces=} {count=} {impulse=} {momentum=}")
    np.testing.assert_allclose(impulse, momentum, atol=1e-6, rtol=1e-5)


def _trace(observe):
    model, pipeline = _scene(observe)
    live = pipeline.contacts()
    if observe:
        model.request_contact_attributes("force")
        solved = pipeline.contacts()
    solver = newton.solvers.SolverMuJoCo(
        model,
        use_mujoco_cpu=False,
        use_mujoco_contacts=False,
        nconmax=CAPACITY,
        njmax=CAPACITY * 8,
    )
    before, after = model.state(), model.state()
    pipeline.collide(before, live)
    count = int(live.rigid_contact_count.numpy()[0])
    assert 0 < count < CAPACITY
    solver.step(before, after, model.control(), live, DT)
    if observe:
        faces = _surface_count(pipeline)
        solver.update_contacts(solved, before)
        _verify(model, solved, before, after, faces, count)
    return np.hstack((after.body_q.numpy(), after.body_qd.numpy()))


def test_hydroelastic_observation_preserves_motion():
    if not wp.is_cuda_available():
        pytest.skip("Texture SDFs require CUDA")
    with wp.ScopedDevice("cuda:0"):
        np.testing.assert_allclose(_trace(False), _trace(True), atol=1e-6)
