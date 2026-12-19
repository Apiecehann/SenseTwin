"""Isolate contact frame error from downstream arithmetic in Collide."""

import os
from types import SimpleNamespace

import newton
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sensetwin.sim.backends import newton_contact_snapshot as snapshot
from sensetwin.sim.backends.newton_solver_diagnostics import _mass
from tests.sim.test_newton_solver_diagnostics import (
    _Captured, _capture_pair, _collide,
)
from tests.sim.test_newton_timestep import _inputs, _settings


def _bottom(model, q):
    assert model.shape_type.numpy()[72] == newton.GeoType.BOX
    scale = model.shape_scale.numpy()
    for i in (72, 75):
        np.testing.assert_array_equal(
            model.shape_transform.numpy()[i], [0, 0, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(q[12:16], [1, 0, 0, 0])
    np.testing.assert_array_equal(q[-4:], [1, 0, 0, 0])
    assert q[11] + scale[72, 2] == 0
    mesh = np.asarray(model.shape_source[75].vertices).reshape(-1, 3)
    vertices = mesh.astype(float) * scale[75]
    face = vertices[vertices[:, 2] == vertices[:, 2].min()]
    assert face.shape == (4, 3)
    assert face[0, 2] + q[-5] == 0
    assert np.all(abs(face[:, :2] + q[-7:-5] - q[9:11]) < scale[72, :2])
    print("Bottom vertices (m)", face)
    return face


def _projection(points, frame):
    # Express world up in the observed contact coordinates.
    up = frame[:, 2] / np.linalg.norm(frame[:, 2])
    sine = np.linalg.norm(up[1:])
    if not sine:
        return
    axis = up[1:] / sine
    impulse = np.array([p.impulse for p in points])
    speed = np.array([
        (p.velocity + p.post_projection) / 2 for p in points
    ])
    pn, pt = impulse[:, 0], impulse[:, 1:] @ axis
    vn, vt = speed[:, 0], speed[:, 1:] @ axis
    # New tangential projector minus old in the plane of both normals.
    diagonal = sine ** 2 * (pn @ vn - pt @ vt)
    cross = sine * up[0] * (pn @ vt + pt @ vn)
    bound = abs(diagonal) + abs(cross)
    print("Tilt sine, fixed-state change J, bound J",
          sine, diagonal - cross, bound)


def _native(points, dt, frame):
    if not points:
        return 0., 0.
    assert np.all(frame == frame[0])
    _projection(points, frame[0])
    impulse = np.array([p.impulse[1:] for p in points])
    speed = np.array([
        (p.velocity + p.post_projection)[1:] / 2 for p in points
    ])
    # Separate coherent motion from cancelling internal traction.
    mean = speed.mean(axis=0)
    bound = np.linalg.norm(impulse.sum(axis=0)) * np.linalg.norm(mean)
    bound += np.linalg.norm(impulse) * np.linalg.norm(speed - mean)
    work = (impulse * speed).sum()
    print("Native J, bound J, net N, mean m/s", work, bound,
          impulse.sum(axis=0) / dt, mean)
    assert abs(work) <= bound
    return work, bound


def _sample(solver, contacts, dt, q):
    data = solver.mjw_data
    contact = data.contact
    n = int(data.nacon.numpy()[0])
    ids, = np.where(contacts.rigid_contact_shape1.numpy()[:n] == 75)
    assert len(ids) == 4
    assert np.all(contacts.rigid_contact_shape0.numpy()[ids] == 72)
    points = _capture_pair(solver, contacts, dt)
    frame = contact.frame.numpy()[ids].astype(float)
    gap = contact.dist.numpy()[ids].astype(float)
    print("Normal, gap (m), loaded points", frame[0, 0], gap, len(points))
    assert len(points) == np.count_nonzero(gap < 0)
    assert np.all(data.qfrc_applied.numpy()[0, -6:] == 0)
    return SimpleNamespace(
        frame=frame, gap=gap, arm=contact.pos.numpy()[ids] - q[-7:-4],
        mass=_mass(solver.mjw_model, data, 0)[-6:, -6:],
        smooth=data.qfrc_smooth.numpy()[0, -6:].astype(float),
        reference=contact.solref.numpy()[ids[0]].astype(float),
        friction_time=float(contact.solreffriction.numpy()[ids[0], 0]),
        impedance=contact.solimp.numpy()[ids[0]].astype(float),
        mu=contact.friction.numpy()[ids, :2].astype(float),
        dt=float(np.float32(dt)), native=_native(points, dt, frame),
        velocity=data.qvel.numpy()[0, -6:].astype(float),
    )


def _observe(monkeypatch, samples):
    manager = snapshot.resolve_symbol("NewtonManager")[0]
    recorder = manager.automatic_contact_recorder
    solver = snapshot._rigid_solver(manager)
    commands = _inputs(monkeypatch, solver)
    capture = recorder.capture
    step = solver._mujoco_warp_step
    state = SimpleNamespace()

    def pre():
        data = solver.mjw_data
        state.q = data.qpos.numpy()[0].astype(float)
        if not samples:
            state.face = _bottom(solver.model, state.q)
            assert np.all(data.qvel.numpy()[0, -6:] == 0)
        step()

    def record(contacts, before, dt, **kwargs):
        capture(contacts, before, dt, **kwargs)
        sample = _sample(solver, contacts, dt, state.q)
        sample.face = state.face
        samples.append(sample)
        if len(samples) == 7:
            settings = _settings(solver, dt)
            assert settings["refsafe"]
            print("Settings, commands", settings, sorted(commands))
            raise _Captured

    monkeypatch.setattr(solver, "_mujoco_warp_step", pre)
    monkeypatch.setattr(recorder, "capture", record)


def _law(sample, gap, velocity):
    low, high, width, mid, power = sample.impedance
    assert (mid, power) == (0.5, 2.)
    assert np.all(abs(gap) < width * mid)
    normal, ratio = sample.reference
    assert sample.friction_time < 2 * sample.dt < normal
    impedance = low + (high - low) * 2 * (gap / width) ** 2
    weight = impedance / (1 - impedance) * sample.mass[0, 0]
    weights = np.outer(weight, [1, 1000, 1000])
    friction = 2 * sample.dt
    ref = -velocity.reshape(4, 3) * 2 / high / [normal, friction, friction]
    ref[:, 0] -= impedance * gap / (normal * ratio * high) ** 2
    return weights.ravel(), ref.ravel()


def _solve(sample, gap, arm, frame, velocity):
    if np.all(gap >= 0):
        return np.linalg.solve(sample.mass, sample.smooth), 0.
    assert np.all(gap < 0)
    torque = np.cross(arm[:, None], frame)
    jac = np.concatenate([frame, torque], axis=2).reshape(12, 6)
    pre = jac @ velocity
    weight, ref = _law(sample, gap, pre)
    hessian = sample.mass + jac.T @ (weight[:, None] * jac)
    rhs = sample.smooth + jac.T @ (weight * ref)
    acc = np.linalg.solve(hessian, rhs)
    force = ((ref - jac @ acc) * weight).reshape(4, 3)
    shear = np.linalg.norm(force[:, 1:] / sample.mu, axis=1)
    assert np.all(shear < force[:, 0])
    slip = pre.reshape(4, 3)[:, 1:]
    mid = slip + sample.dt / 2 * (jac @ acc).reshape(4, 3)[:, 1:]
    work = sample.dt * (force[:, 1:] * mid).sum()
    print("FP64 J, net N, pre m/s", work, force.sum(axis=0), slip.mean(0))
    return acc, work


def _manifold(sample, height, rotation, geometry):
    if not geometry:
        return sample.arm, sample.gap
    arm = rotation.apply(sample.face)
    gap = arm[:, 2] + height
    arm[:, 2] -= gap / 2
    return arm, gap


def _replay(samples, level=False, geometry=False):
    velocity = np.zeros(6)
    height = -samples[0].face[0, 2]
    rotation = Rotation.identity()
    work = []
    for sample in samples:
        frame = sample.frame.copy()
        arm, gap = _manifold(sample, height, rotation, geometry)
        if level:
            frame[:] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        acc, energy = _solve(sample, gap, arm, frame, velocity)
        work.append(energy)
        velocity += sample.dt * acc
        height += sample.dt * velocity[2]
        delta = Rotation.from_rotvec(sample.dt * velocity[3:])
        rotation = delta * rotation
        print("Post velocity difference", velocity - sample.velocity)
    print("Level, recomputed geometry, J", level, geometry, work)
    return np.array(work)


@pytest.mark.skipif(
    os.environ.get("SENSETWIN_FP_ORIGIN") != "1",
    reason="requires Collide assets and CUDA",
)
def test_origin(monkeypatch, tmp_path):
    samples = []
    _collide(monkeypatch, tmp_path, samples, _observe)
    replay = _replay(samples)
    level = _replay(samples, level=True)
    ideal = _replay(samples, level=True, geometry=True)
    assert np.isfinite([replay, level, ideal]).all()
    assert np.linalg.norm(ideal) < np.linalg.norm(replay)
    assert abs(level[-1]) < abs(replay[-1])
