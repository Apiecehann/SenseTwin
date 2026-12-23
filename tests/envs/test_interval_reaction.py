"""Distributed contact feeding an isolated Newton body exactly once."""

import newton
from newton.solvers import SolverMuJoCo
import numpy as np
import pytest
import warp as wp

from sensetwin.envs.sim2real_bench.audio_intervals import (
    Intervals, Refine, control_frame,
)
from sensetwin.envs.sim2real_bench.interval_reaction import Reaction
from sensetwin.sensors.audio.pbr_engine.physics.contact_field import (
    ContactField, Law, Panel, Path,
)
from tests.envs.test_audio_intervals import DT, environment

PAIR = (1, 0)
BOUNDS = (.01, .03, -.01, .01)
LAW = Law(1.e7, 1.e6, (0., 0.))


class Free:
    def __init__(self):
        builder = newton.ModelBuilder(gravity=(0., 0., 0.))
        plane = builder.add_ground_plane()
        pose = wp.transform(wp.vec3(0, 0, .099), wp.quat_identity())
        body = builder.add_body(xform=pose)
        sphere = builder.add_shape_sphere(body=body, radius=.1)
        builder.add_shape_collision_filter_pair(sphere, plane)
        model = builder.finalize(device="cuda:0")
        self.state = model.state()
        self.control = model.control()
        self.solver = SolverMuJoCo(
            model, use_mujoco_contacts=False, integrator="implicitfast",
            njmax=120, nconmax=32, cone="elliptic",
        )
        self.pipeline = newton.CollisionPipeline(model, rigid_contact_max=128)
        self.contacts = self.pipeline.contacts()
        self.pipeline.collide(self.state, self.contacts)


def panel(interval):
    center = interval.before.pose[0, :3]
    twist = interval.after.twist[0]
    dt = interval.dt

    def sample(u, v):
        point = np.array([u, v, 0.])
        speed = twist[:3] + np.cross(twist[3:], point - center)
        gap = [0., 0., center[2] - .1]
        return Path(
            [point], np.eye(3), np.zeros((1, 3)),
            [gap, dt * speed], np.eye(3),
        )

    return Panel(0., dt, PAIR, BOUNDS, sample)


class Coupling:
    def __init__(self):
        self.field = ContactField(LAW)
        self.trials = []

    def __call__(self, env, candidate, stage):
        interval, = candidate.motion
        trial = stage(self.field.trial(
            [panel(interval)], token=candidate.motion,
        ))
        result = trial.result
        self.trials.append(result)
        impulse = np.r_[result.linear_ns, result.angular_nms]
        if candidate.reaction is not None:
            error = impulse - candidate.reaction.impulses[0]
            if np.linalg.norm(error) < 1.e-10:
                assert abs(result.imposed_j - candidate.work_j) < 1.e-11
                return
        load = Reaction(PAIR, (impulse,))
        raise Refine((interval.dt,), "inconsistent exchanged work", load)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize("dt", [DT, DT / 2])
def test_recoil_and_power(dt):
    free = Free()
    coupling = Coupling()
    env = environment(free, Intervals(coupling, 8))
    manager = env.sim.physics_manager
    manager._solver_dt = dt
    with control_frame(env):
        manager.interval_frame.solve(manager, dt)
    accepted, = env.accepted_intervals
    interval, = accepted.motion
    assert free.solver._step == 1
    assert interval.impulses.linear.size == 0
    assert accepted.work_j > 0.
    result = coupling.trials[-1]
    assert result.linear_ns[2] < coupling.trials[0].linear_ns[2]
    assert abs(result.closing_j - result.opening_j + accepted.work_j) < 1.e-11
    check_momentum(free, interval, result)


def check_momentum(free, interval, result):
    model = free.solver.model
    mass = model.body_mass.numpy()[0]
    inertia = model.body_inertia.numpy()[0]
    twist = interval.after.twist[0]
    np.testing.assert_allclose(
        mass * twist[:3], result.linear_ns, atol=1.e-9,
    )
    np.testing.assert_allclose(
        inertia @ twist[3:], result.angular_nms, atol=1.e-9,
    )
