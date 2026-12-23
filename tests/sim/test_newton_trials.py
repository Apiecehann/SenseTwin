"""Real eager MJWarp trials with Newton's external contact pipeline."""

import newton
from newton.solvers import SolverMuJoCo
import numpy as np
import pytest
import warp as wp

from sensetwin.sim.backends.newton_trials import FrameBudget, NewtonTrials


DT = .001
FINE = (.0004, .0006)
LOAD = np.array([[0., 0., 1., 0., .01, 0.]], dtype=np.float32)
EXTRA = np.array([[2., 0., 0., 0., .03, 0.]], dtype=np.float32)


class Scene:
    def __init__(self):
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        pose = wp.transform(wp.vec3(.4, 0, .099), wp.quat_identity())
        body = builder.add_body(xform=pose)
        builder.add_shape_sphere(body=body, radius=.1)
        model = builder.finalize(device="cuda:0")
        self.state = model.state()
        self.control = model.control()
        self.solver = SolverMuJoCo(
            model, use_mujoco_contacts=False, update_data_interval=2,
            njmax=120, nconmax=32, integrator="implicitfast", cone="elliptic",
        )
        self.pipeline = newton.CollisionPipeline(model, rigid_contact_max=128)
        self.contacts = self.pipeline.contacts()
        self.pipeline.collide(self.state, self.contacts)
        self.state.body_f.assign(LOAD)

    def open(self, budget):
        return NewtonTrials(
            self.solver, self.state, self.control, self.contacts,
            self.pipeline, DT, budget,
        )

    def direct(self, reaction):
        for index, dt in enumerate(FINE):
            if index:
                self.pipeline.collide(self.state, self.contacts)
            self.state.body_f.assign(LOAD + reaction)
            self.solver.step(
                self.state, self.state, self.control, self.contacts, dt,
            )
        self.state.body_f.assign(LOAD)

    def snapshot(self):
        s = self.solver
        d = s.mjw_data
        c = self.contacts
        arrays = (
            self.state.body_q, self.state.body_qd, self.state.body_f,
            self.state.joint_q, self.state.joint_qd, self.control.joint_f,
            d.qpos, d.qvel, d.qacc_warmstart, d.xfrc_applied, d.time,
            s.mjw_model.opt.timestep, c.contact_generation,
            c.rigid_contact_count, s._last_contact_generation,
            s._last_nacon_count, d.nacon, d.nefc,
        )
        return [s._step, *(x.numpy().copy() for x in arrays)]


def _same(a, b):
    for one, two in zip(a, b, strict=True):
        np.testing.assert_array_equal(one, two)


@pytest.fixture
def scene():
    if not wp.is_cuda_available():
        pytest.skip("task backend requires CUDA")
    return Scene()


class Publication:
    def __init__(self, action=lambda: None):
        self.values = []
        self.action = action

    def commit(self, result):
        self.values.append(result)
        self.action()

    def rollback(self):
        self.values.pop()


def _check_evidence(fine):
    first, second = fine
    assert second.start == first.dt
    assert second.before is first.after
    row = first.impulses
    assert row.shape0.tolist() == [0]
    assert row.shape1.tolist() == [1]
    assert row.linear[0, 2] < 0.
    np.testing.assert_allclose(
        row.angular, np.cross(row.position, row.linear) + row.couple,
    )
    assert row.angular[0, 1] > 0.


@pytest.mark.parametrize("feedback", [False, True])
def test_coarse_then_fine_equals_direct_across_intervals(scene, feedback):
    other = Scene()
    budget = FrameBudget(enabled=True)
    opening = scene.snapshot()
    output = Publication()
    reaction = (lambda *_: EXTRA) if feedback else None
    extra = EXTRA if feedback else 0.
    with scene.open(budget) as step:
        coarse = step.run((DT,))
        fine = step.run(FINE, reaction)
        _check_evidence(fine)
        _same(opening, scene.snapshot())
        with pytest.raises(RuntimeError, match="stale"):
            step.commit(coarse)
        step.commit(fine, output)
        with pytest.raises(RuntimeError, match="inactive"):
            step.commit(fine, output)
    assert output.values == [fine]
    other.direct(extra)
    _same(scene.snapshot(), other.snapshot())
    with scene.open(budget) as step:
        next_run = step.run(FINE, reaction)
        np.testing.assert_array_equal(
            next_run[0].before.pose, fine[-1].after.pose,
        )
        step.commit(next_run)
    other.direct(extra)
    _same(scene.snapshot(), other.snapshot())


def _fail():
    raise ArithmeticError("joint update failed")


def test_publication_failure_rolls_back_solver_and_observations(scene):
    scene.direct(0.)
    opening = scene.snapshot()
    output = Publication(_fail)
    with scene.open(FrameBudget(enabled=True)) as step:
        with pytest.raises(ArithmeticError):
            step.commit(step.run(FINE), output)
    _same(scene.snapshot(), opening)
    assert not output.values
    assert scene.solver._last_contacts_id == id(
        scene.contacts.contact_generation,
    )


def test_failed_retry_invalidates_coarse_then_can_replay(scene):
    opening = scene.snapshot()

    def reaction(start, *_):
        if start:
            _fail()
        return EXTRA

    with scene.open(FrameBudget(enabled=True)) as step:
        coarse = step.run((DT,))
        with pytest.raises(ArithmeticError):
            step.run(FINE, reaction)
        with pytest.raises(RuntimeError):
            step.commit(coarse)
        _same(scene.snapshot(), opening)
        step.commit(step.run(FINE))
    other = Scene()
    other.direct(0.)
    _same(scene.snapshot(), other.snapshot())


class Clock:
    now = 0.

    def __call__(self):
        return self.now

    def advance(self):
        self.now += 1.


def test_frame_balance_and_late_publication(scene):
    clock = Clock()
    budget = FrameBudget(2., enabled=True, clock=clock)
    with scene.open(budget) as step:
        step.run((DT,))
        clock.advance()
        fine = step.run(FINE)
        clock.advance()
        step.commit(fine)
    assert budget.remaining == 1.
    opening = scene.snapshot()
    output = Publication(clock.advance)
    with scene.open(budget) as step:
        with pytest.raises(TimeoutError):
            step.commit(step.run(FINE), output)
    assert not output.values
    _same(scene.snapshot(), opening)
    assert budget.remaining == 0.
    with scene.open(budget) as step:
        with pytest.raises(TimeoutError):
            step.run(FINE)
    with scene.open(budget) as step:
        step.commit(step.run((DT,)))
    assert scene.solver._step == 3


def test_late_native_return_cannot_be_adopted(scene, monkeypatch):
    clock = Clock()
    original = SolverMuJoCo.step
    opening = scene.snapshot()

    def slow(*args):
        original(*args)
        clock.advance()

    monkeypatch.setattr(SolverMuJoCo, "step", slow)
    budget = FrameBudget(.5, enabled=True, clock=clock)
    with scene.open(budget) as step:
        with pytest.raises(TimeoutError):
            step.run(FINE)
    assert clock.now == 1.
    assert budget.remaining == 0.
    _same(scene.snapshot(), opening)


def test_extra_work_requires_opt_in(scene):
    with scene.open(FrameBudget()) as step:
        with pytest.raises(ValueError):
            step.run((DT / 2,))
        with pytest.raises(RuntimeError, match="disabled"):
            step.run(FINE)
    with scene.open(FrameBudget()) as step:
        step.run((DT,))
        with pytest.raises(RuntimeError, match="disabled"):
            step.run((DT,))
    assert scene.solver._step == 0


def test_eager_manager_samples_actuation_and_observations_once(scene):
    from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager

    calls = []
    budget = FrameBudget(enabled=True)

    class Actuator:
        def step(self, state, control, dt, *, swap_state):
            calls.append("actuate")
            assert dt == 2 * DT
            control.joint_f.fill_(.1)

    class Manager(NewtonMJWarpManager):
        backend = scene
        _solver = scene.solver
        _collision_pipeline = scene.pipeline
        _contacts = scene.contacts
        _needs_collision_pipeline = True
        _use_single_state = True
        _collision_decimation = 0
        _solver_dt = DT
        _num_substeps = 2
        _decimation = 1
        _staged_body_f = wp.empty_like(scene.state.body_f)
        _adapter = Actuator()
        _post_actuator_callbacks = []
        _state_force_callbacks = [lambda state: calls.append("force")]
        _post_step_callbacks = [lambda: calls.append("observe")]
        _report_contacts = False

        @classmethod
        def _step_solver(cls, *args):
            with NewtonTrials.from_manager(cls, budget) as step:
                step.run((DT,))
                step.commit(step.run(FINE))

    scene.state_0 = scene.state
    Manager._simulate_full()
    assert calls == ["actuate", "force", "force", "observe"]
    assert scene.solver._step == 4
    assert not scene.state.body_f.numpy().any()
    np.testing.assert_allclose(scene.control.joint_f.numpy(), .1)
    Manager._graph_capture_pending = True
    with pytest.raises(ValueError, match="eager"):
        NewtonTrials.from_manager(Manager, budget)
