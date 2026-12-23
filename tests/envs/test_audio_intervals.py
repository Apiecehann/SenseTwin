"""Control and publication counts at the actual eager manager boundary."""

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from sensetwin.envs.sim2real_bench.audio_intervals import (
    Intervals, Refine, control_frame,
)
from sensetwin.envs.sim2real_bench.interval_manager import (
    NewtonIntervalManager,
)
from sensetwin.envs.sim2real_bench.interval_reaction import Reaction
from tests.sim.test_newton_trials import (
    DT, FINE, Publication, Scene, _same,
)


def manager_for(scene, calls):
    class Actuator:
        def step(self, state, control, dt, *, swap_state):
            calls.append("actuate")

    class Manager(NewtonIntervalManager):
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

    scene.state_0 = scene.state
    return Manager


def environment(scene, plan):
    calls = []
    sim = SimpleNamespace(
        physics_manager=manager_for(scene, calls),
        get_physics_step_count=lambda: 3,
    )
    cfg = SimpleNamespace(benchmark_intervals=plan, sim=SimpleNamespace(dt=DT))
    return SimpleNamespace(cfg=cfg, sim=sim, calls=calls)


def advance(env):
    with control_frame(env):
        env.sim.physics_manager._simulate_full()


pytestmark = pytest.mark.skipif(
    not wp.is_cuda_available(), reason="MJWarp requires CUDA",
)


def refine(env, candidate, stage):
    if not candidate.attempt:
        raise Refine(FINE, "contact transition")


def test_refinement_keeps_actuation_and_observation_clocks():
    scene = Scene()
    env = environment(scene, Intervals(refine, 1))
    advance(env)
    assert env.calls == ["actuate", "force", "force", "observe"]
    assert scene.solver._step == 4
    a, b = env.accepted_intervals
    assert (a.start, b.start) == (3*DT, 4*DT)
    assert tuple(row.dt for row in a.motion) == FINE
    np.testing.assert_array_equal(
        b.motion[0].before.pose, a.motion[-1].after.pose,
    )
    direct = Scene()
    direct.direct(0.)
    direct.direct(0.)
    np.testing.assert_array_equal(
        direct.state.body_q.numpy(), b.motion[-1].after.pose,
    )


def test_record_only():
    env = environment(Scene(), Intervals())
    advance(env)
    a, b = env.accepted_intervals
    assert a.attempt == b.attempt == 0
    assert len(a.motion) == len(b.motion) == 1


def test_measured_contact_rebuilt_after_refinement():
    from sensetwin.sensors.audio.pbr_engine.physics.contact_field import (
        ContactField, Law, Panel, Path,
    )

    field = ContactField(Law(1.e7, 1., (.5, .25)))
    results = []

    def audit(env, candidate, stage):
        rows = candidate.motion
        pressure = -sum(x.impulses.linear[:, 2].sum() for x in rows) / DT

        def sample(u, v):
            return Path(
                [[.4 + u, v, 0]], np.eye(3), [[0, 0, -pressure / 1.e7]],
                [[0, 0, 0]], np.eye(3),
            )

        pair = (1, 0)
        bounds = (-.25, .25, -1., 1.)
        surface = Panel(0., DT, pair, bounds, sample)
        results.append(candidate.contact(stage, field, [surface], pair))
        refine(env, candidate, stage)

    scene = Scene()
    scene.state.body_f.zero_()
    env = environment(scene, Intervals(audit, 1))
    with control_frame(env):
        manager = env.sim.physics_manager
        manager.interval_frame.solve(manager, DT)
    coarse, fine = results
    assert coarse.linear_ns[2] != fine.linear_ns[2]
    assert field._state.storage == fine.closing_j


def test_refused_or_timed_out_retry():
    for seconds, retries, failure in (
        (None, 0, ArithmeticError), (0., 1, TimeoutError),
    ):
        scene = Scene()
        env = environment(scene, Intervals(refine, retries, seconds))
        with control_frame(env):
            frame = env.sim.physics_manager.interval_frame
            opening = scene.snapshot()
            with pytest.raises(failure):
                frame.solve(env.sim.physics_manager, DT)
            _same(scene.snapshot(), opening)
            assert not env.accepted_intervals


def test_partial_publication_restores_every_participant():
    def fail():
        raise ArithmeticError("late audit")

    first = Publication()
    second = Publication(fail)

    def audit(env, candidate, stage):
        refine(env, candidate, stage)
        stage(first)
        stage(second)

    scene = Scene()
    env = environment(scene, Intervals(audit, 1))
    opening = scene.snapshot()
    with control_frame(env):
        manager = env.sim.physics_manager
        with pytest.raises(ArithmeticError, match="late audit"):
            manager.interval_frame.solve(manager, DT)
    assert not any((first.values, second.values, env.accepted_intervals))
    _same(scene.snapshot(), opening)


def test_refuse_two_owners():
    def audit(env, candidate, stage):
        load = Reaction((0, 1), (np.ones(6),))
        raise Refine((DT,), "recoil", load)

    env = environment(Scene(), Intervals(audit, 1))
    with pytest.raises(ValueError, match="already owns"):
        advance(env)
    assert not env.accepted_intervals


def test_invalid_input_rolls_back():
    def audit(env, candidate, stage):
        raise ValueError("invalid material input")

    scene = Scene()
    env = environment(scene, Intervals(audit))
    opening = scene.snapshot()
    with control_frame(env):
        manager = env.sim.physics_manager
        with pytest.raises(ValueError, match="invalid material"):
            manager.interval_frame.solve(manager, DT)
    _same(scene.snapshot(), opening)
    assert not env.accepted_intervals


def test_late_audit_releases_pending_audio():
    from sensetwin.sensors.audio.pbr_engine.physics.contact_field import (
        ContactField, Law, Panel, Path,
    )

    field = ContactField(Law(1., 1., (.5, .25)))
    opening_field = field._state

    def sample(u, v):
        return Path(
            [[u, v, 0]], np.eye(3), [[0, 0, -1]], [[0, 0, 0]], np.eye(3),
        )

    def audit(env, candidate, stage):
        refine(env, candidate, stage)
        surface = Panel(0., DT, (1, 0), (0., 1., 0., 1.), sample)
        stage(field.trial([surface], token=candidate.motion))
        clock[0] += 2.

    clock = [0.]
    scene = Scene()
    env = environment(scene, Intervals(audit, 1, 1.))
    opening = scene.snapshot()
    with control_frame(env):
        manager = env.sim.physics_manager
        frame = manager.interval_frame
        frame.budget.clock = lambda: clock[0]
        with pytest.raises(TimeoutError):
            frame.solve(manager, DT)
    _same(scene.snapshot(), opening)
    assert field._pending is None
    assert field._state is opening_field
    assert not env.accepted_intervals


def first_interval(env, candidate, stage):
    if not candidate.attempt and not env.accepted_intervals:
        half = candidate.motion[0].dt / 2
        raise Refine((half, half), "check first impact")


@pytest.mark.parametrize("task", [
    "aud_04_spatula_scrape", "aud_05_bimanual_ukulele_tuning",
])
def test_actual_control_frame(task):
    from sensetwin.envs.sim2real_bench import benchmark_env_class

    env = benchmark_env_class().from_task_id(
        task, intervals=Intervals(first_interval, 1),
        include_cameras=False, tactile_type="none",
    )
    try:
        env.reset(seed=42)
        env.advance()
        rows = env.accepted_intervals
        assert len(rows) == env.cfg.decimation * env.task.physics_substeps
        assert len(rows[0].motion) == 2
        assert all(row.attempt == 0 for row in rows[1:])
        np.testing.assert_array_equal(
            rows[1].motion[0].before.pose, rows[0].motion[-1].after.pose,
        )
    finally:
        env.close()
