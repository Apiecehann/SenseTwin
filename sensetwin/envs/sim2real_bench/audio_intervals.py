"""Control-frame coordination for reversible physical audio trials."""

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, replace
from typing import Callable


@dataclass(frozen=True)
class Intervals:
    """Record motion or audit(env, candidate, stage) before adoption.

    Stage each participant immediately after its trial. Its commit(motion)
    receives the original Newton tuple. rollback() undoes even a partial
    commit. Raise Refine to discard this candidate and request a new one.
    """

    audit: Callable | None = None
    retries: int = 0
    seconds: float | None = None

    def __post_init__(self):
        if type(self.retries) is not int or self.retries < 0:
            raise ValueError("expected nonnegative integer retry limit")


@dataclass(frozen=True, eq=False)
class Candidate:
    start: float
    motion: tuple
    attempt: int
    reaction: object = None
    work_j: float = 0.

    def contact(self, stage, field, panels, pair, *, spin=None):
        """Rebuild a Newton-owned pair on this proposal's physical clock."""
        from sensetwin.sensors.audio.pbr_engine.physics.contact_field import (
            Target,
        )

        if self.reaction is not None:
            if set(self.reaction.pair) == set(pair):
                raise ValueError("feedback pair has no Newton target")
        target = Target.from_intervals(self.motion, *pair, spin=spin)
        trial = field.trial(panels, target, token=self.motion)
        return stage(trial).result


class Refine(ArithmeticError):
    def __init__(self, durations, reason, reaction=None):
        super().__init__(reason)
        self.durations = tuple(durations)
        self.reaction = reaction


class _Publication:
    def __init__(self, candidate, records):
        self.candidate = candidate
        self.records = records
        self.pending = []
        self.undo = ExitStack()

    def stage(self, participant):
        self.undo.callback(participant.rollback)
        self.pending.append(participant)
        return participant

    def commit(self, motion):
        for participant in self.pending:
            participant.commit(motion)
        self.records.append(self.candidate)
        self.undo.callback(self.records.pop)

    def rollback(self):
        self.undo.close()


def _audit(env, candidate, audit):
    publish = _Publication(candidate, env.accepted_intervals)
    try:
        if audit is not None:
            audit(env, candidate, publish.stage)
    except BaseException:
        publish.rollback()
        raise
    return publish


def _run(step, manager, durations, reaction, start, index):
    if reaction is None:
        return Candidate(start, step.run(durations), index)
    loads = reaction.bind(manager, durations)
    motion = step.run(durations, loads)
    return Candidate(start, motion, index, reaction, loads.work(motion))


class Frame:
    def __init__(self, env, plan):
        from sensetwin.sim.backends.newton_trials import FrameBudget

        self.env = env
        self.plan = plan
        self.budget = FrameBudget(plan.seconds, enabled=plan.retries > 0)
        self.start = env.sim.get_physics_step_count() * env.cfg.sim.dt
        env.accepted_intervals = []

    def solve(self, manager, dt):
        from sensetwin.sim.backends.newton_trials import NewtonTrials

        history = []
        try:
            with NewtonTrials.from_manager(manager, self.budget) as step:
                self._solve(step, manager, dt, history)
        except Exception as exc:
            exc.add_note(f"Newton interval {self.start:g}s + {dt:g}s")
            exc.add_note(f"partitions and failed criteria {history}")
            raise
        self.start += dt

    def _solve(self, step, manager, dt, history):
        durations, reaction = (dt,), None
        for index in range(self.plan.retries + 1):
            trial = _run(step, manager, durations, reaction, self.start, index)
            try:
                pub = _audit(self.env, trial, self.plan.audit)
            except Refine as request:
                history.append((durations, str(request)))
                durations, reaction = request.durations, request.reaction
                continue
            _commit(step, trial, pub)
            return
        raise ArithmeticError(f"Newton refinement unavailable {history}")


def _commit(step, trial, pub):
    try:
        step.commit(trial.motion, pub)
    except BaseException:
        # A deadline can also pass before Newton calls the participant.
        pub.rollback()
        raise


@contextmanager
def control_frame(env):
    plan = getattr(env.cfg, "benchmark_intervals", None)
    if plan is None:
        yield
        return
    # IsaacLab can expose a lazy string proxy for the manager class.
    manager = env.sim.physics_manager._step_solver.__self__
    if getattr(env, "_automatic_contact_recorder", None) is not None:
        raise ValueError("fixed-rate recorder incompatible with trials")
    _check_manager(manager)
    manager.interval_frame = Frame(env, plan)
    try:
        yield
    finally:
        manager.interval_frame = None


def _check_manager(manager):
    from .interval_manager import NewtonIntervalManager

    if not issubclass(manager, NewtonIntervalManager):
        raise RuntimeError("missing eager interval manager")
    if manager.interval_frame is not None:
        raise RuntimeError("nested Newton frames")


def configure(cfg, plan):
    if plan is None:
        return
    _validate_task(cfg)
    physics = cfg.sim.physics
    manager = __package__ + ".interval_manager:NewtonIntervalManager"
    cfg.benchmark_intervals = plan
    cfg.sim.physics = replace(
        physics, class_type=None, use_cuda_graph=False,
        solver_cfg=replace(physics.solver_cfg, class_type=manager),
    )


def _validate_task(cfg):
    from .aud04_assets import TASK_ID
    from .aud05_capture import TASK

    if cfg.benchmark_task.task_id not in (TASK_ID, TASK):
        raise ValueError("interval coordination requires A04 or A05")
    physics = cfg.sim.physics
    base = "isaaclab_newton.physics.mjwarp_manager:NewtonMJWarpManager"
    if physics.class_type != base:
        raise ValueError("expected standard Newton MJWarp manager")
