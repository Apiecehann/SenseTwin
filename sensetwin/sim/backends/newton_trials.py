"""Cooperative rollback at the eager Newton manager's solver boundary."""

from math import fsum, isclose
from time import monotonic

import numpy as np

from .newton_trial_motion import integrate
from .newton_trial_state import Solve


class FrameBudget:
    """A single control frame owns this balance across solver intervals."""

    def __init__(self, seconds=None, *, enabled=False, clock=monotonic):
        if seconds is not None and not 0 <= seconds < float("inf"):
            raise ValueError("invalid Newton refinement budget")
        self.enabled = enabled
        self.clock = clock
        self.remaining = seconds
        self._start = None
        self._active = False

    def _reserve(self):
        if self._active:
            raise RuntimeError("overlapping control-frame intervals")
        self._active = True

    def _begin(self):
        if not self.enabled:
            raise RuntimeError("Newton refinement disabled")
        if self._start is None:
            self._start = self.clock()
        self.check()

    def check(self):
        """Check around additional coordinator work, including native calls."""
        if self._start is None or self.remaining is None:
            return
        if self.clock() - self._start >= self.remaining:
            raise TimeoutError("Newton control-frame budget exhausted")

    def _finish(self):
        if self._start is not None and self.remaining is not None:
            elapsed = self.clock() - self._start
            self.remaining = max(0., self.remaining - elapsed)
        self._start = None
        self._active = False


def _positive(dt):
    limits = np.finfo(np.float32)
    if not limits.tiny <= dt <= limits.max:
        raise ValueError("invalid Newton trial duration")
    return dt


def _partition(durations, dt):
    partition = tuple(_positive(float(x)) for x in durations)
    if not isclose(fsum(partition), dt, rel_tol=1.e-12):
        raise ValueError("partition must span the Newton solver interval")
    return partition


class NewtonTrials:
    """One exclusive, already actuated solver interval.

    Instantiate inside an eager single-state manager's _step_solver.
    Supply the existing state, control and external contacts. The enclosing
    manager still clears forces and publishes its observers once on success.
    """

    def __init__(
        self, solver, state, control, contacts, pipeline, dt, budget,
    ):
        self._live = Solve(solver, state, control, contacts, pipeline)
        self._live.validate()
        self._dt = _positive(float(dt))
        self._budget = budget
        self._opening = None
        self._pending = None
        self._candidate = None
        self._used = False
        self._closed = False

    @classmethod
    def from_manager(cls, manager, budget):
        """Open at the single-state manager's eager solver invocation."""
        if not all((
            manager._use_single_state, manager._needs_collision_pipeline,
        )):
            raise ValueError("expected single-state Newton external contacts")
        if any((manager._graph is not None, manager._graph_capture_pending)):
            raise ValueError("Newton refinement requires eager execution")
        return cls(
            manager._solver, manager.get_state_0(), manager.get_control(),
            manager._contacts, manager._collision_pipeline, manager._solver_dt,
            budget,
        )

    def __enter__(self):
        if self._closed or self._opening is not None:
            raise RuntimeError("Newton interval already entered")
        opening = self._live.fork()
        self._budget._reserve()
        self._opening = opening
        return self

    def __exit__(self, *exc):
        self._close()

    def _close(self):
        if self._closed:
            return
        self._closed = True
        self._candidate = self._pending = self._opening = None
        self._budget._finish()

    def _active(self):
        if self._opening is None:
            raise RuntimeError("inactive Newton interval")

    def run(self, durations, reaction=None):
        """Stage a successor, invalidating all previous proposals.

        reaction(start, dt, motion) returns world wrenches at body COMs.
        Its pair must already be excluded from Newton collision resolution.
        """
        self._active()
        self._pending = self._candidate = None
        partition = _partition(durations, self._dt)
        if self._used or len(partition) > 1:
            self._budget._begin()
        self._used = True
        candidate = self._opening.fork()
        result = integrate(candidate, partition, reaction, self._budget.check)
        self._budget.check()
        self._candidate = candidate
        self._pending = result
        return result

    def commit(self, result, publish=None):
        """Adopt the latest candidate once, with a reversible participant.

        publish.commit(result) may stage external updates. Its rollback()
        must undo partial or complete publication until this call returns.
        """
        self._active()
        if result is None or self._pending is not result:
            raise RuntimeError("stale Newton trial")
        self._pending = None
        try:
            self._budget.check()
            self._adopt(result, publish)
        finally:
            self._close()

    def _adopt(self, result, publish):
        try:
            self._live.adopt(self._candidate)
            self._budget.check()
            if publish is not None:
                self._publish(result, publish)
        except BaseException:
            self._live.adopt(self._opening)
            raise

    def _publish(self, result, publish):
        if not callable(getattr(publish, "rollback", None)):
            raise TypeError("publication requires rollback")
        try:
            publish.commit(result)
            self._budget.check()
        except BaseException:
            publish.rollback()
            raise
