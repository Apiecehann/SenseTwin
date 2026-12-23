"""Fixed-point agreement between a CPU pick and a pure acoustic trial."""

from dataclasses import dataclass
from math import isfinite
from typing import Callable

import numpy as np

from .newton_pick import FreePick, Motion, Vector, vector


@dataclass(frozen=True)
class Load:
    """World force on string, application point and signed port work."""

    force: Vector
    point: Vector
    work: float
    successor: object
    resolved: bool = True


Trial = Callable[[object, Motion, Motion, float], Load]


@dataclass(frozen=True)
class FeedbackResult:
    motion: Motion
    load: Load
    attempts: int
    motion_error: float
    work_error: float


class UnresolvedInterval(RuntimeError):
    """Neither clock advanced within the supplied iteration budget."""


def port_work(opening, closing, dt, force, point):
    """Calculate work into the acoustic port for one constant force."""
    arm = vector(point) - opening.position
    speed = closing.velocity + np.cross(closing.angular, arm)
    return float(vector(force) @ speed) * dt


def _coordinates(motion):
    return np.array((
        *motion.position, *motion.orientation,
        *motion.velocity, *motion.angular,
    ))


def _compare(opening, guess, actual, load, dt, attempt):
    delta = _coordinates(actual) - _coordinates(guess)
    work = port_work(opening, actual, dt, load.force, load.point)
    return FeedbackResult(
        actual, load, attempt, float(np.max(np.abs(delta))),
        abs(work - load.work),
    )


def _accept(result, motion_tol, work_tol):
    return (
        result.load.resolved
        and result.motion_error <= motion_tol
        and result.work_error <= work_tol
    )


def _attempt(pick, guess, load, dt, attempt, motion_tol, work_tol):
    actual = pick.trial(dt, load.force, load.point)
    try:
        result = _compare(pick.motion, guess, actual, load, dt, attempt)
        if _accept(result, motion_tol, work_tol):
            pick.commit(actual, load.successor)
            return result, True
    except BaseException:
        pick.discard(actual)
        raise
    pick.discard(actual)
    return result, False


def _validate(*tolerances):
    if not all(isfinite(x) and x >= 0 for x in tolerances):
        raise ValueError("invalid feedback tolerance")


def advance(
    pick: FreePick, dt: float, trial: Trial, *, attempts=16,
    motion_tol=1e-7, work_tol=1e-9,
) -> FeedbackResult:
    """Publish once on convergence. Trial must return immutable successors."""
    _validate(motion_tol, work_tol)
    opening = pick.motion
    guess = pick.trial(dt)
    pick.discard(guess)
    for attempt in range(1, attempts + 1):
        load = trial(pick.acoustic, opening, guess, dt)
        result, accepted = _attempt(
            pick, guess, load, dt, attempt, motion_tol, work_tol,
        )
        if accepted:
            return result
        guess = result.motion
    raise UnresolvedInterval(
        f"unresolved [{opening.time}, {opening.time + dt}] "
        f"after {attempts} attempts"
    )
