"""Motion and signed world impulses over a private Newton partition."""

from dataclasses import dataclass

import newton
import numpy as np


def _read(array):
    values = np.array(array, dtype=float, copy=True)
    if not np.isfinite(values).all():
        raise ArithmeticError("nonfinite Newton trial evidence")
    values.setflags(write=False)
    return values


@dataclass(frozen=True, eq=False)
class Motion:
    pose: np.ndarray
    twist: np.ndarray

    @classmethod
    def capture(cls, state):
        return cls(_read(state.body_q.numpy()), _read(state.body_qd.numpy()))


@dataclass(frozen=True, eq=False)
class Impulses:
    """World impulse on shape0 and total moment about the world origin."""

    shape0: np.ndarray
    shape1: np.ndarray
    position: np.ndarray
    normal: np.ndarray
    linear: np.ndarray
    couple: np.ndarray
    angular: np.ndarray


@dataclass(frozen=True, eq=False)
class Interval:
    """Times are offsets from the opening solver step, in seconds."""

    start: float
    dt: float
    before: Motion
    after: Motion
    impulses: Impulses


def _buffer(solver):
    return newton.Contacts(
        rigid_contact_max=solver.mjw_data.naconmax,
        soft_contact_max=0,
        device=solver.model.device,
        requested_attributes={"force"},
    )


def _shapes(field, n):
    ids = field.numpy()[:n].copy()
    if np.any(ids < 0):
        raise ArithmeticError("unmapped Newton contact")
    ids.setflags(write=False)
    return ids


def _impulses(solve, buffer, dt):
    data = solve.solver.mjw_data
    n = int(data.nacon.numpy()[0])
    if not 0 <= n <= data.naconmax or np.any(data.nefc.numpy() > data.njmax):
        raise OverflowError("MJWarp contact or constraint overflow")
    solve.solver.update_contacts(buffer, solve.state)
    pos = _read(data.contact.pos.numpy()[:n])
    wrench = _read(buffer.force.numpy()[:n]) * dt
    linear, couple = wrench[:, :3], wrench[:, 3:]
    return Impulses(
        _shapes(buffer.rigid_contact_shape0, n),
        _shapes(buffer.rigid_contact_shape1, n),
        pos, _read(buffer.rigid_contact_normal.numpy()[:n]),
        _read(linear), _read(couple), _read(np.cross(pos, linear) + couple),
    )


def _apply(state, base, reaction, start, dt, motion):
    if reaction is None:
        return
    # World forces and torques at the COM. Reapply the same sampled
    # controls for the whole interval, replacing only the reaction.
    wrench = _read(reaction(start, dt, motion))
    if wrench.shape != base.shape:
        raise ValueError("expected one world wrench per Newton body")
    with np.errstate(over="raise"):
        state.body_f.assign(_read(base + wrench).astype(np.float32))


def _advance(solve, buffer, before, start, dt):
    count = solve.contacts.rigid_contact_count.numpy()[0]
    limit = min(
        solve.contacts.rigid_contact_max, solve.solver.mjw_data.naconmax,
    )
    if not 0 <= count <= limit:
        raise OverflowError("Newton contact overflow")
    state = solve.state
    solve.solver.step(state, state, solve.control, solve.contacts, dt)
    return Interval(
        start, dt, before, Motion.capture(state),
        _impulses(solve, buffer, dt),
    )


def integrate(solve, partition, reaction, check):
    state = solve.state
    base = state.body_f.numpy().copy()
    buffer = _buffer(solve.solver)
    motion = Motion.capture(state)
    start = 0.0
    intervals = []
    for dt in partition:
        if intervals:
            solve.pipeline.collide(state, solve.contacts)
        _apply(state, base, reaction, start, dt, motion)
        check()
        interval = _advance(solve, buffer, motion, start, dt)
        check()
        intervals.append(interval)
        motion = interval.after
        start += dt
    state.body_f.assign(base)
    return tuple(intervals)
