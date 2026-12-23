"""Match signed pair impulses on the original physical interval."""

from dataclasses import dataclass

import numpy as np

from ..linear_response import _snapshot, _vector


class Mismatch(ArithmeticError):
    def __init__(self, linear, angular):
        self.linear = _snapshot(linear)
        self.angular = _snapshot(angular)
        super().__init__(f"impulse residuals {linear} N s, {angular} N m s")


def _signed(data, a, b):
    forward = (data.shape0 == a) & (data.shape1 == b)
    reverse = (data.shape0 == b) & (data.shape1 == a)
    sign = forward.astype(float)-reverse.astype(float)
    rows = np.stack((data.linear, data.angular, data.couple))
    return _snapshot(sign @ rows)


def _couple_power(value, spin):
    if spin is None:
        if np.any(value):
            raise ValueError("couple requires conjugate angular velocity")
        return 0.
    return value @ _vector(spin, 3)


def _checked(interval, duration, a, b):
    if interval.start != duration or interval.dt <= 0:
        raise ValueError("noncontiguous measured intervals")
    return _signed(interval.impulses, a, b)


@dataclass(frozen=True, eq=False)
class Target:
    """World-origin total moment already includes the free couple.

    Relative angular velocities supplied to from_intervals must be
    impulse-conjugate, A minus B, in world radians per second.
    """

    duration: float
    linear: np.ndarray
    angular: np.ndarray
    couple: np.ndarray
    couple_work_j: float
    pair: tuple
    linear_tol: float = 1.e-7
    angular_tol: float = 1.e-7

    def __post_init__(self):
        for key in ("linear", "angular", "couple"):
            object.__setattr__(self, key, _vector(getattr(self, key), 3))
        limits = [self.duration, self.linear_tol, self.angular_tol]
        _snapshot([*limits, self.couple_work_j])
        if min(limits) <= 0 or self.pair[0] == self.pair[1]:
            raise ValueError("invalid target")

    @classmethod
    def from_intervals(cls, intervals, a, b, spin=None, **limits):
        """spin(interval) returns the conjugate relative angular velocity."""
        total = np.zeros((3, 3))
        duration = work = 0.
        for interval in intervals:
            row = _checked(interval, duration, a, b)
            total += row
            rate = None if spin is None else spin(interval)
            work += _couple_power(row[2], rate)
            duration += interval.dt
        return cls(duration, *total, work, (a, b), **limits)

    def _scope(self, panels):
        if any(p.pair != self.pair for p in panels):
            raise ValueError("wrong measured contact pair")
        elapsed = panels[-1].end-panels[0].start
        if not np.isclose(elapsed, self.duration, atol=0, rtol=1.e-12):
            raise ValueError("wrong measured interval")

    def verify(self, panels, integral):
        self._scope(panels)
        linear = integral[:3]-self.linear
        angular = integral[3:6]+self.couple-self.angular
        errors = np.linalg.norm(linear), np.linalg.norm(angular)
        if max(errors[0]/self.linear_tol, errors[1]/self.angular_tol) > 1:
            raise Mismatch(linear, angular)
        return _snapshot([linear, angular])
