"""Measured contact pre-loads expressed as windowed force impulses."""
from __future__ import annotations

import math
from dataclasses import dataclass

Point = tuple[float, float, float]


class MeasuredPreloadError(ValueError):
    """A measured pre-load that cannot describe a sustained contact."""


@dataclass(frozen=True)
class MeasuredContactPreload:
    """One port pair's average contact load before an event.

    ``normal`` follows the contact-record convention: it points in the
    direction a compressive force acts on ``port_b``. ``impulse_ns`` is the
    force impulse on that same body, and ``torque_impulse_nms`` is its moment
    impulse about the group origin. Dividing by ``duration_s`` gives the
    window-average force and moment without a low-pass filter.
    """

    port_a: str
    port_b: str
    position_m: Point
    normal: Point
    impulse_ns: Point
    torque_impulse_nms: Point
    duration_s: float
    window_start_s: float
    window_end_s: float
    source: str = "newton"

    def __post_init__(self) -> None:
        _identifier(self.port_a, "port_a")
        _identifier(self.port_b, "port_b")
        _identifier(self.source, "source")
        _vector(self.position_m, "position_m")
        _unit(self.normal, "normal")
        _vector(self.impulse_ns, "impulse_ns")
        _vector(self.torque_impulse_nms, "torque_impulse_nms")
        _positive(self.duration_s, "duration_s")
        _window(self.window_start_s, self.window_end_s, self.duration_s)

    @property
    def force_n(self) -> Point:
        """Average force on ``port_b`` over the measurement window."""
        return tuple(value / self.duration_s for value in self.impulse_ns)

    @property
    def torque_nm(self) -> Point:
        """Average moment about the group origin over the window."""
        return tuple(value / self.duration_s
                     for value in self.torque_impulse_nms)

    @property
    def normal_force_n(self) -> float:
        """Compressive normal load, positive when the contact presses."""
        return sum(force * normal
                   for force, normal in zip(self.force_n, self.normal))

    @property
    def friction_force_n(self) -> Point:
        """Tangential force on ``port_b`` over the window."""
        normal = self.normal_force_n
        return tuple(force - normal * direction
                     for force, direction in zip(self.force_n, self.normal))

    @property
    def pair(self) -> tuple[str, str]:
        """The ordered port pair this measurement belongs to."""
        return self.port_a, self.port_b


@dataclass(frozen=True)
class MeasuredSupportPreload:
    """One external support's measured load before an event.

    ``normal`` points in the compressive force direction on the acoustic
    member. The force and group-origin moment impulses describe that same
    member; the external support is a one-ended boundary, not a second port.
    """

    port: str
    position_m: Point
    normal: Point
    impulse_ns: Point
    torque_impulse_nms: Point
    duration_s: float
    window_start_s: float
    window_end_s: float
    source: str = "newton"

    def __post_init__(self) -> None:
        _identifier(self.port, "port")
        _identifier(self.source, "source")
        _vector(self.position_m, "position_m")
        _unit(self.normal, "normal")
        _vector(self.impulse_ns, "impulse_ns")
        _vector(self.torque_impulse_nms, "torque_impulse_nms")
        _positive(self.duration_s, "duration_s")
        _window(self.window_start_s, self.window_end_s, self.duration_s)

    @property
    def force_n(self) -> Point:
        """Average external-support force on the acoustic member."""
        return tuple(value / self.duration_s for value in self.impulse_ns)

    @property
    def torque_nm(self) -> Point:
        """Average moment about the group origin over the window."""
        return tuple(value / self.duration_s
                     for value in self.torque_impulse_nms)

    @property
    def normal_force_n(self) -> float:
        """Compressive normal load, positive when the support presses."""
        return sum(force * normal
                   for force, normal in zip(self.force_n, self.normal))

    @property
    def friction_force_n(self) -> Point:
        """Tangential force on the member over the window."""
        normal = self.normal_force_n
        return tuple(force - normal * direction
                     for force, direction in zip(self.force_n, self.normal))


def _identifier(value: str, where: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise MeasuredPreloadError(f"{where} must be a non-empty string")


def _vector(value: Point, where: str) -> None:
    values = _numbers(value, where)
    if len(values) != 3:
        raise MeasuredPreloadError(f"{where} must contain three numbers")


def _unit(value: Point, where: str) -> None:
    values = _numbers(value, where)
    if len(values) != 3:
        raise MeasuredPreloadError(f"{where} must contain three numbers")
    norm = math.sqrt(sum(item * item for item in values))
    if abs(norm - 1.0) > 1.0e-6:
        raise MeasuredPreloadError(f"{where} must be a unit vector")


def _numbers(value, where: str) -> tuple[float, ...]:
    try:
        values = tuple(float(item) for item in value)
    except (TypeError, ValueError) as error:
        raise MeasuredPreloadError(
            f"{where} must contain finite numbers"
        ) from error
    if not all(math.isfinite(item) for item in values):
        raise MeasuredPreloadError(f"{where} must contain finite numbers")
    return values


def _positive(value: float, where: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise MeasuredPreloadError(f"{where} must be finite and positive")


def _window(start: float, end: float, duration: float) -> None:
    _times(start, end)
    if not math.isclose(end - start, duration, rel_tol=1.0e-9,
                        abs_tol=1.0e-12):
        raise MeasuredPreloadError("duration must equal the window length")


def _times(start: float, end: float) -> None:
    _finite_times(start, end)
    if start < 0.0 or end <= start:
        raise MeasuredPreloadError("window must satisfy 0 <= start < end")


def _finite_times(start: float, end: float) -> None:
    if not math.isfinite(start) or not math.isfinite(end):
        raise MeasuredPreloadError("window times must be finite")
