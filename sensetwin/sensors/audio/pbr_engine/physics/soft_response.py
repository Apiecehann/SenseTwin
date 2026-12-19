"""Passive patch response in square-root joule coordinates."""

from dataclasses import dataclass
from math import copysign, cos, exp, expm1, fsum, inf, isfinite, pi, sin, sqrt
from typing import NamedTuple

from .prefix_balance import Modal, Work


def energy(x):
    if not 0 <= x < inf:
        raise ValueError("invalid patch energy")
    return x


def positive(*values):
    if not all(0 < x < inf for x in values):
        raise ValueError("missing positive patch measurement")


@dataclass(frozen=True, slots=True)
class Fracture:
    new_area_m2: float
    released_j: float

    def __post_init__(self):
        positive(self.new_area_m2, self.released_j)


@dataclass(frozen=True, slots=True)
class Slip:
    ordinal: int
    distance_m: float
    vibration_j: float

    def amplitude(self, point):
        if point.status == "normal_only":
            raise ValueError("missing tangential evidence")
        available = max(0., -point.signed_work_j[1])
        if energy(self.vibration_j) > available:
            raise ValueError("local slide work exceeded")
        _direction(self.distance_m, available)
        return _direction(self.distance_m, self.vibration_j)


@dataclass(frozen=True, slots=True)
class Motion:
    compression_j: float
    slips: tuple[Slip, ...]
    strain_change: float
    strain_work_j: float
    release_j: float
    fracture: Fracture | None = None

    def __post_init__(self):
        energy(self.compression_j)
        energy(self.release_j)
        energy(self.strain_work_j)
        _direction(self.strain_change, self.strain_work_j)
        if self.fracture is not None and not isinstance(
                self.fracture, Fracture):
            raise ValueError("missing fracture evidence")


def _direction(delta, work):
    if not isfinite(delta):
        raise ValueError("missing local motion")
    if work and not delta:
        raise ValueError("work without motion")
    return copysign(sqrt(work), delta)


def _slip(points, slips):
    if tuple(p.ordinal for p in points) != tuple(s.ordinal for s in slips):
        raise ValueError("missing or misaligned local slip")
    drives = [s.amplitude(p) for p, s in zip(points, slips)]
    total = fsum(s.vibration_j for s in slips)
    # Project onto a uniform patch mode, losing unresolved counter-motion.
    return fsum(drives) / sqrt(max(1, len(drives))), total


class Channels(NamedTuple):
    slip: float
    strain: float
    release: float
    fracture: float


def drives(points, motion, opening_j):
    if motion.release_j > max(0., opening_j - motion.compression_j):
        raise ValueError("release exceeds unloading")
    slip, work = _slip(points, motion.slips)
    strain = _direction(motion.strain_change, motion.strain_work_j)
    fracture = motion.fracture
    crack = fracture.released_j if fracture else 0.
    normal = fsum((motion.strain_work_j, motion.release_j, crack))
    inputs = Channels(slip, strain, -sqrt(motion.release_j), sqrt(crack))
    return inputs, Work(normal, work)


@dataclass(frozen=True, slots=True)
class Mode:
    frequency_hz: float
    intrinsic_s_inv: float
    radiation_s_inv: float

    def __post_init__(self):
        positive(self.frequency_hz, self.intrinsic_s_inv,
                 self.radiation_s_inv)


class Wave(NamedTuple):
    state: complex
    loss_j: float
    amplitude: float


def _port(rate, dt):
    return exp(-rate * dt), sqrt(-expm1(-2 * rate * dt))


def _wave(mode, dt, state, drive):
    phase = 2 * pi * mode.frequency_hz * dt
    if not 0 < phase < pi:
        raise ValueError("unresolved patch mode")
    rotated = state * complex(cos(phase), sin(phase))
    keep, exchange = _port(mode.intrinsic_s_inv, dt)
    velocity = keep * rotated.real + exchange * drive
    loss = keep * drive - exchange * rotated.real
    keep, emit = _port(mode.radiation_s_inv, dt)
    closing = complex(keep * velocity, rotated.imag)
    return Wave(closing, loss*loss, emit * velocity)


REST = (0j,) * 4


def stored(states):
    return energy(fsum(abs(z)**2 for z in states))


def advance(mode, dt, states, inputs, work, interaction):
    waves = tuple(_wave(mode, dt, z, x)
                  for z, x in zip(states, inputs, strict=True))
    closing = tuple(w.state for w in waves)
    output = Channels(*(w.amplitude for w in waves))
    loss = fsum(w.loss_j for w in waves)
    loss += max(0., work.friction_j - inputs.slip**2)
    sources = ((interaction, work),) if any(work) else ()
    modal = Modal(stored(closing), stored(output), loss, sources)
    return closing, modal, output
