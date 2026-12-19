"""Passive midpoint model of a sealed or singly vented air pocket."""

from dataclasses import dataclass
from math import inf, isfinite, pi


def _positive(*values):
    if not all(0 < x < inf for x in values):
        raise ValueError("expected finite positive SI inputs")


def _finite(*values):
    if not all(map(isfinite, values)):
        raise ValueError("nonfinite air state")


@dataclass(frozen=True, slots=True)
class Groove:
    length_m: float
    area_m2: float
    radius_m: float
    resistance_pa_s_m3: float

    def __post_init__(self):
        _positive(self.length_m, self.area_m2, self.radius_m)
        if not 0 <= self.resistance_pa_s_m3 < inf:
            raise ValueError("invalid flow resistance")


@dataclass(frozen=True, slots=True)
class Gap:
    density_kg_m3: float
    sound_speed_m_s: float
    reference_m3: float
    groove: Groove | None

    def __post_init__(self):
        _positive(self.density_kg_m3, self.sound_speed_m_s, self.reference_m3)
        if self.groove is not None and not isinstance(self.groove, Groove):
            raise ValueError("missing groove evidence")

    @property
    def compliance(self):
        return self.reference_m3 / self.density_kg_m3 / self.sound_speed_m_s**2

    @property
    def plug(self):
        g = self.groove
        return self.density_kg_m3 * g.length_m / g.area_m2 if g else 0.

    @property
    def exterior(self):
        g = self.groove
        return self.density_kg_m3 / (4 * pi * g.radius_m) if g else 0.


@dataclass(frozen=True, slots=True)
class Air:
    volume_m3: float
    pressure_pa: float
    flow_m3_s: float
    reactive_m3_s: float

    def __post_init__(self):
        _positive(self.volume_m3)
        _finite(self.pressure_pa, self.flow_m3_s, self.reactive_m3_s)

    def stored_j(self, gap):
        if gap.groove is None and any((self.flow_m3_s, self.reactive_m3_s)):
            raise ValueError("sealed gap has flow")
        return .5 * (
            gap.compliance * self.pressure_pa**2
            + gap.plug * self.flow_m3_s**2
            + gap.exterior * self.reactive_m3_s**2)


@dataclass(frozen=True, slots=True)
class Pulse:
    closing: Air
    opening_j: float
    closing_j: float
    work_j: float
    loss_j: float
    radiated_j: float
    flow_m3_s: float
    mouth_pa: float


def increment(gap: Gap, air: Air, volume_m3: float, dt_s: float) -> Pulse:
    """Hold compression rate constant over the completed interval."""
    _positive(dt_s, volume_m3)
    opening = air.stored_j(gap)
    stroke = air.volume_m3 - volume_m3
    blocked = air.pressure_pa + .5 * stroke / gap.compliance
    q, b, du, loss, wave = _mouth(gap, air, blocked, dt_s)
    p = blocked - .5 * dt_s * q / gap.compliance
    closing = Air(
        volume_m3, 2 * p - air.pressure_pa,
        2 * q - air.flow_m3_s, air.reactive_m3_s + du)
    stored = closing.stored_j(gap)
    work = stroke * p
    _finite(opening, stored, work, loss, wave, q, b)
    return Pulse(closing, opening, stored, work, loss, wave, q, b)


def _mouth(gap, air, blocked, dt):
    g = gap.groove
    if g is None:
        return (0.,) * 5
    h = dt / 2
    resistance = gap.exterior * gap.sound_speed_m_s / g.radius_m
    # Eliminate midpoint reactive flow, then midpoint cavity pressure.
    z = 1 / (1 / resistance + h / gap.exterior)
    inertia = gap.plug / h
    drive = blocked + inertia * air.flow_m3_s + z * air.reactive_m3_s
    q = drive / (inertia + h / gap.compliance + g.resistance_pa_s_m3 + z)
    b = z * (q - air.reactive_m3_s)
    loss = dt * g.resistance_pa_s_m3 * q**2
    return q, b, dt * b / gap.exterior, loss, dt * b**2 / resistance
