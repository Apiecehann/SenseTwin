"""Map Newton contact impulses onto authored acoustic support ports."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

from sensetwin.sim.backends.newton_contact_force import NewtonContactTrace
from .pbr_engine.core.contact_force import MeasuredContactPreload
from .pbr_engine.physics.group.model import GroupObject

Point = tuple[float, float, float]
Rotation = tuple[Point, Point, Point]
_TOLERANCE = 1.0e-6


@dataclass(frozen=True)
class GroupFrame:
    """Affine mapping from Newton world coordinates to the group frame."""

    origin_world_m: Point = (0.0, 0.0, 0.0)
    world_to_group_rotation: Rotation | None = None

    def point(self, value: Point) -> Point:
        local = tuple(item - origin
                      for item, origin in zip(value, self.origin_world_m))
        return self.vector(local)

    def vector(self, value: Point) -> Point:
        if self.world_to_group_rotation is None:
            return tuple(float(item) for item in value)
        return tuple(
            sum(row[column] * value[column] for column in range(3))
            for row in self.world_to_group_rotation
        )


@dataclass(frozen=True)
class _Support:
    member: str
    ref: str
    position: Point
    normal: Point


@dataclass
class _Accumulator:
    port_a: str
    port_b: str
    position: Point
    support_normal: Point
    impulse: Point
    torque_impulse: Point


def measured_preloads(
    objects: tuple[GroupObject, ...],
    trace: NewtonContactTrace,
    *,
    event_time_s: float,
    physics_tick_s: float,
    world: int,
    shape_members: Mapping[int, str],
    capture_radius_m: float,
    frame: GroupFrame | None = None,
) -> tuple[MeasuredContactPreload, ...]:
    """Average one complete pre-event physics tick per support port."""
    tick = _positive(physics_tick_s, "physics_tick_s")
    radius = _positive(capture_radius_m, "capture_radius_m")
    start, end = _tick_window(event_time_s, tick)
    samples = _window_samples(trace, start, end, tick, world)
    found = _mapped(samples, objects, shape_members, radius, frame)
    return _finish(found, start, end)


def _tick_window(event_time_s, tick):
    if not math.isfinite(event_time_s) or event_time_s < tick:
        raise ValueError("event_time_s needs a complete preceding tick")
    end = math.floor(event_time_s / tick) * tick
    return end - tick, end


def _window_samples(trace, start, end, tick, world):
    samples = tuple(
        sample for sample in trace.samples
        if sample.world == world
        and start - _TOLERANCE <= sample.time_s < end - _TOLERANCE
    )
    if not samples:
        raise ValueError("pre-event tick contains no contact samples")
    _check_steps(samples, end, tick)
    return samples


def _check_steps(samples, end, tick):
    dt = samples[0].duration_s
    expected = _expected_steps(tick, dt)
    needed = set(range(round(end / dt) - expected, round(end / dt)))
    present = {sample.step_index for sample in samples}
    if not needed.issubset(present):
        raise ValueError("pre-event tick has missing contact substeps")


def _expected_steps(tick, dt):
    expected = round(tick / dt)
    if expected <= 0 or not math.isclose(expected * dt, tick,
                                         rel_tol=1.0e-6, abs_tol=1.0e-12):
        raise ValueError("physics tick is not an integer number of substeps")
    return expected


def _mapped(samples, objects, shape_members, radius, frame):
    supports = _supports(objects)
    found: dict[tuple[str, str], _Accumulator] = {}
    for sample in samples:
        _accumulate(sample, supports, shape_members, radius, frame, found)
    return found


def _finish(found, start, end):
    if not found:
        raise ValueError("pre-event tick contains no mapped support contacts")
    return tuple(_preload(value, start, end)
                 for _, value in sorted(found.items()))


def _supports(objects):
    found = []
    for member in objects:
        for ref in member.spec.support_ports:
            element_id, _, port_id = ref.rpartition(".")
            element = _element(member, element_id)
            port = _port(element, port_id)
            found.append(_Support(
                member.id, f"{member.id}.{ref}",
                member.pose.apply(port.position),
                _unit(member.pose.apply_normal(port.normal)),
            ))
    return tuple(found)


def _element(member, element_id):
    for element in member.spec.elements:
        if element.id == element_id:
            return element
    raise ValueError(f"Unknown support element {element_id!r}")


def _port(element, port_id):
    for port in element.ports:
        if port.id == port_id:
            return port
    raise ValueError(f"Unknown support port {port_id!r}")


def _accumulate(sample, supports, shape_members, radius, frame, found):
    members = _contact_members(sample, shape_members)
    if members is None:
        return
    pair = _port_pair(sample, supports, *members, radius, frame)
    if pair is None:
        raise ValueError("group contact maps to no support-port pair")
    first, second = pair
    impulse, torque = _wrench_on_second(sample, frame)
    key = first.ref, second.ref
    row = found.setdefault(key, _Accumulator(
        first.ref, second.ref, second.position, second.normal,
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
    row.impulse = _add(row.impulse, impulse)
    row.torque_impulse = _add(row.torque_impulse, torque)


def _contact_members(sample, shape_members):
    first = shape_members.get(sample.shape0)
    second = shape_members.get(sample.shape1)
    if first is None or second is None or first == second:
        return None
    return first, second


def _port_pair(sample, supports, member0, member1, radius, frame):
    mapping = _frame(frame)
    midpoint = mapping.point(sample.midpoint_world_m)
    normal = _unit(mapping.vector(sample.normal_a_to_b))
    firsts = [item for item in supports if item.member == member0]
    seconds = [item for item in supports if item.member == member1]
    return _single_match(_matches(firsts, seconds, midpoint, normal, radius))


def _matches(firsts, seconds, midpoint, normal, radius):
    return tuple(
        (first, second) for first in firsts for second in seconds
        if _port_match(first, second, midpoint, normal, radius)
    )


def _port_match(first, second, midpoint, normal, radius):
    return (_near(first.position, midpoint, radius)
            and _near(second.position, midpoint, radius)
            and _aligned(first.normal, normal)
            and _aligned(second.normal, normal))


def _single_match(matches):
    if len(matches) > 1:
        raise ValueError("contact maps to multiple support-port pairs")
    return matches[0] if matches else None


def _wrench_on_second(sample, frame):
    mapping = _frame(frame)
    impulse = _negate(mapping.vector(sample.impulse_on_body0_ns))
    contact = mapping.point(sample.midpoint_world_m)
    couple = _negate(mapping.vector(sample.torque_impulse_on_body0_nms))
    return impulse, _add(couple, _cross(contact, impulse))


def _negate(value):
    return tuple(-item for item in value)


def _cross(first, second):
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _preload(row, start, end):
    duration = end - start
    force = tuple(item / duration for item in row.impulse)
    normal = tuple(-item for item in row.support_normal)
    if sum(item * direction for item, direction in zip(force, normal)) < 0.0:
        normal = tuple(-item for item in normal)
    if sum(item * direction for item, direction in zip(force, normal)) <= 0.0:
        raise ValueError(f"Contact {row.port_a!r} has no compressive pre-load")
    return MeasuredContactPreload(
        row.port_a, row.port_b, row.position, normal, row.impulse,
        row.torque_impulse, duration, start, end,
        source="newton_substep_impulse")


def _near(first, second, radius):
    return math.dist(first, second) <= radius


def _aligned(first, second):
    return abs(sum(a * b for a, b in zip(first, second))) >= 1.0 - _TOLERANCE


def _add(first, second):
    return tuple(a + b for a, b in zip(first, second))


def _unit(value):
    norm = math.sqrt(sum(item * item for item in value))
    if norm <= 0.0:
        raise ValueError("contact normal must be non-zero")
    return tuple(item / norm for item in value)


def _positive(value, name):
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _frame(value):
    return value if value is not None else GroupFrame()
