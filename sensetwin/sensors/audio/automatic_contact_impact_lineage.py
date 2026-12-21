"""Measure once per point and link detector output without replay."""
from dataclasses import replace
from math import fsum, isclose, isfinite

from .automatic_contact_solve import with_solves
from .pbr_engine.core.normal_increment import (
    Classification, CompletedStep, NormalCapture, NormalIncrement,
)
from .pbr_engine.physics.admissible_solve import compressive_load


def normal_binding(binding, *, interactions, unloaded=()):
    """Select unowned normal channels by a priori physical eligibility."""
    eligible = frozenset(interactions)
    clock = tuple(replace(step, points=tuple(
        point if point.ordinal in unloaded else _select(point, eligible)
        for point in step.points))
        for step in binding.clock)
    return with_solves(replace(binding, clock=clock))


def _select(point, eligible):
    if point.status == "ignored" and point.interaction in eligible:
        return replace(point, status="normal_only")
    return point


class ImpactCursor:
    """Keep only immutable history needed for one capture of lookahead."""

    def __init__(self):
        self.previous = None

    def advance(self, binding, events=(), *, unloaded=()):
        """Consume automatic strikes in their detector confirmation capture."""
        if not binding.clock:
            raise ValueError("missing completed clock")
        previous = self.previous
        history = _history(previous, binding)
        steps = tuple(_steps(binding, history, unloaded))
        reserved = _reserved(previous)
        links = tuple(_link(event, history + steps, reserved)
                      for event in events)
        result = NormalCapture(binding.sample_index, steps, links)
        self.previous = result
        return result


def _history(previous, binding):
    if previous is None:
        return ()
    if binding.sample_index != previous.sample_index + 1:
        raise ValueError("duplicate or skipped capture")
    return previous.steps


def _reserved(previous):
    if previous is None:
        return set()
    return {key for link in previous.classifications
            for key in link.identities}


def _steps(binding, history, unloaded):
    data = binding.contact_points()
    carry, blocked, end = _opening(binding, history)
    count = 0
    for step in binding.clock:
        _validate(step, end, count)
        points = tuple(_measure(binding, data, step, p, carry, blocked)
                       for p in step.points
                       if p.participates or p.ordinal in unloaded)
        unknown = _unknown(step, carry)
        completed = CompletedStep(step.start_s, step.end_s, points, unknown)
        yield completed
        carry, blocked = _carry(completed)
        count += len(step.points)
        end = step.end_s


def _opening(binding, history):
    if not history:
        return {}, set(), binding.clock[0].start_s
    return *_carry(history[-1]), history[-1].end_s


def _validate(step, end, count):
    if not _same_time(end, step.start_s) or not step.start_s < step.end_s:
        raise ValueError("discontinuous completed clock")
    expected = range(count, count + len(step.points))
    if tuple(p.ordinal for p in step.points) != tuple(expected):
        raise ValueError("missing or duplicate point ordinal")


def _carry(step):
    # Resolve the entire manifold before consuming the first compression.
    known = {i.point.interaction: i.onset_s for i in step.increments}
    blocked = {i.point.interaction for i in step.increments
               if i.impulse_ns > 0. or not i.unloaded_before}
    unknown = dict(step.unknown)
    return unknown | known, blocked | unknown.keys()


def _unknown(step, carry):
    if not step.faults:
        return ()
    identities = {f.interaction for f in step.faults if f.reason != 5}
    return tuple((key, carry.get(key, step.start_s))
                 for key in sorted(identities))


def _measure(binding, data, step, point, carry, blocked):
    index = point.ordinal
    force = data["force_on_body0_world_n"][index]
    normal = data["normal_a_to_b"][index]
    load, _ = compressive_load(force, normal)
    dt = data["duration_s"][step.substep_index]
    impulse = load * float(dt)
    if not isfinite(impulse):
        raise ValueError("invalid measured normal impulse")
    key = point.interaction
    return NormalIncrement(
        binding.sample_index, step.start_s, step.end_s,
        carry.get(key, step.start_s), point, impulse, key not in blocked)


def _link(event, steps, reserved):
    info = getattr(event, "confirmation", None)
    if info is None or not info.rises:
        raise ValueError("missing original impact rise")
    if not _same_time(info.available_s, steps[-1].end_s):
        raise ValueError("wrong impact confirmation capture")
    _check_total((r.impulse_ns for r in info.rises), event.contact.impulse_ns)
    ids = tuple(key for rise in info.rises
                for key in _claims(info, rise, steps, reserved))
    return Classification(info.onset_s, info.available_s, ids)


def _claims(info, rise, steps, reserved):
    pair = info.world, tuple(sorted(rise.shapes))
    first = _edge(steps, info.onset_s, "start_s")
    last = _edge(steps, info.onset_s + rise.duration_s, "end_s")
    totals = []
    for step in steps[first:last + 1]:
        points = tuple(i for i in step.increments
                       if i.point.interaction == pair)
        totals.append(_reserve(points, reserved))
        yield from (i.identity for i in points)
    _check_rise(totals, rise)


def _check_rise(totals, rise):
    if not totals or not totals[0] > 0:
        raise ValueError("missing first positive impulse")
    _check_total(totals, rise.impulse_ns)


def _same_time(a, b):
    return isclose(a, b, rel_tol=1e-13, abs_tol=1e-10)


def _edge(steps, time, field):
    indices = [i for i, step in enumerate(steps)
               if _same_time(getattr(step, field), time)]
    if len(indices) != 1:
        raise ValueError("missing or ambiguous impact boundary")
    return indices[0]


def _reserve(points, reserved):
    if not points:
        raise ValueError("missing measured impact points")
    keys = {i.identity for i in points}
    if not reserved.isdisjoint(keys):
        raise ValueError("duplicate impact claim")
    reserved.update(keys)
    return fsum(i.impulse_ns for i in points)


def _check_total(values, expected):
    # Rise telemetry accumulates at most 256 substeps in float32.
    if not expected > 0 or not isclose(fsum(values), expected, rel_tol=3e-5):
        raise ValueError("inconsistent measured rise impulse")
