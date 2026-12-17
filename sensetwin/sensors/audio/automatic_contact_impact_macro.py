"""Macro-local measured closing evidence for automatic impacts."""
from dataclasses import replace
import math


def measured_closing_speed(candidate):
    """Return directed first-positive closing evidence, never separation."""
    return max(candidate.closing_speed_m_s,
               candidate.relative_normal_speed_m_s)


def closing_evidence(candidate):
    return (measured_closing_speed(candidate),
            getattr(candidate, "closing_speed_source", ""))


def qualification_impulse_ns(candidate):
    """Return macro-qualification impulse without changing event impulse."""
    value = getattr(candidate, "qualification_impulse_ns", None)
    return candidate.rise_impulse_ns if value is None else value


def qualification_peak_force_n(candidate):
    """Return macro-qualification peak without changing event peak."""
    value = getattr(candidate, "qualification_peak_force_n", None)
    return candidate.peak_force_n if value is None else value


def normal_impulse_total(items, ambiguous=()):
    totals = {item.shape_pair: item.normal_impulse_ns for item in items
              if item.normal_impulse_ns is not None
              and item.shape_pair not in ambiguous}
    return sum(totals.values()) if totals else None


def contribution_index(contributions):
    """Index one pass while finding summary totals spanning multiple runs."""
    by_substep = {}
    counts = {}
    ambiguous = set()
    for item in contributions:
        by_substep.setdefault(item.first_substep, []).append(item)
        shape = getattr(item, "shape_pair", None)
        if shape is None:
            continue
        counts[item.shape_pair] = counts.get(item.shape_pair, 0) + 1
        if counts[item.shape_pair] > 1:
            ambiguous.add(item.shape_pair)
    return by_substep, frozenset(ambiguous)


def normal_cosine(run):
    velocity = getattr(run, "post_peak_relative_velocity_m_s", (0.0, 0.0, 0.0))
    speed = math.sqrt(sum(value * value for value in velocity))
    if speed <= 1.0e-12:
        return 0.0
    return abs(sum(a * b for a, b in zip(
        velocity, run.normal_a_to_b))) / speed


def reduced_mass(row):
    if row.static_a:
        return row.mass_b
    if row.static_b:
        return row.mass_a
    return row.mass_a * row.mass_b / (row.mass_a + row.mass_b)


def single_macro_impulse(contributions, macro_count, representative_substep):
    """Sum representative shape pairs' measured impulse for one macro."""
    if macro_count != 1:
        return None
    totals = {item.shape_pair: impulse for item in contributions
              if item.first_substep == representative_substep
              if (impulse := getattr(item, "normal_impulse_ns", None))
              is not None}
    return sum(totals.values()) if totals else None


def aggregate_macro_evidence(candidates, normal_impulse_ns=None):
    """Share measured closing and unambiguous macro impulse evidence."""
    closing = {}
    for candidate in candidates:
        key = candidate.macro_release_s, candidate.shape_pair
        evidence = (candidate.closing_speed_m_s,
                    getattr(candidate, "closing_speed_source", ""))
        previous = closing.get(key)
        if previous is None or evidence[0] > previous[0]:
            closing[key] = evidence
    return tuple(replace(
        candidate, closing_speed_m_s=closing[
            candidate.macro_release_s, candidate.shape_pair][0],
        closing_speed_source=closing[
            candidate.macro_release_s, candidate.shape_pair][1],
        momentum_impulse_ns=normal_impulse_ns)
        for candidate in candidates)


def impact_speed(candidate, mass):
    """Prefer directed measured closing, then expose the impulse fallback."""
    measured = measured_closing_speed(candidate)
    if measured > 0.0:
        return measured, "measured_relative_speed"
    return abs(candidate.impulse_ns) / mass, "rise_impulse_reduced_mass"
