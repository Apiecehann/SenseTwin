"""Macro-local measured closing evidence for automatic impacts."""
from dataclasses import replace


def measured_closing_speed(candidate):
    """Return directed first-positive closing evidence, never separation."""
    return max(candidate.closing_speed_m_s,
               candidate.relative_normal_speed_m_s)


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
        closing[key] = max(closing.get(key, 0.0),
                           candidate.closing_speed_m_s)
    return tuple(replace(
        candidate, closing_speed_m_s=closing[
            candidate.macro_release_s, candidate.shape_pair],
        momentum_impulse_ns=normal_impulse_ns)
        for candidate in candidates)


def impact_speed(candidate, mass):
    """Prefer directed measured closing, then expose the impulse fallback."""
    measured = measured_closing_speed(candidate)
    if measured > 0.0:
        return measured, "measured_relative_speed"
    return abs(candidate.impulse_ns) / mass, "rise_impulse_reduced_mass"
