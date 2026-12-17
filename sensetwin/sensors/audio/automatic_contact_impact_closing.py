"""Capture-local pre-contact closing evidence for automatic impacts."""
from dataclasses import replace

from .automatic_contact_geometry import dot, sub, unit
from .automatic_contact_impact_macro import (
    measured_closing_speed, qualification_impulse_ns,
    qualification_peak_force_n,
)
from .automatic_contact_impact_motion import (
    MOMENTUM_TIME_TOLERANCE_S, event_motion_window, pair_members, pair_roles,
)


def precontact_closing(candidate, row, motion, window_s, policy=None):
    """Complete the first onset from measured body-state start motion."""
    if not _eligible(candidate, row, motion, window_s, policy):
        return candidate
    first, second = pair_members(row, motion)
    closing = dot(sub(first.start_v_m_s, second.start_v_m_s),
                  unit(row.normal))
    if closing <= measured_closing_speed(candidate):
        return candidate
    return replace(
        candidate,
        relative_normal_speed_m_s=closing,
        closing_speed_source="measured_body_state_precontact")


def _eligible(candidate, row, motion, window_s, policy):
    if motion is None or not event_motion_window(candidate, motion, window_s):
        return False
    return (_first_in_capture(candidate, row, motion, window_s)
            and _known_members(row, motion)
            and _measured_roles(candidate, row, motion, policy))


def _first_in_capture(candidate, row, motion, window_s):
    start = motion.capture_end_s - window_s
    first = candidate.first_contact_s
    if first <= start + MOMENTUM_TIME_TOLERANCE_S:
        return False
    return abs(first - row.first_contact_s) <= MOMENTUM_TIME_TOLERANCE_S


def _known_members(row, motion):
    members = pair_members(row, motion)
    return all(item is not None and item.source != "unknown"
               for item in members)


def _measured_roles(candidate, row, motion, policy):
    roles = sorted(pair_roles(row, motion))
    if roles == ["actuated", "passive"]:
        return True
    return (roles == ["passive", "passive"] and policy is not None
            and _incomplete_strength(candidate, policy))


def _incomplete_strength(candidate, policy):
    return (qualification_impulse_ns(candidate)
            < policy.impact_normal_impulse_ns
            or qualification_peak_force_n(candidate)
            < policy.impact_peak_force_n)
