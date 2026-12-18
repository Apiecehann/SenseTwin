"""Canonical contact-pair activity samples and relative-motion scoring."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

CONTACT_FORCE_N = 0.25
SLIP_ACTIVITY_M_S = 0.025
ROLL_ACTIVITY_RAD_S = 0.002
ROLL_ACTIVITY_SCALE_RAD_S = 0.04


@dataclass(frozen=True)
class ContactPairSample:
    """One canonical pair observation at a physics-substep boundary."""

    time_s: float
    pair_id: str
    force_n: float
    closing_speed_m_s: float
    slip_speed_m_s: float
    occupied: bool
    valid: bool = True
    rolling_speed_rad_s: float = 0.0


def pair_sample(name, load, time_s, closing, slip, rolling, first=False):
    """Build a validated pair sample with an optional silent baseline."""
    if first:
        closing = 0.0
    values = (load, time_s, closing, slip, rolling)
    if not all(_finite(value) for value in values) or rolling < 0.0:
        return None
    return ContactPairSample(
        float(time_s), name, float(load), closing, slip, bool(load > 0.0),
        rolling_speed_rad_s=rolling,
    )


def activity_score(sample, thresholds=None) -> float:
    """Score current positive-contact sliding and rolling without history."""
    if not _valid_sample(sample):
        return 0.0
    force, slip_limit, roll_limit = _activity_limits(thresholds)
    if not sample.occupied or sample.force_n < force:
        return 0.0
    return max(
        _slip_score(sample, slip_limit), _roll_score(sample, roll_limit),
    )


def _activity_limits(thresholds):
    if thresholds is None:
        return CONTACT_FORCE_N, SLIP_ACTIVITY_M_S, ROLL_ACTIVITY_RAD_S
    return (
        thresholds.contact_force_n,
        thresholds.slip_activity_m_s,
        thresholds.roll_activity_rad_s,
    )


def _slip_score(sample, threshold):
    if sample.slip_speed_m_s <= threshold:
        return 0.0
    return min(1.0, sample.slip_speed_m_s / 0.15)


def _roll_score(sample, threshold):
    if sample.rolling_speed_rad_s <= threshold:
        return 0.0
    return min(1.0, sample.rolling_speed_rad_s / ROLL_ACTIVITY_SCALE_RAD_S)


def _valid_sample(sample) -> bool:
    if not isinstance(sample, ContactPairSample):
        return False
    return _enabled_sample(sample)


def _enabled_sample(sample) -> bool:
    if not sample.valid:
        return False
    return _valid_identity(sample) and _valid_measurements(sample)


def _valid_identity(sample) -> bool:
    if not isinstance(sample.pair_id, str):
        return False
    if not isinstance(sample.occupied, bool):
        return False
    return bool(sample.pair_id.strip()) and sample.time_s >= 0.0


def _valid_measurements(sample) -> bool:
    values = (
        sample.time_s,
        sample.force_n,
        sample.closing_speed_m_s,
        sample.slip_speed_m_s,
        sample.rolling_speed_rad_s,
    )
    if not all(_finite(value) for value in values):
        return False
    if sample.force_n < 0.0 or sample.slip_speed_m_s < 0.0:
        return False
    return sample.rolling_speed_rad_s >= 0.0


def _finite(value: float) -> bool:
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    return math.isfinite(value)
