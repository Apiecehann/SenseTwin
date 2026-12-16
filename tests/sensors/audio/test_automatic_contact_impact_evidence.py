"""Macro-local closing and momentum evidence contracts."""
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from sensetwin.sensors.audio.automatic_contact_impact_macro import (
    aggregate_macro_evidence, impact_speed, measured_closing_speed,
    single_macro_impulse,
)


@dataclass(frozen=True)
class _Candidate:
    shape_pair: tuple[int, int]
    macro_release_s: float | None
    closing_speed_m_s: float
    momentum_impulse_ns: float | None = None


def _candidate(pair=(0, 1), release=0.1, speed=0.0):
    return _Candidate(pair, release, speed)


def _contribution(pair=(0, 1), first=2, impulse=0.03):
    return SimpleNamespace(
        shape_pair=pair, first_substep=first, normal_impulse_ns=impulse)


def test_measured_closing_speed_ignores_negative_relative_speed():
    candidate = SimpleNamespace(
        closing_speed_m_s=0.0, relative_normal_speed_m_s=-0.3)
    assert measured_closing_speed(candidate) == 0.0


def test_macro_aggregation_shares_closing_only_with_same_shape_pair():
    candidates = (
        _candidate(pair=(0, 1), speed=0.01),
        _candidate(pair=(2, 3), speed=0.02),
        _candidate(pair=(0, 1), speed=0.04),
    )
    result = aggregate_macro_evidence(candidates, 0.08)
    assert tuple(item.closing_speed_m_s for item in result) == (
        0.04, 0.02, 0.04)
    assert tuple(item.momentum_impulse_ns for item in result) == (0.08,) * 3


def test_macro_aggregation_does_not_share_across_macro_releases():
    candidates = (
        _candidate(release=0.1, speed=0.01),
        _candidate(release=0.2, speed=0.04),
    )
    result = aggregate_macro_evidence(candidates)
    assert tuple(item.closing_speed_m_s for item in result) == (0.01, 0.04)
    assert tuple(item.momentum_impulse_ns for item in result) == (None, None)


def test_single_macro_impulse_sums_each_representative_shape_pair_once():
    contributions = (
        _contribution(pair=(0, 1), impulse=0.03),
        _contribution(pair=(0, 1), impulse=0.03),
        _contribution(pair=(2, 3), impulse=0.05),
        _contribution(pair=(4, 5), first=3, impulse=0.7),
    )
    assert single_macro_impulse(contributions, 1, 2) == pytest.approx(0.08)


@pytest.mark.parametrize("macro_count", (0, 2))
def test_multi_or_missing_macro_has_no_allocated_momentum_impulse(macro_count):
    assert single_macro_impulse((_contribution(),), macro_count, 2) is None


def test_missing_representative_impulse_is_not_replaced_by_later_impulse():
    contributions = (_contribution(first=3, impulse=0.03),)
    assert single_macro_impulse(contributions, 1, 2) is None


def test_impact_speed_prefers_directed_measured_closing():
    candidate = SimpleNamespace(
        closing_speed_m_s=0.2, relative_normal_speed_m_s=-0.3,
        impulse_ns=0.02)
    assert impact_speed(candidate, 0.1) == pytest.approx((
        0.2, "measured_relative_speed"))


def test_impact_speed_fallback_remains_explicit_when_called_directly():
    candidate = SimpleNamespace(
        closing_speed_m_s=0.0, relative_normal_speed_m_s=-0.3,
        impulse_ns=0.02)
    assert impact_speed(candidate, 0.1) == pytest.approx((
        0.2, "rise_impulse_reduced_mass"))
