"""Impact policy thresholds are enforced at the shared detector boundary."""
from types import SimpleNamespace

import pytest

from sensetwin.sensors.audio.automatic_contact_impact_evidence import qualifies
from sensetwin.sensors.audio.automatic_contact_impact_evidence import impact_speed
from tests.sensors.audio.automatic_contact_fixtures import policy


def _candidate(**changes):
    values = dict(
        closing_speed_m_s=0.1, relative_normal_speed_m_s=0.0,
        rise_impulse_ns=0.02, peak_force_n=20.0)
    values.update(changes)
    return SimpleNamespace(**values)


def _row(static_a=False, static_b=False):
    return SimpleNamespace(static_a=static_a, static_b=static_b)


@pytest.mark.parametrize("changes", (
    {"closing_speed_m_s": 0.049},
    {"rise_impulse_ns": 0.0099},
    {"peak_force_n": 9.99},
))
def test_each_policy_threshold_can_reject_an_impact(changes):
    assert not qualifies(_candidate(**changes), _row(), policy())


def test_all_threshold_boundaries_are_inclusive():
    candidate = _candidate(
        closing_speed_m_s=0.05, rise_impulse_ns=0.01, peak_force_n=10.0)
    assert qualifies(candidate, _row(), policy())


def test_policy_changes_are_effective_without_code_changes():
    strict = policy(impact_closing_speed_m_s=0.2,
                    impact_normal_impulse_ns=0.03, impact_peak_force_n=30.0)
    assert not qualifies(_candidate(), _row(), strict)


def test_measured_relative_speed_can_satisfy_speed_threshold():
    candidate = _candidate(
        closing_speed_m_s=0.0, relative_normal_speed_m_s=0.08)
    assert qualifies(candidate, _row(), policy())


def test_static_static_is_always_rejected():
    assert not qualifies(_candidate(), _row(True, True), policy())


def test_impulse_speed_fallback_remains_explicit_when_called_directly():
    candidate = _candidate(
        closing_speed_m_s=0.0, rise_impulse_ns=0.02, impulse_ns=0.02)
    assert impact_speed(candidate, 0.1) == pytest.approx((0.2,
        "rise_impulse_reduced_mass"))
