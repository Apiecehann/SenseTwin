"""First-sample and approach-expiry edges for causal contact impacts."""

from __future__ import annotations

import pytest

from sensetwin.envs.sim2real_bench.audio_impact import (
    ContactImpactDetector,
    ContactPairSample,
)

DT = 1.0 / 30.0
PAIR = "object|surface"


def sample(time_s, **changes):
    values = {
        "time_s": time_s,
        "pair_id": PAIR,
        "force_n": 0.0,
        "closing_speed_m_s": 0.0,
        "slip_speed_m_s": 0.0,
        "occupied": False,
    }
    values.update(changes)
    return ContactPairSample(**values)


def test_first_valid_fast_positive_contact_emits_immediately():
    detector = ContactImpactDetector()
    event = detector.observe(
        sample(
            0.0,
            force_n=5.0,
            closing_speed_m_s=0.3,
            occupied=True,
        )
    )
    assert event is not None
    assert event.time_s == 0.0
    assert event.energy_j == pytest.approx(0.00405)
    assert event.pair_id == PAIR
    assert event.closing_speed_m_s == 0.3
    held_spike = sample(
        DT,
        force_n=9.0,
        closing_speed_m_s=0.3,
        occupied=True,
    )
    assert detector.observe(held_spike) is None


def test_stopped_approach_expires_before_low_speed_contact():
    detector = ContactImpactDetector()
    assert detector.observe(sample(0.0, closing_speed_m_s=0.3)) is None
    for index in range(1, 5):
        assert detector.observe(sample(index * DT)) is None
    low_contact = sample(5 * DT, force_n=9.0, occupied=True)
    assert detector.observe(low_contact) is None
    held_spike = sample(
        6 * DT,
        force_n=20.0,
        closing_speed_m_s=0.3,
        occupied=True,
    )
    assert detector.observe(held_spike) is None
