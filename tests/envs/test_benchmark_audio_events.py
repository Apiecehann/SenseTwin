"""Pure CPU coverage for causal contact-pair impacts and slip activity."""

from __future__ import annotations

import math

import pytest

from sensetwin.envs.sim2real_bench.audio_impact import (
    CONTACT_FORCE_N,
    HIT_CLOSING_M_S,
    REARM_CLOSING_M_S,
    REARM_QUIET_S,
    SLIP_ACTIVITY_M_S,
    ContactImpactDetector,
    ContactPairSample,
)

DT = 1.0 / 30.0
PAIR = "object|surface"


def sample(
    time_s: float,
    *,
    pair_id: str = PAIR,
    force: float = 0.0,
    closing: float = 0.0,
    slip: float = 0.0,
    occupied: bool = False,
    valid: bool = True,
) -> ContactPairSample:
    return ContactPairSample(
        time_s=time_s,
        pair_id=pair_id,
        force_n=force,
        closing_speed_m_s=closing,
        slip_speed_m_s=slip,
        occupied=occupied,
        valid=valid,
    )


def collect(detector, samples):
    return [
        event
        for item in samples
        if (event := detector.observe(item)) is not None
    ]


def approach_then_contact(*, force: float = 5.0):
    return [
        sample(0.0, closing=0.3),
        sample(DT, force=force, closing=0.0, occupied=True),
    ]


def quiet_steps(start: float, count: int = 4):
    return [
        sample(start + index * DT, force=15.0, occupied=True)
        for index in range(count)
    ]


def test_air_wobble_has_no_impact_or_activity():
    detector = ContactImpactDetector()
    samples = [
        sample(index * DT, closing=(-1) ** index * 0.4, slip=0.5)
        for index in range(8)
    ]
    assert collect(detector, samples) == []
    assert all(detector.activity(item) == 0.0 for item in samples)


def test_sustained_contact_force_and_motion_jitter_stays_silent():
    detector = ContactImpactDetector()
    samples = [sample(0.0, force=5.0, occupied=True, slip=0.1)]
    samples.extend(
        sample(
            index * DT,
            force=force,
            closing=(-1) ** index * 0.3,
            slip=0.1,
            occupied=True,
        )
        for index, force in enumerate((8.0, 9.0, 8.0, 9.0), start=1)
    )
    assert collect(detector, samples) == []
    assert detector.activity(samples[-1]) == pytest.approx(0.1 / 0.15)


def test_approach_emits_once_then_shared_motion_is_silent():
    detector = ContactImpactDetector()
    samples = approach_then_contact()
    samples.extend(
        sample(
            (index + 2) * DT,
            force=force,
            occupied=True,
            slip=0.2,
        )
        for index, force in enumerate((15.0, 20.0, 35.0))
    )
    events = collect(detector, samples)
    assert len(events) == 1
    assert events[0].time_s == DT
    assert events[0].pair_id == PAIR
    assert events[0].closing_speed_m_s == 0.3
    assert events[0].energy_j == pytest.approx(0.5 * 5 * DT * .3)
    assert events[0].kind == "contact_impact"
    assert events[0].source == "contact"


def test_quiet_rearm_allows_second_impact_without_force_release():
    detector = ContactImpactDetector()
    samples = approach_then_contact()
    samples.extend(quiet_steps(2 * DT, count=3))
    reimpact = DT * 6
    samples.append(
        sample(reimpact, force=15.0, closing=0.2, occupied=True)
    )
    events = collect(detector, samples)
    assert [event.time_s for event in events] == [DT, reimpact]
    assert [event.closing_speed_m_s for event in events] == [0.3, 0.2]


def test_separation_and_recontact_after_quiet_emits_new_event():
    detector = ContactImpactDetector()
    samples = approach_then_contact()
    samples.extend(
        sample(DT * (index + 2), closing=0.0)
        for index in range(4)
    )
    recontact = DT * 6
    samples.append(
        sample(recontact, force=8.0, closing=0.2, occupied=True)
    )
    events = collect(detector, samples)
    assert [event.time_s for event in events] == [DT, recontact]


def test_first_silent_or_weak_contact_latches_against_force_spike():
    detector = ContactImpactDetector()
    samples = [
        sample(0.0, force=0.1, occupied=True),
        sample(DT, force=0.2, closing=0.2, occupied=True),
        sample(2 * DT, force=9.0, closing=0.3, occupied=True),
    ]
    assert collect(detector, samples) == []


def test_contact_loss_alone_does_not_rearm_and_quiet_is_contiguous():
    detector = ContactImpactDetector()
    samples = approach_then_contact()
    samples.extend(
        [
            sample(2 * DT),
            sample(3 * DT, closing=0.3),
            sample(4 * DT, force=9.0, closing=0.3, occupied=True),
        ]
    )
    samples.extend(quiet_steps(5 * DT))
    samples.append(sample(10 * DT, force=9.0, closing=0.2, occupied=True))
    events = collect(detector, samples)
    assert [event.time_s for event in events] == [DT, 10 * DT]


def test_same_frame_pairs_do_not_suppress_each_other():
    detector = ContactImpactDetector()
    samples = [
        sample(0.0, pair_id="a|b", closing=0.3),
        sample(0.0, pair_id="b|a", closing=0.3),
        sample(DT, pair_id="a|b", force=5.0, closing=0.3, occupied=True),
        sample(DT, pair_id="b|a", force=8.0, closing=0.3, occupied=True),
    ]
    events = collect(detector, samples)
    assert {event.pair_id for event in events} == {"a|b", "b|a"}
    assert len(events) == 2


def test_swapped_endpoint_ids_have_independent_state():
    detector = ContactImpactDetector()
    samples = [
        sample(0.0, pair_id="a|b", closing=0.3),
        sample(DT, pair_id="a|b", force=5.0, closing=0.3, occupied=True),
        sample(DT, pair_id="b|a", force=8.0, closing=0.3, occupied=True),
    ]
    events = collect(detector, samples)
    assert {event.pair_id for event in events} == {"a|b", "b|a"}


@pytest.mark.parametrize(
    "bad",
    [
        sample(0.0, force=math.nan, occupied=True),
        sample(math.inf, closing=0.3),
        sample(0.0, slip=-0.1),
        sample(0.0, force=5.0, closing=0.3, occupied=True, valid=False),
    ],
)
def test_invalid_samples_and_quiet_first_contact_stay_silent(bad):
    detector = ContactImpactDetector()
    assert detector.observe(bad) is None
    assert detector.activity(bad) == 0.0
    samples = approach_then_contact()
    assert len(collect(detector, samples)) == 1
    first_detector = ContactImpactDetector()
    quiet_contact = sample(0.0, force=5.0, occupied=True)
    assert first_detector.observe(quiet_contact) is None


def test_every_prefix_matches_full_causal_event_prefix():
    samples = approach_then_contact()
    samples.extend(quiet_steps(2 * DT, count=3))
    samples.extend(
        [
            sample(DT * 6, force=20.0, closing=0.2, occupied=True),
            sample(DT * 7, force=30.0, closing=0.3, occupied=True),
        ]
    )
    full = collect(ContactImpactDetector(), samples)
    assert len(full) == 2
    for end in range(len(samples) + 1):
        prefix = collect(ContactImpactDetector(), samples[:end])
        assert prefix == full[: len(prefix)]


def test_post_reimpact_held_jitter_does_not_retrigger():
    detector = ContactImpactDetector()
    samples = approach_then_contact()
    samples.extend(quiet_steps(2 * DT, count=3))
    samples.append(sample(DT * 6, force=20.0, closing=0.2, occupied=True))
    samples.extend(
        sample(
            DT * (index + 7),
            force=force,
            closing=(-1) ** index * 0.3,
            occupied=True,
        )
        for index, force in enumerate((25.0, 35.0, 25.0))
    )
    events = collect(detector, samples)
    assert [event.time_s for event in events] == [DT, DT * 6]


@pytest.mark.parametrize(
    "item, expected",
    [
        (sample(0.0, force=5.0, occupied=True), 0.0),
        (
            sample(0.0, force=5.0, slip=SLIP_ACTIVITY_M_S, occupied=True),
            0.0,
        ),
        (
            sample(0.0, force=5.0, slip=0.03, occupied=True),
            pytest.approx(0.03 / 0.15),
        ),
        (sample(0.0, force=5.0, slip=0.15, occupied=True), 1.0),
        (sample(0.0, force=0.2, slip=0.15, occupied=True), 0.0),
        (sample(0.0, force=5.0, slip=0.15), 0.0),
    ],
)
def test_activity_uses_only_current_occupied_force_and_slip(item, expected):
    detector = ContactImpactDetector()
    assert detector.activity(item) == expected


def test_compression_work_has_no_minimum_or_maximum():
    detector = ContactImpactDetector()
    samples = [
        sample(0.0, pair_id="low"),
        sample(0.0, pair_id="high"),
        sample(DT, pair_id="low", closing=0.3),
        sample(DT, pair_id="high", closing=0.3),
        sample(2 * DT, pair_id="low", force=0.01, occupied=True),
        sample(2 * DT, pair_id="high", force=100.0, occupied=True),
    ]
    events = collect(detector, samples)
    assert events[0].energy_j == pytest.approx(.5 * .01 * DT * .3)
    assert events[1].energy_j == pytest.approx(.5 * 100 * DT * .3)


def test_constants_match_approved_contract():
    assert HIT_CLOSING_M_S == 0.05
    assert REARM_CLOSING_M_S == 0.02
    assert REARM_QUIET_S == 0.08
    assert CONTACT_FORCE_N == 0.25
    assert SLIP_ACTIVITY_M_S == 0.025


def test_reset_discards_episode_pair_state():
    detector = ContactImpactDetector()
    samples = approach_then_contact()
    assert len(collect(detector, samples)) == 1
    detector.reset()
    assert len(collect(detector, samples)) == 1
