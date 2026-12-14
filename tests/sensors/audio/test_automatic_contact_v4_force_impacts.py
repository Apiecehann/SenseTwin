"""Resolution-invariant peak-force and left-censored impact qualification."""
from dataclasses import replace
import struct

import pytest

from sensetwin.sensors.audio.automatic_contact_model import (
    AutomaticContactPolicy,
)
from tests.sensors.audio.automatic_contact_v4_fixtures import (
    capture, derive, measured, one, run,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, policy, registry, sticky_scene,
)


def test_peak_force_qualification_is_independent_of_substep_duration():
    summary = measured(0b11, impulse=0.001, speed=0.0)
    results = tuple(
        derive((one(summary, run(summary, first=1, rise=0.001,
                                 peak=0.0129 * duration / 0.002,
                                 peak_force=12.9, duration=duration),
                duration=duration),))
        for duration in (0.002, 0.02))
    assert all(len(result.strikes) == 1 for result in results)
    assert [result.strikes[0].contact.impulse_ns for result in results] == (
        pytest.approx([0.001, 0.001]))
    assert [result.strikes[0].contact.duration_s for result in results] == (
        pytest.approx([0.001, 0.01]))


def test_first_positive_impulse_threshold_no_longer_qualifies():
    summary = measured(0b11, impulse=0.02, speed=0.0)
    witness = run(summary, first=1, rise=0.02)
    result = derive((one(summary, witness),),
                    settings=policy(impact_normal_impulse_ns=0.1))
    assert not result.strikes


def test_default_peak_force_policy_is_ten_newtons():
    assert AutomaticContactPolicy().impact_peak_force_n == 10.0


def test_left_censored_peak_force_only_is_diagnosed_not_emitted():
    summary = measured(0b1111, impulse=0.002, speed=0.0)
    witness = run(summary, peak=0.0325, peak_index=3, rise=0.003,
                  peak_force=0.0325 / (DT / summary.substep_count))
    result = derive((one(summary, witness),))
    assert not result.strikes
    assert result.diagnostics["censored_impacts"] == [("automatic:A:B", 0.0)]


def test_left_censored_rise_impulse_can_still_qualify():
    summary = measured(0b1111, impulse=0.001, speed=0.0)
    witness = run(summary, peak=0.001, peak_index=1, rise=0.012)
    result = derive((one(summary, witness),))
    assert len(result.strikes) == 1
    assert not result.diagnostics["censored_impacts"]


def test_left_censored_closing_speed_can_still_qualify():
    summary = measured(0b11, impulse=0.001, speed=1.0)
    result = derive((one(summary, run(summary, rise=0.001)),))
    assert len(result.strikes) == 1


def test_prior_candidate_state_allows_later_peak_force_qualification():
    low = measured(0b11, impulse=0.001, speed=0.0)
    high = measured(0b11, impulse=0.001, speed=0.0)
    result = derive((capture(0, (low, (run(low, rise=0.001),))),
                      capture(1, (high, (run(high, rise=0.001, peak=0.05,
                                             peak_index=1),)))))
    assert len(result.strikes) == 1
    assert result.strikes[0].time_s == pytest.approx(DT)


def _two_port_peak_force_capture(index):
    low = measured(0b1, impulse=0.001, speed=0.0,
                   midpoint=(0.0, 0.0, 0.0), count=10)
    high = measured(0b1, impulse=0.001, speed=0.0, shapes=(2, 3),
                    midpoint=(1.0, 0.0, 0.0), count=10)
    return capture(
        index, (low, (run(low, rise=0.001),)),
        (high, (run(high, rise=0.001, peak=0.05),)))


def _two_port_registry():
    return replace(registry(), shape_members={
        0: "A", 1: "B", 2: "A", 3: "B"})


def test_same_capture_subthreshold_candidate_cannot_prove_later_entry():
    result = derive(
        (_two_port_peak_force_capture(0),), scene=sticky_scene(),
        reg=_two_port_registry())
    assert not result.strikes
    assert result.diagnostics["censored_impacts"] == [
        ("automatic:A:B", 0.0)]


def test_earlier_capture_candidate_state_allows_two_port_peak_force():
    low = measured(0b1, impulse=0.001, speed=0.0, count=10)
    prior = capture(0, (low, (run(low, rise=0.001),)))
    result = derive(
        (prior, _two_port_peak_force_capture(1)), scene=sticky_scene(),
        reg=_two_port_registry())
    assert len(result.strikes) == 1
    assert result.strikes[0].time_s == pytest.approx(DT)
    assert result.strikes[0].contact.port_a == "A.face.q"
    assert not result.diagnostics["censored_impacts"]


@pytest.mark.parametrize("duration", (0.0, -0.01, float("nan")))
def test_joined_run_rejects_invalid_substep_duration(duration):
    summary = measured(0b1111)
    item = one(summary, run(summary, peak_force=1.0, duration=duration),
               duration=duration)
    with pytest.raises(ValueError, match="substep duration"):
        derive((item,))


def test_joined_run_accepts_float32_peak_force_rounding():
    summary = measured(0b1, impulse=0.003)
    expected = 0.003 / DT
    rounded = struct.unpack("f", struct.pack("f", expected))[0]
    result = derive((one(summary, run(summary, peak_force=rounded)),))
    assert len(result.strikes) == 1
