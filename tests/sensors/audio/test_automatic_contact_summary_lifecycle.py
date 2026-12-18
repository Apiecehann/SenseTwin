"""Summary-aware legacy hold, support and preload integration regressions."""
from __future__ import annotations

from dataclasses import replace

import pytest

from sensetwin.sensors.audio.automatic_contact_timeline import (
    derive_automatic_contact_timeline,
)
from sensetwin.sensors.audio.automatic_contact_model import PairAcousticSummary
from sensetwin.sensors.audio.automatic_contact_mapping import (
    authored_ports, capture_evidence,
)
from sensetwin.sensors.audio.automatic_contact_acoustics_mapping import (
    map_summary_batch,
)
from sensetwin.sensors.audio.automatic_contact_summary_evidence import (
    summary_evidence_batch,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, batch, objects, policy, registry,
)
from tests.sensors.audio.automatic_contact_v4_fixtures import member


def _capture(index, *summaries, duration=DT):
    item = batch(index, time_s=(index + 1) * duration, duration=duration)
    item.contacts = ()
    item.pair_summaries = tuple(summaries)
    return item


def _derive(captures, events=(), *, settings=None, reg=None):
    return derive_automatic_contact_timeline(
        objects(), captures, reg or registry(), events, settings or policy())


def _measured_summary(**changes):
    values = dict(world=0,
                  rolling_work_j=0.0, spin_work_j=0.0, slip_speed_m_s=0.0,
                  rolling_speed_rad_s=0.0, spin_speed_rad_s=0.0,
                  shape0=0, shape1=1,
                  normal_impulse_ns=0.2, substep_count=4,
                  first_midpoint_world_m=(0.0, 0.0, 0.0),
                  first_normal_a_to_b=(0.0, 0.0, 1.0),
                  tangential_impulse_ns=(0.0, 0.0, 0.0),
                  friction_work_j=0.0, slip_distance_m=0.0,
                  first_closing_speed_m_s=1.0,
                  occupied_substeps=4, first_occupied_substep=0,
                  last_occupied_substep=3, longest_absent_substeps=0)
    values.update(changes)
    first = values["first_occupied_substep"]
    occupied = values["occupied_substeps"]
    values["occupancy_packed_bits"] = ((1 << occupied) - 1) << first
    return PairAcousticSummary(**values)


def test_summary_only_hold_uses_impulse_duration_and_provenance():
    captures = tuple(_capture(index, _measured_summary())
                     for index in range(3))
    settings = policy(preload_window_s=2 * DT)
    timeline = _derive(captures, (3 * DT,), settings=settings)
    assert len(timeline.spans) == 1
    assert timeline.spans[0].mean_force_n == pytest.approx(20.0)
    window = timeline.preload_windows[0]
    load = window.preloads[0]
    assert load.impulse_ns == pytest.approx((0.0, 0.0, 0.4))
    assert load.normal_force_n == pytest.approx(20.0)
    assert load.source == "newton_pair_summary"


def test_occupied_zero_excitation_summary_needs_no_port_match():
    summary = _measured_summary(
        normal_impulse_ns=0.0, first_closing_speed_m_s=0.0,
        substep_count=200, occupied_substeps=200, first_occupied_substep=0,
        last_occupied_substep=199,
        first_midpoint_world_m=(1.0, 0.0, 0.0),
        first_normal_a_to_b=(1.0, 0.0, 0.0))
    capture = _capture(0, summary)
    evidence = summary_evidence_batch(capture)
    mapped = capture_evidence(
        evidence, registry(), authored_ports(objects(), policy()), policy())
    assert mapped.contacts == ()
    timeline = _derive([capture])
    assert not timeline.spans
    assert not timeline.preload_windows
    assert timeline.diagnostics.ignored_contacts == ((0, 1),)
    independent = map_summary_batch(
        capture, (member("A"), member("B")), registry(), policy())
    assert independent.rows == ()
    assert independent.ignored_contacts == ((0, 1),)


def test_unloaded_sliding_summary_is_ignored_without_port_matching():
    summary = _measured_summary(
        normal_impulse_ns=0.0, first_closing_speed_m_s=0.2,
        slip_distance_m=0.1, first_midpoint_world_m=(1.0, 0.0, 0.0),
        first_normal_a_to_b=(1.0, 0.0, 0.0))
    capture = _capture(0, summary)
    mapped = capture_evidence(
        summary_evidence_batch(capture), registry(),
        authored_ports(objects(), policy()), policy())
    assert mapped.contacts == ()
    assert mapped.ignored_contacts == ((0, 1),)
    independent = map_summary_batch(
        capture, (member("A"), member("B")), registry(), policy())
    assert independent.rows == ()
    assert independent.ignored_contacts == ((0, 1),)


@pytest.mark.parametrize("evidence", (
    {"tangential_impulse_ns": (0.1, 0.0, 0.0)},
    {"friction_work_j": 0.01},
))
def test_zero_normal_summary_with_friction_evidence_still_requires_mapping(
        evidence):
    summary = _measured_summary(
        normal_impulse_ns=0.0, first_closing_speed_m_s=0.0,
        **evidence)
    mapped = capture_evidence(
        summary_evidence_batch(_capture(0, summary)), registry(),
        authored_ports(objects(), policy()), policy())
    assert len(mapped.contacts) == 1
    invalid = replace(summary, first_normal_a_to_b=(1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="0 support-port pairs"):
        _derive([_capture(0, invalid)])
    with pytest.raises(ValueError, match="0 support-port pairs"):
        map_summary_batch(
            _capture(0, invalid), (member("A"), member("B")), registry(),
            policy())


def test_positive_normal_summary_keeps_mapping_with_friction_evidence():
    summary = _measured_summary(
        first_normal_a_to_b=(0.1, 0.0, 0.9949874371),
        tangential_impulse_ns=(0.1, 0.0, 0.0), friction_work_j=0.01,
        slip_distance_m=0.01)
    mapped = capture_evidence(
        summary_evidence_batch(_capture(0, summary)), registry(),
        authored_ports(objects(), policy()), policy())
    assert len(mapped.contacts) == 1
    assert mapped.contacts[0].normal_impulse_ns == pytest.approx(0.2)


def test_shape_pairs_aggregate_normal_impulse_by_canonical_port_pair():
    base = registry()
    reg = replace(base, shape_members={**base.shape_members, 4: "A"})
    captures = []
    for index in range(3):
        item = _capture(index, _measured_summary(normal_impulse_ns=0.1),
                        _measured_summary(shape0=1, shape1=4,
                                          normal_impulse_ns=0.2,
                                     first_normal_a_to_b=(0.0, 0.0, -1.0)))
        item.shape_labels = (*item.shape_labels, "A2.shape")
        item.shape_body = {**item.shape_body, 4: 10}
        item.shape_world = {**item.shape_world, 4: 0}
        captures.append(item)
    timeline = _derive(captures, (3 * DT,), settings=policy(
        preload_window_s=2 * DT), reg=reg)
    assert timeline.spans[0].mean_force_n == pytest.approx(30.0)
    assert timeline.preload_windows[0].preloads[0].impulse_ns[2] == (
        pytest.approx(0.6))


def test_sparse_substep_dropout_does_not_release_after_empty_raw_batch():
    dt = 1.0 / 30.0
    summary = _measured_summary(
        normal_impulse_ns=0.2, substep_count=2, occupied_substeps=1,
        first_occupied_substep=0, last_occupied_substep=0,
        longest_absent_substeps=1)
    captures = tuple(_capture(index, summary, duration=dt)
                     for index in range(3))
    assert all(not item.contacts for item in captures)
    timeline = _derive(captures, settings=policy(
        min_duration_s=dt, macro_separation_s=0.02))
    assert len(timeline.spans) == 1
    assert timeline.spans[0].end_s == pytest.approx(3 * dt)


def test_longest_substep_absence_releases_at_macro_separation():
    summary = _measured_summary(
        normal_impulse_ns=0.3, substep_count=4, occupied_substeps=1,
        first_occupied_substep=0, last_occupied_substep=0,
        longest_absent_substeps=3)
    captures = tuple(_capture(index, summary, duration=0.04)
                     for index in range(3))
    timeline = _derive(captures, settings=policy(
        min_duration_s=0.01, macro_separation_s=0.02))
    assert len(timeline.spans) == 1
    assert timeline.spans[0].end_s == pytest.approx(2 * 0.04)


def test_summary_only_support_preload_uses_measured_impulse():
    summary = _measured_summary(shape0=0, shape1=2)
    captures = tuple(_capture(index, summary) for index in range(3))
    timeline = _derive(captures, (3 * DT,), settings=policy(
        preload_window_s=2 * DT), reg=registry(external=True))
    assert len(timeline.spans) == 1
    assert timeline.spans[0].kind == "support"
    load = timeline.preload_windows[0].supports[0]
    assert load.impulse_ns == pytest.approx((0.0, 0.0, -0.4))
    assert load.normal_force_n == pytest.approx(20.0)
    assert load.source == "newton_pair_summary"


def test_summary_window_still_rejects_a_capture_gap():
    captures = [_capture(0, _measured_summary()),
                _capture(1, _measured_summary()),
                _capture(3, _measured_summary())]
    timeline = _derive(captures, (4 * DT,), settings=policy(
        min_duration_s=DT, preload_window_s=2 * DT))
    assert timeline.diagnostics.rejected_events == (4 * DT,)
    assert not timeline.preload_windows


def test_v4_diagnostics_do_not_expose_legacy_compatibility_markers():
    timeline = _derive([_capture(0, _measured_summary())])
    assert not hasattr(timeline.diagnostics, "compatibility_markers")
