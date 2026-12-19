"""Causal normal observations across changes in detector latency."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from sensetwin.sensors.audio.automatic_contact_impact_event import (
    Confirmation, Rise,
)
from sensetwin.sensors.audio.automatic_contact_impact_lineage import (
    ImpactCursor, normal_binding,
)
from sensetwin.sensors.audio.automatic_contact_point_binding import (
    bind_increment,
)
from tests.sensors.audio.test_point_binding import _batch, _bind, _row
from tests.sensors.audio.test_automatic_contact_cross_capture_impacts import (
    _confirmed_captures, _scene,
)
from tests.sensors.audio.test_automatic_contact_v5_stream_apply import (
    ContactReader, ContactWindow, Sink,
)

PAIR = 0, (0, 1)


def _capture(index=5, suffix=-4., rows=()):
    batch = _batch()
    data = batch.contact_points
    data["sample_index"][:] = index
    data["substep_time_s"] += index - 5
    data["force_on_body0_world_n"][:, 2] = -4.
    data["force_on_body0_world_n"][-1, 2] = suffix
    data["relative_velocity_m_s"][-1, 2] = -2.
    batch = replace(batch, sample_index=index, time_s=index - 3.)
    binding = bind_increment(
        batch, rows, sample_index=index, start_s=index - 4.,
        substeps=4, funding_interval=(index - 4., index - 3.))
    return normal_binding(binding, interactions={PAIR})


def _event(available=2., impulse=2., shapes=(1, 0)):
    rise = Rise(shapes, .25, impulse)
    info = Confirmation(0, 1., available, (rise,))
    return SimpleNamespace(
        confirmation=info, contact=SimpleNamespace(impulse_ns=impulse))


def test_gap_recontact_suffix_and_restitution():
    cursor = ImpactCursor()
    result = cursor.advance(_capture())
    a, b, c, d = result.steps
    assert [i.identity for i in a.increments] == [(5, 0), (5, 1)]
    assert [i.impulse_ns for i in a.increments] == [1., 1.]
    assert not b.increments
    assert c.increments[0].onset_s == d.increments[0].onset_s == 1.5
    assert d.increments[0].point.signed_work_j[0] == 1.
    assert d.increments[0].point.status == "normal_only"
    next_step = cursor.advance(_capture(6)).steps[0]
    assert all(i.onset_s == 1.5 for i in next_step.increments)
    mutated = ImpactCursor().advance(_capture(suffix=-20.))
    assert mutated.steps[:3] == result.steps[:3]
    assert mutated.steps[-1] != d


def test_friction_and_classification_do_not_add_an_impulse():
    binding = _capture(rows=(_row(),))
    result = ImpactCursor().advance(binding, [_event()])
    points = result.steps[0].increments
    assert all(i.point.owner == binding.rows[0] for i in points)
    assert sum(i.impulse_ns for i in points) == 2.
    assert result.classifications[0].identities == ((5, 0), (5, 1))
    assert result.steps == ImpactCursor().advance(binding).steps


def test_context_is_unavailable_even_without_friction():
    binding = _bind(_batch(), interval=(1.5, 2.))
    current = normal_binding(binding, interactions={PAIR})
    assert not ImpactCursor().advance(current).steps[0].increments


def test_merged_rises_keep_individual_point_sets_and_peaks():
    batch = _batch()
    data = batch.contact_points
    data["point_count"][:] = [3, 4, 0, 0]
    data["force_on_body0_world_n"][:, 2] = -4.
    binding = normal_binding(_bind(batch), interactions={PAIR, (0, (0, 2))})
    event = _event(impulse=5.)
    rises = (Rise((0, 1), .5, 4.), Rise((0, 2), .25, 1.))
    event.confirmation = replace(event.confirmation, rises=rises)
    result = ImpactCursor().advance(binding, [event])
    link, = result.classifications
    assert link.identities == ((5, 0), (5, 1), (5, 5), (5, 6), (5, 2))
    data["force_on_body0_world_n"][:2, 2] = 0.
    data["force_on_body0_world_n"][-2:, 2] = -8.
    invalid = normal_binding(_bind(batch), interactions={PAIR, (0, (0, 2))})
    with pytest.raises(ValueError, match="first positive"):
        ImpactCursor().advance(invalid, [event])


def test_late_confirmation_links_history_once_and_retry_is_atomic():
    cursor = ImpactCursor()
    first = cursor.advance(_capture())
    late = _event(available=3.)
    with pytest.raises(ValueError, match="duplicate"):
        cursor.advance(_capture(6), [late, late])
    assert cursor.previous is first
    second = cursor.advance(_capture(6), [late])
    assert not first.classifications
    link, = second.classifications
    assert link.available_s == 3.
    assert link.onset_s == 1.
    assert link.identities == ((5, 0), (5, 1))
    assert second.steps == _unconfirmed_second().steps
    with pytest.raises(ValueError, match="duplicate"):
        cursor.advance(_capture(6))


def _unconfirmed_second():
    cursor = ImpactCursor()
    return tuple(cursor.advance(_capture(i)) for i in (5, 6))[-1]


def test_previously_classified_impulse_cannot_be_reused():
    cursor = ImpactCursor()
    cursor.advance(_capture(), [_event()])
    with pytest.raises(ValueError, match="duplicate"):
        cursor.advance(_capture(6), [_event(3.)])


@pytest.mark.parametrize("event", [
    _event(3.), _event(impulse=3.), _event(shapes=(3, 4)), object(),
])
def test_missing_or_wrong_lineage_fails(event):
    with pytest.raises(ValueError):
        ImpactCursor().advance(_capture(), [event])


def test_shifted_detector_event_retains_original_absolute_rise():
    from sensetwin.sensors.audio.online_pbr import ContactIntervals
    rows = _confirmed_captures(1, .006)
    reader = ContactReader((ContactWindow(0, 3, 0, 3, rows, 0),))
    intervals = ContactIntervals(reader, Sink(), Sink())
    windows = tuple(intervals.apply(row, _scene) for row in rows)
    absolute, = windows[-1].events
    local, = windows[-1].observation.events
    info = local.confirmation
    assert info == absolute.confirmation
    assert info.onset_s == pytest.approx(.01)
    assert info.available_s == pytest.approx(.03)
    rise, = info.rises
    assert rise.impulse_ns == pytest.approx(.006)
    assert rise.duration_s == absolute.contact.duration_s
