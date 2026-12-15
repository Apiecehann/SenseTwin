"""Aliased event windows bind active history to the sampled capture end."""
from __future__ import annotations

import pytest

from sensetwin.sensors.audio.automatic_contact_timeline import (
    derive_automatic_contact_timeline,
)
from sensetwin.sensors.audio.automatic_contact_event_windows import (
    _load_positions,
)
from sensetwin.sensors.audio.automatic_contact_preload import (
    IncompletePreloadError,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, batch, contact, objects, policy, registry, support,
)


def _derive(captures, event, *, sampled=None, settings=None):
    aliases = {} if sampled is None else {event: sampled}
    return derive_automatic_contact_timeline(
        objects(), captures, registry(external=True), (event,),
        settings or policy(), event_aliases=aliases)


def _stable_support_captures():
    return (
        batch(0, (contact(),), time_s=DT),
        batch(1, (support(),), time_s=2 * DT),
        batch(2, (support(),), time_s=3 * DT),
        batch(3, (support(),), time_s=4 * DT),
    )


def _support_release_after_sample():
    low = contact(force=(0, 0, -0.5))
    return (
        batch(0, (contact(),), time_s=DT),
        batch(1, (support(), contact()), time_s=2 * DT),
        batch(2, (support(), contact()), time_s=3 * DT),
        batch(3, (support(), low), time_s=4 * DT),
    )


def test_interior_alias_uses_active_set_at_sampled_capture_end():
    event = 2.5 * DT
    timeline = _derive(_stable_support_captures(), event, sampled=3 * DT)
    assert not timeline.diagnostics.rejected_events
    assert len(timeline.preload_windows) == 1
    window = timeline.preload_windows[0]
    assert window.event_time_s == pytest.approx(3 * DT)
    assert window.end_s == pytest.approx(3 * DT)
    assert len(window.supports) == 1
    assert window.supports[0].port == "A.face.p"
    assert not window.preloads


def test_unaliased_boundary_uses_existing_active_history_dispatch():
    stable = _derive(_stable_support_captures(), 3 * DT)
    assert not stable.diagnostics.rejected_events
    assert len(stable.preload_windows) == 1
    changing = _derive(_support_release_after_sample(), 3 * DT)
    assert changing.diagnostics.rejected_events == (3 * DT,)
    assert not changing.preload_windows


def test_alias_ignores_active_set_change_after_sampled_capture():
    event = 2.5 * DT
    timeline = _derive(
        _support_release_after_sample(), event, sampled=3 * DT)
    assert not timeline.diagnostics.rejected_events
    assert len(timeline.preload_windows) == 1
    window = timeline.preload_windows[0]
    assert window.end_s == pytest.approx(3 * DT)
    assert len(window.preloads) == 1
    assert len(window.supports) == 1


def test_aliased_window_still_rejects_a_real_capture_gap():
    captures = (
        batch(0, (contact(),), time_s=DT),
        batch(1, (support(),), time_s=2 * DT),
        batch(3, (support(),), time_s=4 * DT),
    )
    event = 3.5 * DT
    timeline = _derive(
        captures, event, sampled=4 * DT,
        settings=policy(preload_window_s=2 * DT))
    assert timeline.diagnostics.capture_gaps == ((2 * DT, 4 * DT),)
    assert timeline.diagnostics.rejected_events == (event,)
    assert not timeline.preload_windows


def test_aliased_window_still_rejects_incomplete_capture_history():
    event = 2.5 * DT
    timeline = _derive(
        (batch(0, (support(),), time_s=3 * DT),), event, sampled=3 * DT,
        settings=policy(min_duration_s=DT, preload_window_s=2 * DT))
    assert timeline.diagnostics.rejected_events == (event,)
    assert not timeline.preload_windows


def test_missing_active_port_position_rejects_preload_window():
    with pytest.raises(IncompletePreloadError, match="event position"):
        _load_positions({}, (("hold", "A.p", "B.p"),))
