"""Variable-duration automatic preload windows remain atomic and causal."""
from __future__ import annotations

import pytest

from sensetwin.sensors.audio.automatic_contact_timeline import (
    derive_automatic_contact_timeline,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    batch, contact, objects, policy, registry,
)


def _derive(captures, events, settings):
    return derive_automatic_contact_timeline(
        objects(), captures, registry(), events, settings)


def test_window_uses_each_following_capture_duration():
    captures = [
        batch(0, (contact(force=(0, 0, -12)),),
              time_s=0.01, duration=0.01),
        batch(1, (contact(force=(0, 0, -12)),),
              time_s=0.03, duration=0.02),
        batch(2, (contact(force=(0, 0, -12)),),
              time_s=0.06, duration=0.03),
    ]
    timeline = _derive(captures, (0.06,), policy(preload_window_s=0.05))
    assert not timeline.diagnostics.capture_gaps
    window = timeline.preload_windows[0]
    assert window.start_s == pytest.approx(0.01)
    assert window.end_s == pytest.approx(0.06)
    assert window.preloads[0].impulse_ns == pytest.approx((0.0, 0.0, 0.6))
    assert window.preloads[0].normal_force_n == pytest.approx(12.0)


def test_variable_duration_window_still_rejects_a_real_capture_gap():
    captures = [
        batch(0, (contact(),), time_s=0.01, duration=0.01),
        batch(1, (contact(),), time_s=0.04, duration=0.02),
        batch(2, (contact(),), time_s=0.06, duration=0.03),
        batch(3, (contact(),), time_s=0.07, duration=0.01),
    ]
    settings = policy(preload_window_s=0.05, min_duration_s=0.01)
    timeline = _derive(captures, (0.07,), settings)
    assert timeline.diagnostics.rejected_events == (0.07,)
    assert not timeline.preload_windows


def test_summary_contact_couple_remains_a_port_torque():
    from types import SimpleNamespace
    from sensetwin.sensors.audio.automatic_contact_preload import (
        _interval_wrench,
    )
    item = SimpleNamespace(
        normal=(0.0, 0.0, -1.0), normal_impulse_ns=1.0,
        torque=(0.0, 2.0, 0.0))
    impulse, torque = _interval_wrench(item, 0.01)
    assert impulse == pytest.approx((0.0, 0.0, -1.0))
    assert torque == pytest.approx((0.0, 0.02, 0.0))
