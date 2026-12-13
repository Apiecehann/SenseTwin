"""Summary and raw mapping both refuse nearest-port guessing."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from sensetwin.sensors.audio.automatic_contact_mapping import _matches
from sensetwin.sensors.audio.automatic_contact_model import (
    AutomaticContactPolicy,
)


def _port(name, x):
    return SimpleNamespace(name=name, member_id=name, position=(x, 0.0, 0.0),
                           normal=(0.0, 0.0, 1.0))


def test_multiple_summary_matches_remain_ambiguous_without_nearest_branch():
    first = _port("A", 0.0)
    second = _port("A", 0.05)
    policy = AutomaticContactPolicy(capture_radius_m=0.034)
    matches = _matches((first, second), (), (0.026, 0.0, 0.0),
                       (0.0, 0.0, 1.0), policy)
    assert len(matches) == 2


def test_strict_summary_mapping_does_not_widen_normal_tolerance():
    first = _port("A", 0.0)
    policy = AutomaticContactPolicy(capture_radius_m=0.034)
    assert not _matches((first,), (), (0.0, 0.0, 0.0),
                        (0.6, 0.0, 0.8), policy)


def test_unique_summary_match_is_still_accepted():
    first = _port("A", 0.0)
    policy = AutomaticContactPolicy(capture_radius_m=0.034)
    assert _matches((first,), (), (0.01, 0.0, 0.0),
                    (0.0, 0.0, 1.0), policy) == ((first, None),)
