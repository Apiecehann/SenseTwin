"""Measured summaries project to the nearest declared acoustic port."""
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


def test_nearest_summary_projection_chooses_one_of_several_near_ports():
    first = _port("A", 0.0)
    second = _port("A", 0.05)
    policy = AutomaticContactPolicy(capture_radius_m=0.034)
    matches = _matches((first, second), (), (0.026, 0.0, 0.0),
                       (0.0, 0.0, 1.0), policy, nearest=True)
    assert matches == ((second, None),)


def test_exact_nearest_tie_remains_ambiguous():
    first = _port("A", 0.0)
    second = _port("A", 0.05)
    policy = AutomaticContactPolicy(capture_radius_m=0.034)
    with pytest.raises(ValueError, match="equally near"):
        _matches((first, second), (), (0.025, 0.0, 0.0),
                 (0.0, 0.0, 1.0), policy, nearest=True)


def test_legacy_raw_mapping_keeps_multi_match_error_contract():
    first = _port("A", 0.0)
    second = _port("A", 0.05)
    policy = AutomaticContactPolicy(capture_radius_m=0.034)
    matches = _matches((first, second), (), (0.024, 0.0, 0.0),
                       (0.0, 0.0, 1.0), policy)
    assert len(matches) == 2
