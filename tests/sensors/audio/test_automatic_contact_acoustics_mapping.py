"""Nearest-port selection for summary-aware automatic contact mapping."""

from __future__ import annotations

import math

import pytest

from sensetwin.sensors.audio.automatic_contact_acoustics_mapping import (
    map_summary_batch,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    policy, registry, sticky_scene,
)
from test_automatic_contact_acoustics import capture, summary


def test_summary_mapping_accepts_policy_normal_drift():
    angle = math.radians(8)
    normal = (math.sin(angle), 0, math.cos(angle))
    mapped = map_summary_batch(
        capture(0, summary(normal=normal)), sticky_scene(), registry(),
        policy(graph_normal_drift_deg=9)).rows[0]
    assert (mapped.port_a, mapped.port_b) == ("A.face.p", "B.face.p")


def test_summary_mapping_selects_nearest_compatible_port_pair():
    mapped = map_summary_batch(
        capture(0, summary(midpoint=(0.4, 0, 0))), sticky_scene(), registry(),
        policy(capture_radius_m=1.01)).rows[0]
    assert (mapped.port_a, mapped.port_b) == ("A.face.p", "B.face.p")


def test_summary_mapping_rejects_equal_summed_distance_ties():
    with pytest.raises(
            ValueError, match="4 support-port pairs.*equal summed distance"):
        map_summary_batch(
            capture(0, summary(midpoint=(0.5, 0, 0))), sticky_scene(),
            registry(), policy(capture_radius_m=1.01))
