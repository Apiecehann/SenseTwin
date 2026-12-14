"""Nearest-port selection for summary-aware automatic contact mapping."""

from __future__ import annotations

import math

import pytest

from sensetwin.sensors.audio.automatic_contact_acoustics_mapping import (
    map_summary_batch,
)
from sensetwin.sensors.audio.automatic_contact_friction_sources import (
    continuous_friction_sources,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    policy, registry, sticky_scene,
)
from test_automatic_contact_acoustics import capture, derive, summary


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


@pytest.mark.parametrize("impulse", (0.0, 0.02))
def test_summary_only_mapping_preserves_friction_without_runs(impulse):
    item = capture(0, summary(impulse=impulse))
    item.pair_impact_runs = ()
    mapped = map_summary_batch(
        item, sticky_scene(), registry(), policy()).rows
    assert len(mapped) == 1
    assert mapped[0].normal_impulse_ns == pytest.approx(impulse)
    assert mapped[0].friction_work_j == pytest.approx(0.01)
    assert mapped[0].slip_distance_m == pytest.approx(0.01)
    assert mapped[0].occupied_duration_s == pytest.approx(0.01)
    assert not mapped[0].impact_candidates

    result = derive((item,), scene=sticky_scene())
    assert not result.strikes
    sources = continuous_friction_sources(result.friction_sources)
    assert len(sources) == 1
    assert sources[0].normal_load_n == pytest.approx((impulse / 0.01,))
    assert sources[0].power_w == pytest.approx((1.0,))
    assert sources[0].tangential_force_world_n[0] == pytest.approx((-1.0, 0, 0))
