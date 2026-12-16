"""Bounded summary-geometry fallback for pose-skewed impact runs."""
import math
from types import SimpleNamespace

import pytest

from sensetwin.sensors.audio.automatic_contact_acoustics_mapping import (
    map_summary_batch,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    policy, registry, sticky_scene,
)
from tests.sensors.audio.automatic_contact_v4_fixtures import (
    measured, one, run,
)


def _mapped(summary, witness, **settings):
    values = dict(capture_radius_m=0.001, graph_position_drift_m=0.019)
    values.update(settings)
    return map_summary_batch(
        one(summary, witness), sticky_scene(), registry(), policy(**values))


def test_unmatched_run_uses_summary_ports_but_keeps_run_event_geometry():
    summary = measured(0b1111)
    witness = run(summary, first=2, impulse=0.012, midpoint=(0.02, 0, 0))
    row = _mapped(summary, witness).rows[0]
    assert (row.port_a, row.port_b) == ("A.face.p", "B.face.p")
    assert row.position_world_m == pytest.approx((0.02, 0, 0))
    candidate = row.impact_candidates[0]
    assert candidate.midpoint_world_m == pytest.approx((0.02, 0, 0))
    assert candidate.impulse_ns == pytest.approx(0.012)
    assert candidate.port_a == "A.face.p"
    assert candidate.port_b == "B.face.p"


def test_fallback_keeps_summary_event_time_member_poses():
    summary = measured(0b1111)
    witness = run(summary, first=2, midpoint=(0.02, 0, 0))
    item = one(summary, witness)
    item.event_body_poses = (
        SimpleNamespace(**{**vars(item.event_body_poses[0]),
                           "position_world_m": (1, 2, 3)}),
        *item.event_body_poses[1:])
    baseline = map_summary_batch(
        SimpleNamespace(**{**vars(item), "pair_impact_runs": ()}),
        sticky_scene(), registry(),
        policy(capture_radius_m=0.001)).rows[0]
    row = map_summary_batch(
        item, sticky_scene(), registry(),
        policy(capture_radius_m=0.001,
               graph_position_drift_m=0.019)).rows[0]
    assert row.member_a_poses_xyzw == baseline.member_a_poses_xyzw
    assert row.member_b_poses_xyzw == baseline.member_b_poses_xyzw


def test_direct_run_port_migration_precedes_summary_fallback():
    summary = measured(0b1111)
    witness = run(summary, midpoint=(1.0, 0, 0))
    row = _mapped(
        summary, witness, capture_radius_m=1.01,
        graph_position_drift_m=0.001).rows[0]
    assert (row.port_a, row.port_b) == ("A.face.q", "B.face.q")


@pytest.mark.parametrize("distance,accepted", ((0.02, True),
                                               (0.020001, False)))
def test_fallback_position_guard_is_inclusive(distance, accepted):
    summary = measured(0b1111)
    witness = run(summary, midpoint=(distance, 0, 0))
    if accepted:
        row = _mapped(summary, witness).rows[0]
        assert row.port_a == "A.face.p"
    else:
        with pytest.raises(ValueError, match="0 support-port pairs"):
            _mapped(summary, witness)


@pytest.mark.parametrize("angle,accepted", ((10.0, True), (10.001, False)))
def test_fallback_normal_guard_keeps_existing_drift_limit(angle, accepted):
    summary = measured(0b1111)
    radians = math.radians(angle)
    witness = run(summary, midpoint=(0.02, 0, 0),
                  normal=(math.sin(radians), 0, math.cos(radians)))
    if accepted:
        assert _mapped(summary, witness).rows
    else:
        with pytest.raises(ValueError, match="0 support-port pairs"):
            _mapped(summary, witness)


def test_direct_ambiguity_is_not_hidden_by_summary_fallback():
    summary = measured(0b1111)
    witness = run(summary, midpoint=(0.5, 0, 0))
    with pytest.raises(ValueError, match="equal summed distance"):
        _mapped(summary, witness, capture_radius_m=1.01,
               graph_position_drift_m=1.0)


def test_ambiguous_summary_cannot_authorize_fallback_ports():
    summary = measured(0b1111, midpoint=(0.5, 0, 0))
    witness = run(summary, midpoint=(2.0, 0, 0), normal=(1.0, 0, 0))
    with pytest.raises(ValueError, match="equal summed distance"):
        _mapped(summary, witness, capture_radius_m=1.01,
               graph_position_drift_m=2.0)
