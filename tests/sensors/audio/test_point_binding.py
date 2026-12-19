"""CPU contract for lossless, disjoint automatic point ownership."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_acoustics import (
    AutomaticContactFrictionSource,
)
from sensetwin.sensors.audio.automatic_contact_io import AutomaticContactBatch
from sensetwin.sensors.audio.automatic_contact_point_binding import (
    bind_increment,
)
from sensetwin.sensors.audio.automatic_contact_points import (
    POINT_VECTORS, require_lossless,
)


def _batch():
    data = {
        "sample_index": np.full(4, 5, np.int32),
        "sequence": np.full(4, 24, np.int32),
        "substep_index": np.arange(4, dtype=np.int32),
        "point_count": np.array([5, 0, 1, 1], np.int32),
        "substep_time_s": np.array([1.25, 1.5, 1.75, 2.]),
        "duration_s": np.full(4, .25),
        "world": np.array([0, 0, 0, 1, 0, 0, 0], np.int32),
        "shape0": np.array([1, 0, 0, 3, 1, 0, 1], np.int32),
        "shape1": np.array([0, 1, 2, 4, 2, 1, 0], np.int32),
    }
    data["body0"] = data["shape0"] + 10
    data["body1"] = data["shape1"] + 10
    data.update({name: np.zeros((7, 3)) for name in POINT_VECTORS})
    data["normal_a_to_b"][:, 2] = 1
    data["force_on_body0_world_n"][:, 0] = 8
    data["relative_velocity_m_s"][:, 0] = [-2, 1, 4, -5, 7, 3, -8]
    data["point_world_m"][0, 0] = -0.
    worlds = dict(enumerate([0, 0, 0, 1, 1]))
    return AutomaticContactBatch(
        5, 24, 2., 1., (), (), (), {}, {}, {i: i + 10 for i in worlds},
        worlds, {i + 10: w for i, w in worlds.items()}, contact_points=data)


def _row(**updates):
    pose = (0., 0., 0., 0., 0., 0., 1.)
    row = AutomaticContactFrictionSource(
        "A", "first", 0, 0, 1, "a.top", "b.base", 1., 1.25, 1., 8.,
        (8., 0., 0.), 1., .25, (0., 0., 0.), (0., 0., 1.), 1.,
        "steel", "steel", True, pose, pose, shape_pairs=((0, 1),))
    return replace(row, **updates)


def _bind(batch, *rows, interval=(1., 2.)):
    return bind_increment(batch, rows, sample_index=5, start_s=1.,
                          substeps=4, funding_interval=interval)


def test_signed_work_keeps_world_orientation_multiplicity_and_source():
    first = _row(shape_pairs=((0, 1), (2, 0)))
    second = _row(world=1, source_id="B", shape0=3, shape1=4,
                  shape_pairs=((4, 3),))
    result = _bind(_batch(), second, first)
    a, b, c, d, ignored = result.clock[0].points
    assert a.interaction == b.interaction == (0, (0, 1))
    assert a.shapes == (1, 0)
    assert a.bodies == (11, 10)
    assert a.owner == b.owner == c.owner == result.rows[1]
    assert d.owner == result.rows[0]
    assert [p.signed_work_j[1] for p in (a, b, c, d)] == [-2, 1, 4, -5]
    assert ignored.status == "ignored"
    assert ignored.owner is None
    assert ignored.signed_work_j[1] == 7


def test_context_and_gap_do_not_fund_recontact():
    gap = _row(start_s=1.25, end_s=1.5, occupied=False, power_w=0.)
    again = _row(segment_id="again", start_s=1.5, end_s=1.75)
    tail = replace(again, start_s=1.75, end_s=2.)
    result = _bind(_batch(), _row(), gap, again, tail, interval=(1.5, 1.75))
    before, empty, current, after = result.clock
    assert before.points[0].status == after.points[0].status == "context"
    assert empty.points == ()
    assert not result.rows[1].occupied
    assert current.points[0].ordinal == 5
    assert current.points[0].owner.segment_id == "again"
    assert current.points[0].status == "active"
    assert (current.start_s, current.end_s) == (1.5, 1.75)


def test_zero_power_and_lossless_snapshot():
    batch = _batch()
    result = _bind(batch, _row(power_w=0.))
    assert result.clock[0].points[0].status == "zero_power"
    data = result.contact_points()
    require_lossless(batch, replace(batch, contact_points=data))
    batch.contact_points["point_world_m"][0] = 8
    assert np.signbit(data["point_world_m"][0, 0])
    with pytest.raises(ValueError):
        data["point_world_m"].setflags(write=True)


@pytest.mark.parametrize("rows,reason", [
    ((_row(), _row(source_id="B")), "ambiguous"),
    ((_row(shape_pairs=((0, 1), (1, 0))),), "duplicate"),
    ((_row(shape_pairs=((1, 0), (0, 4))),), "missing point"),
    ((_row(world=1),), "missing point"),
    ((_row(end_s=1.2),), "boundary"),
    ((_row(end_s=1.5),), "missing point"),
])
def test_bad_claims_fail(rows, reason):
    with pytest.raises(ValueError, match=reason):
        _bind(_batch(), *rows)


def test_missing_evidence_and_wrong_reversed_body():
    batch = _batch()
    with pytest.raises(ValueError, match="recapture"):
        _bind(replace(batch, contact_points=None), _row())
    batch.contact_points["body0"][0] = 10
    with pytest.raises(ValueError, match="shape and body"):
        _bind(batch, _row())


def test_context_only_cannot_fund_even_with_positive_power():
    result = _bind(_batch(), _row(), interval=(1., 1.))
    assert result.clock[0].points[0].status == "context"
    with pytest.raises(ValueError, match="boundary"):
        _bind(_batch(), _row(), interval=(1.1, 2.))


def test_missing_duplicate_point_detected_by_captured_counts():
    batch = _batch()
    batch.contact_points["captured_counts"] = np.array([6, 0, 1, 1])
    with pytest.raises(ValueError, match="count"):
        _bind(batch, _row())


def test_capture_shape_union_uses_exact_measured_contributors():
    batch = _batch()
    data = batch.contact_points
    columns = ("world", "shape0", "shape1", "body0", "body1")
    pairs = {k: data[k][[1, 2, 3, 4, 5, 6]] for k in columns}
    pairs["substep_index"] = np.array([0, 0, 0, 0, 2, 3], np.int32)
    pairs["substep_time_s"] = data["substep_time_s"][pairs["substep_index"]]
    batch = replace(batch, substep_forces=pairs)
    row = _row(start_s=1.5, end_s=2., shape_pairs=((0, 1), (0, 2)))
    result = _bind(batch, row)
    assert result.clock[2].points[0].owner == result.rows[0]
    assert result.clock[3].points[0].owner == result.rows[0]
    pairs["substep_index"][2] = 2
    with pytest.raises(ValueError, match="clock"):
        _bind(batch, row)
