"""A solved batch is usable only with complete producer coverage."""
from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_impact_lineage import (
    normal_binding,
)
from sensetwin.sensors.audio.automatic_contact_point_binding import (
    BindingCursor,
)
from sensetwin.sensors.audio.automatic_contact_point_io import (
    PointReader, write_points,
)
from sensetwin.sensors.audio.automatic_contact_solve import seal
from tests.sensors.audio.test_point_binding import _batch, _bind, _row
from tests.sensors.audio.test_point_transport import _captures_with_points


def _verified():
    batch = _batch()
    data = batch.contact_points
    data["solver_row"] = np.array([0, 2, 3, 5, 6, 0, 0], np.int32)
    data["solve_sequence"] = np.array([21] * 5 + [23, 24], np.int32)
    data["captured_counts"] = data["point_count"].copy()
    seal(data)
    return batch


def test_mixed_proximity_preserves_face_on_normal_selection():
    batch = _verified()
    data = batch.contact_points
    for name in ("world", "shape0", "shape1", "body0", "body1"):
        data[name][:5] = data[name][0]
    data["horizontal_face_chord"] = np.full(7, .001)
    data["solve_sequence"][1] = -1
    data["force_on_body0_world_n"][1] = 0
    seal(data)
    bound = _bind(batch, _row())
    first = bound.clock[0]
    face, = first.faces
    assert face.solve.points == first.points[:1] + first.points[2:]
    assert first.points[1].status == "ignored"
    assert first.points[1].owner == bound.rows[0]
    fresh = normal_binding(bound, interactions={face.solve.interaction})
    assert fresh.clock[0] == first
    for name, column in fresh.contact_points().items():
        assert column.tobytes() == data[name].tobytes()


@pytest.mark.parametrize("field", [
    "force_on_body0_world_n", "torque_on_body0_contact_nm",
])
def test_unsolved_tiny_wrench_blocks_claim(field):
    batch = _verified()
    data = batch.contact_points
    data["solve_sequence"][1] = -1
    data["force_on_body0_world_n"][1] = 0
    data[field][1, 2] = np.finfo(float).tiny
    seal(data)
    first = _bind(batch, _row()).clock[0]
    assert first.points[1].participates
    assert not first.coupled_solves


def test_no_verified_peer_in_same_step_and_pair():
    batch = _verified()
    data = batch.contact_points
    data["solve_sequence"][:2] = -1
    data["force_on_body0_world_n"][1] = 0
    seal(data)
    first = _bind(batch, _row()).clock[0]
    assert first.points[1].participates
    assert not first.coupled_solves


def test_measured_clock_continues_within_and_between_windows():
    a, b, c, _ = _captures_with_points()
    for batch in (a, b):
        ends = batch.contact_points["substep_time_s"]
        ends[-1] = np.nextafter(batch.time_s, np.inf)
    cursor = BindingCursor()
    first, second = cursor.bind((a, b), (), {})
    third, = cursor.bind((c,), (), {})
    assert first.clock[-1].end_s == second.clock[0].start_s
    assert second.clock[-1].end_s == third.clock[0].start_s


def test_participants_keep_one_world_and_pair_including_zero():
    batch = _verified()
    batch.contact_points["force_on_body0_world_n"][0] = 0
    seal(batch.contact_points)
    row = _row(shape_pairs=((0, 1), (0, 2)), power_w=0.)
    first, empty, *_ = _bind(batch, row).clock
    a, b = first.coupled_solves
    assert a.points == first.points[:2]
    assert b.points == first.points[2:3]
    assert a.solve_id != b.solve_id
    assert not empty.coupled_solves


def test_unverified_and_legacy_points_are_independent():
    batch = _verified()
    batch.contact_points["solve_sequence"][1] = -1
    seal(batch.contact_points)
    assert not _bind(batch, _row()).clock[0].coupled_solves
    assert not _bind(_batch(), _row()).clock[0].coupled_solves


@pytest.mark.parametrize("field,value,error", [
    ("solve_sequence", 22, "mixed solve"),
    ("solver_row", 0, "duplicate"),
    ("solver_row", 1, "inconsistent solve"),
    ("shape0", 2, "inconsistent solve"),
])
def test_changed_evidence_rejected(field, value, error):
    batch = _verified()
    batch.contact_points[field][1] = value
    with pytest.raises(ValueError, match=error):
        _bind(batch, _row())


def test_incomplete_proof():
    batch = _verified()
    del batch.contact_points["solver_row"]
    with pytest.raises(ValueError, match="missing solve"):
        _bind(batch, _row())


def test_legacy_manifest_cannot_authorize_new_proof():
    batch = _verified()
    path = BytesIO()
    header = {}
    write_points(path, lambda: (batch,), header, None, True)
    del header["mjwarp_solves"]
    with ZipFile(path) as archive:
        reader = PointReader(archive, header)
        with pytest.raises(ValueError, match="undeclared solve"):
            reader.attach(replace(batch, contact_points=None))
