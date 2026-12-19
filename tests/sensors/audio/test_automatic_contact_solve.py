"""A solved batch is usable only with complete producer coverage."""
from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_point_io import (
    PointReader, write_points,
)
from sensetwin.sensors.audio.automatic_contact_solve import seal
from tests.sensors.audio.test_point_binding import _batch, _bind, _row


def _verified():
    batch = _batch()
    data = batch.contact_points
    data["solver_row"] = np.array([0, 2, 3, 5, 6, 0, 0], np.int32)
    data["solve_sequence"] = np.array([21] * 5 + [23, 24], np.int32)
    data["captured_counts"] = data["point_count"].copy()
    seal(data)
    return batch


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
