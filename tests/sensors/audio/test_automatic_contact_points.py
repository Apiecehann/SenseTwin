"""Physical increments shared by live sensing and high precision replay."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_io import AutomaticContactBatch
from sensetwin.sensors.audio.automatic_contact_points import (
    CLOCK_IDS, POINT_IDS, POINT_VECTORS, require_lossless, validate_increment,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_work import signed_work_j


def _batch(count=2):
    points = {k: np.zeros(2, np.int32) for k in CLOCK_IDS}
    points["sequence"][:] = 7
    points["substep_index"][1] = 1
    points["point_count"][0] = count
    points["substep_time_s"] = np.array([1.25, 1.5])
    points["duration_s"] = np.array([.25, .25])
    points.update({k: np.zeros(count, np.int32) for k in POINT_IDS})
    points["shape1"][:] = 1
    points["body1"][:] = 1
    points.update({k: np.zeros((count, 3)) for k in POINT_VECTORS})
    points["normal_a_to_b"][:, 2] = 1
    return AutomaticContactBatch(
        0, 7, 1.5, .5, (), (), (), {}, {}, {0: 0, 1: 1},
        {0: 0, 1: 0}, {0: 0, 1: 0}, contact_points=points)


def _validate(batch):
    return validate_increment(batch, sample_index=0, start_s=1., substeps=2)


def test_signed_point_work_keeps_returns_and_free_couples():
    batch = _batch()
    data = batch.contact_points
    data["force_on_body0_world_n"][:] = [4, 0, -8]
    data["relative_velocity_m_s"][:] = [[-2, 0, 1], [1, 0, 0]]
    data["torque_on_body0_contact_nm"][0] = [0, 4, -4]
    data["relative_angular_velocity_rad_s"][0] = [0, -3, 4]
    work = signed_work_j(_validate(batch).contact_points)
    np.testing.assert_array_equal(work, [[-2, -2, -3, -4], [0, 1, 0, 0]])
    assert work[:, 1].sum() == -1


def test_measured_empty_interval_differs_from_missing():
    batch = _batch(0)
    assert signed_work_j(_validate(batch).contact_points).shape == (0, 4)
    with pytest.raises(ValueError, match="recapture"):
        _validate(replace(batch, contact_points=None))
    del batch.contact_points["relative_velocity_m_s"]
    with pytest.raises(ValueError, match="relative_velocity_m_s"):
        _validate(batch)


@pytest.mark.parametrize("field,value", [
    ("point_count", 1), ("sequence", 3), ("substep_index", 1),
    ("duration_s", 0), ("substep_time_s", 1.24),
    ("force_on_body0_world_n", np.nan), ("normal_a_to_b", 0),
])
def test_inconsistent_evidence_fails(field, value):
    batch = _batch()
    batch.contact_points[field][0] = value
    with pytest.raises(ValueError):
        _validate(batch)


def test_session_cursor_rejects_repeated_or_incomplete_steps():
    batch = _batch()
    with pytest.raises(ValueError, match="order"):
        validate_increment(batch, sample_index=1, start_s=1.5, substeps=2)
    with pytest.raises(ValueError, match="shape"):
        validate_increment(batch, sample_index=0, start_s=1., substeps=3)
    with pytest.raises(ValueError, match="dropped"):
        _validate(replace(batch, dropped_samples=1))


def test_raw_replay_preserves_bits_independent_of_online_precision():
    batch = _batch()
    field = "point_world_m"
    batch.contact_points[field][0] = np.nextafter(1., 2.)
    stream = BytesIO()
    np.savez(stream, **batch.contact_points)
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as archive:
        replay = replace(batch, contact_points=dict(archive))
    require_lossless(_validate(batch), _validate(replay))
    values = replay.contact_points[field]
    values[:] = values.astype(np.float32)
    with pytest.raises(ValueError, match=field):
        require_lossless(batch, replay)
