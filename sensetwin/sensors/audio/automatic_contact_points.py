"""Validate the same control increment before online use and replay.

Each clock row owns point_count consecutive world-frame point rows.
Substep indices restart at zero in each batch. The clock records end
times in simulation seconds, including substeps with no contacts.
"""
import numpy as np

from .automatic_contact_solve import validate_solve

CLOCK_IDS = ("sample_index", "sequence", "substep_index", "point_count")
CLOCK_SECONDS = ("substep_time_s", "duration_s")
POINT_IDS = ("world", "shape0", "shape1", "body0", "body1")
LOAD_VECTORS = (
    "point_world_m", "normal_a_to_b", "force_on_body0_world_n",
    "torque_on_body0_contact_nm",
)
FIELDS = CLOCK_IDS + CLOCK_SECONDS + POINT_IDS + LOAD_VECTORS
MOTION = (
    "relative_velocity_m_s",
    "relative_angular_velocity_rad_s", "post_relative_velocity_m_s",
    "post_relative_angular_velocity_rad_s",
)
POINT_VECTORS = LOAD_VECTORS + MOTION


def validate_increment(batch, *, sample_index, start_s, substeps):
    """Check one batch against the session cursor and physics schedule."""
    if batch.sample_index != sample_index or batch.dropped_samples:
        raise ValueError("out of order or dropped contact evidence")
    data = _required(batch)
    _clock(data, batch, start_s, substeps)
    count = int(data["point_count"].sum(dtype=np.int64))
    _columns(data, POINT_IDS, (count,), (np.int32,))
    vectors = data.keys() & set(POINT_VECTORS)
    _columns(data, vectors, (count, 3), (np.float32, np.float64))
    _geometry(data)
    from .automatic_contact_pose_track import validate_track
    validate_track(batch, data, substeps)
    validate_solve(data, count)
    from .automatic_contact_interval_schema import validate_interval
    validate_interval(data, count, substeps)
    return batch


def _required(batch):
    data = getattr(batch, "contact_points", None)
    if data is None:
        raise ValueError("missing contact_points, recapture required")
    missing = sorted(set(FIELDS).difference(data))
    if missing:
        raise ValueError(f"missing {missing}, recapture required")
    return data


def _columns(data, names, shape, types):
    for name in names:
        column = data[name]
        _layout(column, name, shape, types)
        if not np.isfinite(column).all():
            raise ValueError(f"non-finite contact evidence in {name}")


def _layout(column, name, shape, types):
    if not isinstance(column, np.ndarray):
        raise ValueError(f"expected contact array for {name}")
    if column.shape != shape or column.dtype not in types:
        raise ValueError(f"wrong shape or precision for {name}")


def _clock(data, batch, start_s, substeps):
    if substeps <= 0 or not np.isfinite(start_s):
        raise ValueError("invalid expected physics schedule")
    _columns(data, CLOCK_IDS, (substeps,), (np.int32,))
    _columns(data, CLOCK_SECONDS, (substeps,), (np.float64,))
    if not np.array_equal(data["substep_index"], np.arange(substeps)):
        raise ValueError("incomplete substep_index coverage")
    _identity(data, batch)
    _times(data, batch, start_s)


def _identity(data, batch):
    if np.any(data["sample_index"] != batch.sample_index):
        raise ValueError("contact sample_index mismatch")
    if np.any(data["sequence"] != batch.capture_sequence):
        raise ValueError("contact capture sequence mismatch")


def _times(data, batch, start_s):
    dt = data["duration_s"]
    if np.any(dt <= 0) or np.any(data["point_count"] < 0):
        raise ValueError("invalid duration_s or point_count")
    ends = data["substep_time_s"]
    if np.any(np.diff(ends, prepend=start_s) <= 0):
        raise ValueError("non-increasing contact clock")
    _same_time(start_s + np.cumsum(dt), ends)
    _same_time(dt.sum(), batch.duration_s)
    _same_time(ends[-1], batch.time_s)


def _same_time(expected, actual):
    if not np.allclose(expected, actual, atol=1e-10, rtol=1e-13):
        raise ValueError("contact clock disagrees with control interval")


def _geometry(data):
    lengths = np.linalg.norm(data["normal_a_to_b"], axis=1)
    if not np.allclose(lengths, 1.0, atol=1e-4, rtol=0):
        raise ValueError("expected unit normal_a_to_b")
    if np.any(data["shape0"] == data["shape1"]):
        raise ValueError("identical contact shapes")


def require_lossless(batch, replay):
    """Check original and restored point arrays, including signed zero."""
    original = _required(batch)
    restored = _required(replay)
    if original.keys() != restored.keys():
        raise ValueError("contact evidence fields changed during replay")
    for name, column in original.items():
        _equal(name, column, restored[name])


def _equal(name, column, other):
    _layout(other, name, column.shape, (column.dtype,))
    if column.tobytes() != other.tobytes():
        raise ValueError(f"contact evidence changed during replay: {name}")
