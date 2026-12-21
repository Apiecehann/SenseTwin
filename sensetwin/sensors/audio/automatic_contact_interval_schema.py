"""Validate the additional surface evidence in point stream version 3."""

import numpy as np

from .pbr_engine.core.point_binding import InputFault, Step
from .automatic_contact_points import MOTION, _columns, _layout

VERSION = 3
LEGACY = 2
_ANCHORS = ("point0_local_m", "point1_local_m")
_SURFACE = (*_ANCHORS, "raw_normal_a_to_b")
_GAP = ("signed_gap_m", "inclusion_margin_m")
_IDS = ("world", "shape0", "shape1", "solver_row", "code")
_RAW = (*_ANCHORS, "normal_a_to_b", "force_on_body0_world_n",
        "torque_on_body0_contact_nm")
_FAULT_IDS = tuple("fault_" + key for key in _IDS)
_FAULT_RAW = tuple("fault_" + key for key in _RAW)
_EXTENDED = {"fault_count", *_FAULT_IDS, *_FAULT_RAW, *_SURFACE,
             "gap_valid", "inclusion_margin_m", "pose0", "pose1"}
_REQUIRED = _EXTENDED | {*_GAP, *MOTION, "solve_checksum", "body_pose_pre"}


def version(data):
    return LEGACY if _EXTENDED.isdisjoint(data) else VERSION


def validate_interval(data, count, steps):
    if version(data) == LEGACY:
        return
    missing = _REQUIRED.difference(data)
    if missing:
        raise ValueError(f"missing interval evidence {sorted(missing)}")
    _surface(data, count)
    _validate_faults(data, steps)


def _surface(data, count):
    _columns(data, _SURFACE, (count, 3), (np.float32,))
    _columns(data, ("pose0", "pose1"), (count, 7), (np.float32,))
    _columns(data, _GAP, (count,), (np.float32,))
    _columns(data, ("gap_valid",), (count,), (np.int32,))
    if not np.isin(data["gap_valid"], (0, 1)).all():
        raise ValueError("invalid signed gap availability")
    _frames(data)
    if not _consistent(data):
        raise ValueError("raw normal inconsistent with contact")


def _frames(data):
    for name in ("pose0", "pose1"):
        norms = np.linalg.norm(data[name][:, 3:], axis=1)
        if not np.allclose(norms, 1., rtol=1e-5):
            raise ValueError("invalid surface frame")


def _consistent(data):
    raw = data["raw_normal_a_to_b"]
    return np.allclose(raw, data["normal_a_to_b"], atol=1.01e-4, rtol=0)


def _validate_faults(data, steps):
    _columns(data, ("fault_count",), (steps,), (np.int32,))
    counts = data["fault_count"]
    if np.any(counts < 0):
        raise ValueError("negative fault count")
    count = int(counts.sum(dtype=np.int64))
    _columns(data, _FAULT_IDS, (count,), (np.int32,))
    _raw_columns(data, count)
    _reasons(data)
    if count:
        _order(data, counts)


def _raw_columns(data, count):
    for name in _FAULT_RAW:
        # Invalid values remain the original solver bits.
        _layout(data[name], name, (count, 3), (np.float32,))


def _reasons(data):
    codes = data["fault_code"]
    if np.any((codes < 1) | (codes > 5)):
        raise ValueError("unknown interval fault reason")
    a, b = data["fault_shape0"], data["fault_shape1"]
    if np.any(((a < 0) | (b <= a)) & (codes != 5)):
        raise ValueError("invalid fault identity")


def _order(data, counts):
    rows = data["fault_solver_row"]
    steps = np.repeat(data["substep_index"], counts)
    unordered = (np.diff(steps) == 0) & (np.diff(rows) <= 0)
    if np.any(rows < 0) or np.any(unordered):
        raise ValueError("invalid fault row order")
    valid = np.repeat(data["substep_index"], data["point_count"])
    measured = set(zip(valid, data["solver_row"], strict=True))
    if not measured.isdisjoint(zip(steps, rows, strict=True)):
        raise ValueError("solver row counted as both measured and invalid")


def interval_clock(data, edges, points):
    first = 0
    invalid = 0
    for index, count in enumerate(data["point_count"]):
        stop = first + int(count)
        faults = _faults(data, index, invalid)
        yield Step(index, edges[index], edges[index + 1],
                   points[first:stop], faults=faults)
        first = stop
        invalid += len(faults)


def _faults(data, index, first):
    if "fault_count" not in data:
        return ()
    stop = first + int(data["fault_count"][index])
    return tuple(_fault(data, i) for i in range(first, stop))


def _fault(data, i):
    a, b = int(data["fault_shape0"][i]), int(data["fault_shape1"][i])
    key = int(data["fault_world"][i]), (a, b)
    return InputFault(i, int(data["fault_code"][i]), key)
