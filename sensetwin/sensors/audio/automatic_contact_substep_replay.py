"""Bind measured substep sidecars to their exact control-capture batches."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .automatic_contact_substep_io import open_contact_substeps
from .automatic_contact_substep_schema import DTYPES, WIDTHS
from .automatic_contact_measures import FIELDS, WORK

_TIME_TOLERANCE_S = 1.0e-9
_VALUE_TOLERANCE = 5.0e-5
_ABSOLUTE_TOLERANCE = 1.0e-7


def discover_substep_path(contact_path, required):
    """Resolve only the sidecar belonging to this automatic-contact capture."""
    path = Path(contact_path).with_name("contact_substeps.npz")
    if required and not path.is_file():
        raise FileNotFoundError(
            f"capture_substeps is enabled but sidecar is missing: {path}")
    return path if path.is_file() else None


def validate_substep_path(path):
    """Fail early on a malformed sidecar instead of silently falling back."""
    try:
        with open_contact_substeps(path):
            pass
    except Exception as error:
        message = f"invalid contact substep sidecar: {path}: {error}"
        raise ValueError(message) from error


class SubstepReplayCursor:
    """Sequentially attach bounded sidecar batches to control captures."""

    def __init__(self, path):
        self.reader = open_contact_substeps(path)
        self._iterator = iter(self.reader.iter_batches())
        self._arrays = None
        self._index = 0

    def take(self, control):
        """Validate the measured sums of a single control sample."""
        fields = self.reader.fields
        rows = {name: [] for name in fields}
        seen = set()
        while self._next_sample() == control.sample_index:
            values = {name: self._value(name) for name in fields}
            self._validate_row(values, control, seen)
            for name in fields:
                rows[name].append(values[name])
            self._index += 1
        arrays = _stack_rows(rows)
        _validate_capture_totals(control, arrays)
        return arrays

    def finish(self):
        """Reject sidecar samples outside the accompanying contact capture."""
        if self._next_sample() is not None:
            raise ValueError(
                "substep sidecar has samples outside contact capture")

    def close(self):
        self.reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    def _next_sample(self):
        if (self._arrays is not None
                and self._index < len(self._arrays["sequence"])):
            return int(self._arrays["sample_index"][self._index].item())
        self._arrays = next(self._iterator, None)
        self._index = 0
        if self._arrays is None or not len(self._arrays["sequence"]):
            return None
        return int(self._arrays["sample_index"][0].item())

    def _value(self, name):
        value = self._arrays[name][self._index]
        return value.copy() if WIDTHS[name] == 3 else value.item()

    def _validate_row(self, row, control, seen):
        _validate_finite(row)
        _validate_identity(row, control)
        summary = _matching_summary(control, row)
        _validate_substep_clock(row, control, summary)
        key = _row_key(row)
        if key in seen:
            raise ValueError("duplicate measured substep row")
        seen.add(key)
        _validate_measures(row)


def attach_substeps_to_batches(path, batches):
    """Return control batches carrying one validated sidecar slice each."""
    from dataclasses import replace

    batches = tuple(batches)
    with SubstepReplayCursor(path) as cursor:
        attached = tuple(replace(batch, substep_forces=cursor.take(batch))
                         for batch in batches)
        cursor.finish()
    return attached


def _stack_rows(rows):
    return {name: np.asarray(rows[name], dtype=np.dtype(DTYPES[name])).reshape(
        -1, WIDTHS[name]) for name in rows}


def _validate_finite(row):
    if not all(np.all(np.isfinite(value)) for value in row.values()):
        raise ValueError("substep sidecar contains non-finite measurements")


def _validate_identity(row, control):
    _validate_sequence(row, control)
    _validate_shapes(row)
    _validate_bodies(row, control)


def _validate_sequence(row, control):
    if int(row["sequence"]) != control.capture_sequence:
        raise ValueError(
            "substep capture sequence disagrees with control batch")


def _validate_shapes(row):
    if int(row["world"]) < 0 or int(row["shape0"]) >= int(row["shape1"]):
        raise ValueError(
            "substep world or canonical shape identity is invalid")
    if int(row["substep_index"]) < 0:
        raise ValueError("substep index must be non-negative")


def _validate_bodies(row, control):
    for shape, body in ((row["shape0"], row["body0"]),
                        (row["shape1"], row["body1"])):
        expected = _shape_body(control, int(shape))
        if expected is None or int(body) != expected:
            raise ValueError(
                "substep body identity disagrees with control batch")


def _validate_substep_clock(row, control, summary):
    _validate_substep_index(row, summary)
    dt = control.duration_s / summary.substep_count
    index = int(row["substep_index"])
    expected = control.time_s - control.duration_s + (index + 1) * dt
    points = getattr(control, "contact_points", None)
    if points is not None and "fault_count" in points:
        expected = points["substep_time_s"][index]
    if not np.isclose(row["substep_time_s"], expected, rtol=0.0,
                      atol=_TIME_TOLERANCE_S):
        raise ValueError("substep timestamp disagrees with control clock")


def _validate_substep_index(row, summary):
    if int(row["substep_index"]) >= summary.substep_count:
        raise ValueError("substep index exceeds control capture")
    if int(row["world"]) != summary.world:
        raise ValueError("substep world disagrees with pair summary")


def _validate_measures(row):
    _validate_nonnegative(row)
    _validate_normal(row)


def _validate_nonnegative(row):
    names = ("normal_impulse_ns", "friction_work_j", "slip_distance_m")
    for name in (*names, *FIELDS):
        if row[name] < 0.0:
            raise ValueError(f"substep {name} must be non-negative")


def _validate_normal(row):
    normal = np.asarray(row["normal_a_to_b"], dtype=np.float64)
    if abs(np.linalg.norm(normal) - 1.0) > 1.0e-5:
        raise ValueError("substep normal must be a unit vector")


def _matching_summary(control, row):
    identity = (int(row["world"]), int(row["shape0"]), int(row["shape1"]))
    found = tuple(summary for summary in control.pair_summaries
                  if (summary.world, summary.shape0, summary.shape1)
                  == identity)
    if len(found) != 1:
        raise ValueError("substep row has no unique matching pair summary")
    return found[0]


def _shape_body(control, shape):
    values = control.shape_body
    if hasattr(values, "get"):
        return values.get(shape)
    return values[shape] if 0 <= shape < len(values) else None


def _row_key(row):
    return tuple(int(row[name]) for name in (
        "world", "shape0", "shape1", "body0", "body1", "substep_index"))


def _validate_capture_totals(control, arrays):
    summaries = {(row.world, row.shape0, row.shape1): row
                 for row in control.pair_summaries}
    for identity, summary in summaries.items():
        selected = _identity_mask(arrays, identity)
        _compare_work(arrays, selected, summary)
        _compare_total("normal impulse",
                       arrays["normal_impulse_ns"][selected].sum(),
                       summary.normal_impulse_ns)
        _compare_total("tangential impulse",
                       arrays["tangential_impulse_ns"][selected].sum(axis=0),
                       summary.tangential_impulse_ns)
        _compare_total(
            "friction work", arrays["friction_work_j"][selected].sum(),
            summary.friction_work_j)
        _compare_total(
            "slip distance", arrays["slip_distance_m"][selected].sum(),
            summary.slip_distance_m)


def _compare_work(arrays, selected, summary):
    for name in WORK:
        total = arrays[name][selected].sum(dtype=np.float64)
        _compare_total(name, total, getattr(summary, name))


def _identity_mask(arrays, identity):
    return ((arrays["world"].reshape(-1) == identity[0])
            & (arrays["shape0"].reshape(-1) == identity[1])
            & (arrays["shape1"].reshape(-1) == identity[2]))


def _compare_total(label, actual, expected):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    tolerance = _ABSOLUTE_TOLERANCE + _VALUE_TOLERANCE * np.abs(expected)
    if np.any(np.abs(actual - expected) > tolerance):
        raise ValueError(f"substep {label} total disagrees with pair summary")
