"""Independent pickle-free schema for measured pair-substep force evidence."""
from __future__ import annotations

from .automatic_contact_measures import FIELDS, MEASURE_UNITS

SCHEMA_VERSION = 2
FIELD_ORDER = (
    "substep_time_s", "sequence", "sample_index", "world", "shape0", "shape1",
    "body0", "body1", "substep_index", "normal_impulse_ns",
    "tangential_impulse_ns", "friction_work_j", "slip_distance_m",
    "normal_a_to_b", "midpoint_world_m",
    *FIELDS,
)
DTYPES = {
    **dict.fromkeys(FIELDS, "float32"),
    "substep_time_s": "float64", "sequence": "int32",
    "sample_index": "int32", "world": "int32", "shape0": "int32",
    "shape1": "int32", "body0": "int32", "body1": "int32",
    "substep_index": "int32", "normal_impulse_ns": "float32",
    "tangential_impulse_ns": "float32", "friction_work_j": "float32",
    "slip_distance_m": "float32", "normal_a_to_b": "float32",
    "midpoint_world_m": "float32",
}
WIDTHS = {name: 3 if name in (
    "tangential_impulse_ns", "normal_a_to_b", "midpoint_world_m") else 1
    for name in FIELD_ORDER}
UNITS = {
    **MEASURE_UNITS,
    "substep_time_s": "s", "sequence": "1", "sample_index": "1",
    "world": "1", "shape0": "1", "shape1": "1", "body0": "1",
    "body1": "1", "substep_index": "1", "normal_impulse_ns": "N*s",
    "tangential_impulse_ns": "N*s", "friction_work_j": "J",
    "slip_distance_m": "m", "normal_a_to_b": "1", "midpoint_world_m": "m",
}
ROW_BYTES = 88 + 4 * len(FIELDS)
