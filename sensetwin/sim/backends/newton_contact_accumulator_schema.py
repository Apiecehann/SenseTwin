"""Fixed table schemas and Warp aliases for acoustic pair accumulation."""
from __future__ import annotations

import warp as wp

I32 = wp.array(dtype=wp.int32)
F32 = wp.array(dtype=wp.float32)
V3 = wp.array(dtype=wp.vec3)
Xform = wp.array(dtype=wp.transform)
Spatial = wp.array(dtype=wp.spatial_vector)

PAIR_SPECS = (
    ("world", wp.int32, -1), ("shape0", wp.int32, -1),
    ("shape1", wp.int32, -1), ("first_occupied", wp.int32, -1),
    ("last_occupied", wp.int32, -1),
    ("occupied_substeps", wp.int32, 0),
    ("longest_absent_substeps", wp.int32, 0),
    ("normal_impulse_ns", wp.float32, 0.0),
    ("tangential_impulse_ns", wp.vec3, 0.0),
    ("friction_work_j", wp.float32, 0.0),
    ("slip_distance_m", wp.float32, 0.0),
    ("first_closing_speed_m_s", wp.float32, 0.0),
    ("first_midpoint_world_m", wp.vec3, 0.0),
    ("first_normal_a_to_b", wp.vec3, 0.0),
    ("occupancy_word_0", wp.int32, 0), ("occupancy_word_1", wp.int32, 0),
    ("occupancy_word_2", wp.int32, 0), ("occupancy_word_3", wp.int32, 0),
    ("occupancy_word_4", wp.int32, 0), ("occupancy_word_5", wp.int32, 0),
    ("occupancy_word_6", wp.int32, 0), ("occupancy_word_7", wp.int32, 0),
)
PAIR_FIELDS = tuple(name for name, _dtype, _fill in PAIR_SPECS)
RUN_FIELDS = (
    "world", "shape0", "shape1", "first_positive_substep",
    "first_positive_normal_impulse_ns",
    "first_positive_closing_speed_m_s", "midpoint_world_m",
    "normal_a_to_b", "peak_substep_normal_impulse_ns", "peak_substep_index",
    "rise_normal_impulse_ns",
    "peak_normal_force_n",
    "post_peak_relative_velocity_m_s",
    "post_peak_relative_angular_velocity_rad_s",
)
RUN_SPECS = (
    ("world", wp.int32, -1), ("shape0", wp.int32, -1),
    ("shape1", wp.int32, -1), ("first_positive_substep", wp.int32, -1),
    ("first_positive_normal_impulse_ns", wp.float32, 0.0),
    ("first_positive_closing_speed_m_s", wp.float32, 0.0),
    ("midpoint_world_m", wp.vec3, 0.0),
    ("normal_a_to_b", wp.vec3, 0.0),
    ("peak_substep_normal_impulse_ns", wp.float32, 0.0),
    ("peak_substep_index", wp.int32, -1),
    ("rise_normal_impulse_ns", wp.float32, 0.0),
    ("peak_normal_force_n", wp.float32, 0.0),
    ("post_peak_relative_velocity_m_s", wp.vec3, 0.0),
    ("post_peak_relative_angular_velocity_rad_s", wp.vec3, 0.0),
)


# One row is 78 bytes once stored: 62 bytes of numeric arrays and
# 16 bytes of float64 clock/sample metadata.
SUBSTEP_SPECS = (
    ("substep_time_s", wp.float64, 0.0),
    ("sequence", wp.int32, 0),
    ("sample_index", wp.int32, -1),
    ("world", wp.int32, 0),
    ("shape0", wp.int32, -1),
    ("shape1", wp.int32, -1),
    ("body0", wp.int32, -1),
    ("body1", wp.int32, -1),
    ("substep_index", wp.int32, 0),
    ("normal_impulse_ns", wp.float32, 0.0),
    ("tangential_impulse_ns", wp.vec3, 0.0),
    ("friction_work_j", wp.float32, 0.0),
    ("slip_distance_m", wp.float32, 0.0),
    ("normal_a_to_b", wp.vec3, 0.0),
    ("midpoint_world_m", wp.vec3, 0.0),
)
SUBSTEP_FIELDS = tuple(name for name, _dtype, _fill in SUBSTEP_SPECS)
SUBSTEP_RECORD_ORDER = (
    "sequence", "sample_index", "world", "shape0", "shape1", "body0",
    "body1", "substep_time_s", "substep_index", "normal_impulse_ns",
    "tangential_impulse_ns", "friction_work_j", "slip_distance_m",
    "normal_a_to_b", "midpoint_world_m",
)
SUBSTEP_PACK_ORDER = (
    "sequence", "sample_index", "world", "shape0", "shape1", "body0",
    "body1", "substep_time_s", "substep_index", "normal_impulse_ns",
    "tangential_impulse_ns", "friction_work_j", "slip_distance_m",
    "normal_a_to_b", "midpoint_world_m",
)
RUN_SCRATCH_SPECS = (
    ("active_substep", wp.int32, -1),
    *((name, dtype, fill) for name, dtype, fill in RUN_SPECS[3:]),
    ("positive_run_impulse_ns", wp.float32, 0.0),
)
RUN_COLUMNS = (
    ("sample_index", wp.int32),
    *(name for name, _dtype, _fill in RUN_SPECS),
)
DRAIN_SPECS = (
    ("substep_count", wp.int32, 1), ("capture_sequence", wp.int32, 1),
    ("duration_s", wp.float32, 1), ("overflowed", wp.int32, 1),
    ("dropped_contact_rows", wp.int32, 1),
    ("dropped_impact_runs", wp.int32, 1),
    ("impact_run_count", wp.int32, 1),
    ("invalid_contact_normals", wp.int32, 1),
    ("first_invalid_contact_row", wp.int32, 1),
    ("first_invalid_contact_world", wp.int32, 1),
    ("first_invalid_contact_shape0", wp.int32, 1),
    ("first_invalid_contact_shape1", wp.int32, 1),
    ("first_invalid_contact_normal", wp.vec3, 1),
)
INVALID_NORMAL_FIELDS = (
    "invalid_contact_normals", "first_invalid_contact_row",
    "first_invalid_contact_world", "first_invalid_contact_shape0",
    "first_invalid_contact_shape1", "first_invalid_contact_normal",
)
