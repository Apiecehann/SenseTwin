"""Version-5 numeric schemas and semantic units for contact artifacts."""
from __future__ import annotations

SCHEMA_VERSION = 5
BASE_WIDTHS = {"contacts": 27, "contact_poses": 10, "event_poses": 10}
V4_WIDTHS = {**BASE_WIDTHS, "pair_summaries": 23, "pair_impact_runs": 17}
WIDTHS = {**BASE_WIDTHS, "pair_summaries": 23, "pair_impact_runs": 25}
ARRAY_KEYS = {
    "sample": list(WIDTHS),
    "sequence": ["contacts", "pair_summaries"],
}
BASE_UNITS = {"time": "s", "length": "m", "force": "N", "torque": "N.m"}
PAIR_SUMMARY_UNITS = {
    "world": "index", "shape0": "index", "shape1": "index",
    "substep_count": "count", "occupied_substeps": "count",
    "first_occupied_substep": "substep_index",
    "last_occupied_substep": "substep_index",
    "longest_absent_substeps": "count", "normal_impulse_ns": "N.s",
    "tangential_impulse_ns": "N.s", "friction_work_j": "J",
    "slip_distance_m": "m", "first_closing_speed_m_s": "m/s",
    "first_midpoint_world_m": "m", "first_normal_a_to_b": "unit",
    "occupancy_packed_bits": "packed_substep_bits",
}
PAIR_IMPACT_RUN_UNITS = {
    "sample_index": "index", "world": "index", "shape0": "index",
    "shape1": "index", "first_positive_substep": "substep_index",
    "first_positive_normal_impulse_ns": "N.s",
    "first_positive_closing_speed_m_s": "m/s", "midpoint_world_m": "m",
    "normal_a_to_b": "unit", "peak_substep_normal_impulse_ns": "N.s",
    "peak_substep_index": "substep_index",
    "rise_normal_impulse_ns": "N.s",
    "peak_normal_force_n": "N",
    "first_positive_relative_normal_speed_m_s": "m/s",
    "post_peak_relative_velocity_m_s": "m/s",
    "post_peak_relative_angular_velocity_rad_s": "rad/s",
    "substep_time_s": "s",
}
V4_PAIR_IMPACT_RUN_UNITS = {
    name: unit for name, unit in PAIR_IMPACT_RUN_UNITS.items()
    if name not in ("first_positive_relative_normal_speed_m_s",
                    "post_peak_relative_velocity_m_s",
                    "post_peak_relative_angular_velocity_rad_s",
                    "substep_time_s")}
UNITS = {**BASE_UNITS, "impulse": "N.s", "friction_work": "J",
         "slip_distance": "m", "closing_speed": "m/s"}
