"""Manifest serialization for automatic-contact artifacts."""
from __future__ import annotations

import math

from .automatic_contact_io_schema import (
    ARRAY_KEYS, PAIR_IMPACT_RUN_UNITS, PAIR_SUMMARY_UNITS, SCHEMA_VERSION,
    UNITS, WIDTHS,
)
from .automatic_contact_model import AutomaticContactPolicy
from .newton_contact import GroupFrame


def manifest(cfg, batches):
    first_sample, last_sample = endpoints(batches, "sample_index")
    first_sequence, last_sequence = endpoints(batches, "capture_sequence")
    return {
        "schema_version": SCHEMA_VERSION,
        "array_widths": WIDTHS,
        "pair_summary_units": PAIR_SUMMARY_UNITS,
        "pair_impact_run_units": PAIR_IMPACT_RUN_UNITS,
        "array_keys": ARRAY_KEYS,
        "row_counts": {
            name: sum(len(samples(batch, name)) for batch in batches)
            for name in WIDTHS},
        "solver": getattr(cfg, "solver", None),
        "backend": getattr(cfg, "backend", None),
        "units": UNITS, "time_semantics": {
            "batch_time": "control_end", "duration": "sampling_interval"},
        "world_semantics": {"body_id_-1": "global_static",
                            "shape_id_-1": "unresolved_sentinel",
                            "world": "newton_world_index"},
        "cfg": cfg_values(cfg),
        "policy": policy_values(cfg.runtime_policy()),
        "batches": [batch_values(batch) for batch in batches],
        "first_sample_index": first_sample, "last_sample_index": last_sample,
        "first_capture_sequence": first_sequence,
        "last_capture_sequence": last_sequence,
        "missing": missing(batches),
    }


def endpoints(batches, name):
    values = [getattr(batch, name) for batch in batches]
    return tuple(values[index] if values else None for index in (0, -1))


def cfg_values(cfg):
    policy = policy_values(cfg.runtime_policy())
    return {
        "shape_members": dict(cfg.shape_members),
        "body_members": dict(cfg.body_members),
        "external_shapes": list(cfg.external_shapes),
        "ignored_shapes": list(cfg.ignored_shapes),
        "external_radii_m": dict(cfg.external_radii_m),
        "body_to_member": {
            member: transform_values(value)
            for member, value in cfg.body_to_member.items()},
        "policy_values": policy["values"],
        "world_frame": policy["group_frame"],
        "summary_capacity": cfg.summary_capacity,
        "impact_run_capacity": cfg.impact_run_capacity,
        "capture_substeps": bool(getattr(cfg, "capture_substeps", False)),
    }


def transform_values(value):
    if isinstance(value, dict):
        return {name: list(value[name]) for name in (
            "position_m", "quaternion_world_xyzw")}
    return [list(value.position_m), list(value.quaternion_world_xyzw)]


def policy_values(policy):
    names = ("establish_force_n", "release_force_n",
             "establish_speed_m_s", "min_duration_s", "release_duration_s",
             "capture_radius_m", "preload_window_s",
             "impact_closing_speed_m_s", "impact_normal_impulse_ns",
             "impact_peak_force_n",
             "macro_separation_s", "friction_slip_epsilon_m_s",
             "graph_rotation_drift_deg", "graph_normal_drift_deg",
              "graph_position_drift_m", "derive_geometry_limits")
    return {"values": {name: getattr(policy, name) for name in names},
            "group_frame": frame_values(policy.group_frame)}


def frame_values(frame):
    if frame is None:
        return None
    return {"origin_world_m": list(frame.origin_world_m),
            "world_to_group_rotation": rotation(
                frame.world_to_group_rotation)}


def rotation(value):
    return None if value is None else [list(row) for row in value]


def cfg_from_values(values):
    from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg

    policy = dict(values["policy_values"])
    policy.setdefault("derive_geometry_limits", False)
    cfg = AutomaticContactCfg(
        dict(values["shape_members"]), dict(values["body_members"]),
        tuple(values["external_shapes"]), tuple(values["ignored_shapes"]),
        dict(values["external_radii_m"]),
        {member: transform_values(value)
         for member, value in values["body_to_member"].items()},
        summary_capacity=values["summary_capacity"],
        impact_run_capacity=values["impact_run_capacity"],
        capture_substeps=bool(values.get("capture_substeps", False)),
        **policy, world_frame=values["world_frame"])
    cfg.runtime_policy()
    return cfg


def policy_from_values(values):
    frame = values["group_frame"]
    group = None if frame is None else GroupFrame(
        tuple(frame["origin_world_m"]),
        rotation(frame["world_to_group_rotation"]))
    return AutomaticContactPolicy(**values["values"], group_frame=group)


def batch_values(batch):
    motion = getattr(batch, "member_motion", None)
    if batch.pair_impact_runs and motion is None:
        raise ValueError("automatic-contact impact requires member_motion")
    return {
        "sample_index": int(batch.sample_index),
        "capture_sequence": int(batch.capture_sequence),
        "time_s": float(batch.time_s),
        "duration_s": float(batch.duration_s),
        "shape_labels": map_values(batch.shape_labels),
        "body_labels": map_values(batch.body_labels),
        "shape_body": map_values(batch.shape_body),
        "shape_world": map_values(batch.shape_world),
        "body_world": map_values(batch.body_world),
        "dropped_samples": int(batch.dropped_samples),
        "pair_summary_count": len(batch.pair_summaries),
        "pair_impact_run_count": len(batch.pair_impact_runs),
        "pair_summary_occupancy": [
            row.occupancy_packed_bits for row in batch.pair_summaries],
        "member_motion": motion_values(motion),
    }


def motion_values(record):
    if record is None:
        return None
    return _json_motion(_motion_mapping(record))


def _motion_mapping(record):
    if isinstance(record, dict):
        return record
    if hasattr(record, "__dataclass_fields__"):
        from dataclasses import asdict
        return asdict(record)
    return vars(record)


def _json_motion(value):
    if isinstance(value, dict):
        return {key: _json_motion(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_motion(item) for item in value]
    return value


def map_values(values):
    items = values.items() if hasattr(values, "items") else enumerate(values)
    return {str(key): value for key, value in items}


def missing(batches):
    return {"capture_gaps": [(a.time_s, b.time_s)
                             for a, b in zip(batches, batches[1:])
                             if not consecutive(a, b)],
            "dropped_samples": sum(int(b.dropped_samples) for b in batches)}


def consecutive(a, b):
    return (b.sample_index == a.sample_index + 1
            and b.capture_sequence > a.capture_sequence
            and math.isclose(b.time_s, a.time_s + b.duration_s,
                             rel_tol=1e-9, abs_tol=1e-12))


def samples(batch, name):
    if name == "pair_summaries":
        return batch.pair_summaries
    if name == "pair_impact_runs":
        return batch.pair_impact_runs
    fields = {"contacts": "contacts", "contact_poses": "contact_body_poses",
              "event_poses": "event_body_poses"}
    return getattr(batch, fields[name])
