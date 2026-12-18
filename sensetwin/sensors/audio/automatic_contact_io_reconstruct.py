"""Reconstruct bounded batches from decoded JSON-compatible rows."""
from __future__ import annotations

from types import SimpleNamespace

from .automatic_contact_io_rows import contact, impacts, pose, summaries
from .automatic_contact_motion import MotionRecord, MemberMotion


def batch_from_dict(item):
    from .automatic_contact_io import AutomaticContactBatch

    _require_fields(item)
    rows = item["numeric_rows"]
    if rows["pair_impact_runs"] and item["member_motion"] is None:
        raise ValueError("automatic-contact impact requires member_motion")

    maps = {name: {int(key): value for key, value in _items(item[name])}
            for name in ("shape_labels", "body_labels", "shape_body",
                         "shape_world", "body_world")}
    contacts = tuple(contact(row) for row in rows["contacts"])
    return AutomaticContactBatch(
        item["sample_index"], item["capture_sequence"], item["time_s"],
        item["duration_s"], contacts,
        tuple(pose(row) for row in rows["contact_poses"]),
        tuple(pose(row) for row in rows["event_poses"]), **maps,
        dropped_samples=item["dropped_samples"],
        pair_summaries=summaries(item, rows["pair_summaries"]),
        pair_impact_runs=impacts(rows["pair_impact_runs"]),
        member_motion=motion(item["member_motion"]))


def _require_fields(item):
    for name in ("pair_summary_occupancy", "member_motion", "numeric_rows"):
        if name not in item:
            raise ValueError(f"missing automatic-contact batch {name}")


def motion(value):
    if value is None:
        return None
    names = MemberMotion.__dataclass_fields__
    members = tuple(MemberMotion(**{
        name: _motion_value(name, row) for name in names})
        for row in value["members"])
    return MotionRecord(value["time_s"], value["source"], members)


def _motion_value(name, row):
    value = row[name]
    return tuple(value) if isinstance(value, list) else value


def contact_from_dict(row):
    return contact(row)


def _items(value):
    return value.items() if hasattr(value, "items") else enumerate(value)


def unused_namespace():
    """Keep reconstruction helpers independent of capture runtime types."""
    return SimpleNamespace
