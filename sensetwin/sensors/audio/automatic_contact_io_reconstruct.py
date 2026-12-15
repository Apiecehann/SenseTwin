"""Reconstruct bounded batches from decoded JSON-compatible rows."""
from __future__ import annotations

from types import SimpleNamespace

from .automatic_contact_io_rows import contact, impacts, pose, summaries
from .automatic_contact_motion import MotionRecord, MemberMotion


def batch_from_dict(item):
    from .automatic_contact_io import AutomaticContactBatch

    item.setdefault("pair_summary_occupancy", [])

    maps = {name: {int(key): value for key, value in _items(item[name])}
            for name in ("shape_labels", "body_labels", "shape_body",
                         "shape_world", "body_world")}
    rows = item.get("numeric_rows", {})
    contacts = tuple(contact(row) for row in rows.get("contacts", ()))
    return AutomaticContactBatch(
        item["sample_index"], item["capture_sequence"], item["time_s"],
        item["duration_s"], contacts,
        tuple(pose(row) for row in rows.get("contact_poses", ())),
        tuple(pose(row) for row in rows.get("event_poses", ())), **maps,
        dropped_samples=item["dropped_samples"],
        pair_summaries=summaries(item, rows.get("pair_summaries", ())),
        pair_impact_runs=impacts(rows.get("pair_impact_runs", ()),
                                 legacy=item.get("schema_version") == 4),
        member_motion=motion(item.get("member_motion")))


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
