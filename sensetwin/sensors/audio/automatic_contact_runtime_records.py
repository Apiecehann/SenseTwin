"""Bounded JSON conversion and replay of framed capture records."""
from __future__ import annotations

from dataclasses import fields, is_dataclass


def spool_batches(root, record_reader):
    from .automatic_contact_io_reconstruct import batch_from_dict

    for record in record_reader(root):
        if record.name != "automatic_contact.batch":
            raise ValueError("unexpected automatic-contact spool record")
        fields = dict(record.fields)
        _restore_occupancy(fields)
        yield batch_from_dict(fields)


def _restore_occupancy(fields):
    if "pair_summary_occupancy" in fields:
        return
    fields["pair_summary_occupancy"] = [
        row["occupancy_packed_bits"]
        for row in fields.get("pair_summaries", ())]


def record_batch_payload(batch) -> dict:
    from .automatic_contact_io_rows import rows
    from .automatic_contact_io_schema import WIDTHS

    value = json_value(batch)
    value["contacts"] = []
    value["pair_summary_occupancy"] = [
        row.occupancy_packed_bits for row in batch.pair_summaries]
    value["numeric_rows"] = {
        name: rows((batch,), name).reshape(
            -1, WIDTHS[name]).tolist() for name in (
            "contacts", "contact_poses", "event_poses", "pair_summaries",
            "pair_impact_runs")}
    return json_value(value)


def json_value(value):
    import numpy as np

    if is_dataclass(value):
        return {field.name: json_value(getattr(value, field.name))
                for field in fields(value)}
    return json_nonrecord(value)


def json_nonrecord(value):
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    return json_sequence(value)


def json_sequence(value):
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    return json_array(value)


def json_array(value):
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
