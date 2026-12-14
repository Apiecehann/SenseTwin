"""Capture ordering and endpoint validation for contact artifacts."""
from __future__ import annotations


def order(manifest, batches):
    for before, after in zip(batches, batches[1:]):
        sample_order(before, after)
    for name in ("sample_index", "capture_sequence"):
        sequence_order(manifest, batches, name)


def sample_order(before, after):
    if (after.sample_index <= before.sample_index
            or after.time_s <= before.time_s):
        raise ValueError("artifact samples are out of order")


def sequence_order(manifest, batches, name):
    values = [getattr(batch, name) for batch in batches]
    if values != sorted(values) or not increasing(values):
        raise ValueError(f"artifact {name} is out of order")
    if endpoints(values) != (manifest[f"first_{name}"],
                             manifest[f"last_{name}"]):
        raise ValueError("artifact endpoint metadata disagrees")


def endpoints(values):
    return (values[0] if values else None, values[-1] if values else None)


def increasing(values):
    return all(a < b for a, b in zip(values, values[1:]))
