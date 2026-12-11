"""Validation helpers for portable automatic-contact artifact data."""
from __future__ import annotations

import math
import numpy as np

SCHEMA_VERSION = 1
WIDTHS = {"contacts": 27, "contact_poses": 10, "event_poses": 10}
UNITS = {"time": "s", "length": "m", "force": "N", "torque": "N.m"}


def validate_artifact_data(manifest, arrays, batches) -> None:
    """Validate restored numeric rows against their versioned manifest."""
    _manifest(manifest)
    _arrays(arrays)
    _batches(manifest, batches)


def _manifest(manifest):
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported automatic-contact schema_version")
    keys = {"cfg", "batches", "policy", "missing", "units",
            "time_semantics", "world_semantics"}
    if not keys <= manifest.keys():
        raise ValueError("automatic-contact manifest is incomplete")
    _semantics(manifest)


def _semantics(manifest):
    times = {"batch_time": "control_end", "duration": "sampling_interval"}
    if manifest["units"] != UNITS or manifest["time_semantics"] != times:
        raise ValueError("unsupported automatic-contact semantics")


def _arrays(arrays):
    for name, width in WIDTHS.items():
        _array(name, arrays[name], width)


def _array(name, array, width):
    _numeric_array(name, array, width)
    indices = _indices(name, array)
    if not np.equal(indices, np.floor(indices)).all():
        raise ValueError("artifact indices must be integers")

def _numeric_array(name, array, width):
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(f"{name} has invalid array width")
    if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite numeric values")


def _indices(name, array):
    if name != "contacts":
        return array[:, :3]
    return np.column_stack((array[:, 0], array[:, 1], array[:, 4],
                            array[:, 5:9]))


def _batches(manifest, batches):
    if len(batches) != len(manifest["batches"]):
        raise ValueError("artifact batch manifest count disagrees")
    for batch, item in zip(batches, manifest["batches"]):
        _batch(batch, item)
    _order(manifest, batches)


def _batch(batch, item):
    keys = ("sample_index", "capture_sequence", "time_s", "duration_s",
            "shape_labels", "body_labels", "shape_body",
            "shape_world", "body_world", "dropped_samples")
    if any(not _equal(getattr(batch, key), item[key]) for key in keys):
        raise ValueError("artifact batch metadata disagrees")
    _clock(batch)
    _maps(batch)
    _samples(batch)

def _samples(batch):
    for sample in batch.contacts:
        _contact(sample, batch)
    for pose in batch.contact_body_poses + batch.event_body_poses:
        _pose(pose, batch)


def _equal(actual, expected):
    if isinstance(expected, dict):
        expected = {int(key): value for key, value in expected.items()}
    return actual == expected


def _clock(batch):
    if batch.duration_s <= 0 or batch.time_s < 0:
        raise ValueError("artifact capture clock is invalid")


def _maps(batch):
    _labels(batch)
    _shape_maps(batch)
    if set(batch.body_world) != set(batch.body_labels):
        raise ValueError("body_world map length disagrees with labels")

def _shape_maps(batch):
    for name in ("shape_body", "shape_world"):
        if set(getattr(batch, name)) != set(batch.shape_labels):
            raise ValueError(f"{name} map length disagrees with labels")

def _labels(batch):
    labels = (tuple(batch.shape_labels.values())
              + tuple(batch.body_labels.values()))
    if not all(isinstance(value, str) for value in labels):
        raise ValueError("artifact labels must be strings")


def _contact(sample, batch):
    _ids((sample.shape0, sample.shape1), batch.shape_labels, "shape")
    _ids((sample.body0, sample.body1), batch.body_labels, "body")
    _shape_worlds(sample, batch)
    _body_worlds(sample, batch)

def _shape_worlds(sample, batch):
    for shape in (sample.shape0, sample.shape1):
        _shape_world(shape, sample, batch)

def _shape_world(shape, sample, batch):
    if shape == -1:
        return
    world = batch.shape_world[shape]
    if world >= 0 and world != sample.world:
        raise ValueError("contact shape world disagrees")

def _body_worlds(sample, batch):
    for body in (sample.body0, sample.body1):
        if body != -1 and batch.body_world[body] != sample.world:
            raise ValueError("contact body world disagrees")

def _ids(values, labels, name):
    for value in values:
        if value != -1 and value not in labels:
            raise ValueError(f"contact {name} id is out of bounds")


def _pose(pose, batch):
    _quaternion(pose.quaternion_world_xyzw)
    if pose.body_id == -1:
        return
    if pose.body_id not in batch.body_labels:
        raise ValueError("pose body id is out of bounds")
    _pose_world(pose, batch)

def _pose_world(pose, batch):
    if batch.body_world[pose.body_id] != pose.world:
        raise ValueError("pose body world disagrees")


def _quaternion(quat):
    if abs(math.sqrt(sum(value * value for value in quat)) - 1.0) > 1e-6:
        raise ValueError("artifact quaternion must be unit length")

def _order(manifest, batches):
    for before, after in zip(batches, batches[1:]):
        _sample_order(before, after)
    for name in ("sample_index", "capture_sequence"):
        _sequence_order(manifest, batches, name)


def _sample_order(before, after):
    if (after.sample_index <= before.sample_index
            or after.time_s <= before.time_s):
        raise ValueError("artifact samples are out of order")


def _sequence_order(manifest, batches, name):
    values = [getattr(batch, name) for batch in batches]
    if values != sorted(values) or not _increasing(values):
        raise ValueError(f"artifact {name} is out of order")
    if _endpoints(values) != (manifest[f"first_{name}"],
                              manifest[f"last_{name}"]):
        raise ValueError("artifact endpoint metadata disagrees")

def _endpoints(values):
    return (values[0] if values else None, values[-1] if values else None)

def _increasing(values):
    return all(after > before for before, after in zip(values, values[1:]))
