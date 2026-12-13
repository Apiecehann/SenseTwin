"""Validation helpers for portable automatic-contact artifact data."""
from __future__ import annotations

import math
import numpy as np

SCHEMA_VERSION = 3
_BASE_WIDTHS = {"contacts": 27, "contact_poses": 10, "event_poses": 10}
WIDTHS = {**_BASE_WIDTHS, "pair_summaries": 24}
VERSION_WIDTHS = {1: _BASE_WIDTHS, 2: {**_BASE_WIDTHS,
                                    "pair_summaries": 23}, 3: WIDTHS}
_BASE_UNITS = {"time": "s", "length": "m", "force": "N", "torque": "N.m"}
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
    "first_contact_normal_impulse_ns": "N.s",
}
UNITS = {**_BASE_UNITS, "impulse": "N.s", "friction_work": "J",
         "slip_distance": "m", "closing_speed": "m/s"}
VERSION_UNITS = {1: _BASE_UNITS, 2: UNITS, 3: UNITS}
_PAIR_UNITS_V2 = {name: unit for name, unit in PAIR_SUMMARY_UNITS.items()
                  if name not in ("occupancy_packed_bits",
                                  "first_contact_normal_impulse_ns")}
VERSION_PAIR_UNITS = {2: _PAIR_UNITS_V2, 3: PAIR_SUMMARY_UNITS}
def validate_artifact_data(manifest, arrays, batches) -> None:
    """Validate restored numeric rows against their versioned manifest."""
    version = _manifest(manifest)
    _arrays(manifest, arrays)
    _batches(manifest, batches, version)
def validate_artifact_arrays(manifest, arrays) -> None:
    """Validate versioned array widths and values before reconstruction."""
    _manifest(manifest)
    _arrays(manifest, arrays)
def _manifest(manifest):
    version = manifest.get("schema_version")
    if version not in VERSION_WIDTHS:
        raise ValueError("unsupported automatic-contact schema_version")
    keys = {"cfg", "batches", "policy", "missing", "units",
            "time_semantics", "world_semantics"}
    if not keys <= manifest.keys():
        raise ValueError("automatic-contact manifest is incomplete")
    _semantics(manifest, version)
    _widths(manifest, version)
    return version
def _semantics(manifest, version):
    times = {"batch_time": "control_end", "duration": "sampling_interval"}
    if manifest["units"] != VERSION_UNITS[version]:
        raise ValueError("unsupported automatic-contact semantics")
    if manifest["time_semantics"] != times:
        raise ValueError("unsupported automatic-contact semantics")
def _widths(manifest, version):
    expected = VERSION_WIDTHS[version]
    if manifest.get("array_widths", expected) != expected:
        raise ValueError("unsupported automatic-contact array widths")
    if version in VERSION_PAIR_UNITS:
        _pair_units(manifest, version)

def _pair_units(manifest, version):
    if manifest.get("pair_summary_units") != VERSION_PAIR_UNITS[version]:
        raise ValueError("unsupported pair-summary units")

def _arrays(manifest, arrays):
    for name, width in VERSION_WIDTHS[manifest["schema_version"]].items():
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
    if name == "pair_summaries":
        return array[:, :10]
    if name != "contacts":
        return array[:, :3]
    return np.column_stack((array[:, 0], array[:, 1], array[:, 4],
                            array[:, 5:9]))

def _batches(manifest, batches, version):
    if len(batches) != len(manifest["batches"]):
        raise ValueError("artifact batch manifest count disagrees")
    capacity = _capacity(manifest)
    for batch, item in zip(batches, manifest["batches"]):
        _batch(batch, item, version, capacity)
    _order(manifest, batches)

def _capacity(manifest):
    value = manifest["cfg"].get("summary_capacity", 4096)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("summary_capacity must be a positive integer")
    return value

def _batch(batch, item, version, capacity):
    keys = ("sample_index", "capture_sequence", "time_s", "duration_s",
            "shape_labels", "body_labels", "shape_body",
            "shape_world", "body_world", "dropped_samples")
    if any(not _equal(getattr(batch, key), item[key]) for key in keys):
        raise ValueError("artifact batch metadata disagrees")
    _clock(batch)
    _maps(batch)
    _samples(batch, item)
    _summary_count(batch, item, version, capacity)

def _summary_count(batch, item, version, capacity):
    count = item.get("pair_summary_count", 0)
    _count_type(count)
    if count != len(batch.pair_summaries):
        raise ValueError("pair summary count disagrees")
    _count_bounds(count, version, capacity)

def _count_type(count):
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError("pair_summary_count must be an integer")

def _count_bounds(count, version, capacity):
    if version == 1:
        _legacy_count(count)
    if not 0 <= count <= capacity:
        raise ValueError("pair summary count exceeds summary_capacity")

def _legacy_count(count):
    if count:
        raise ValueError("schema v1 cannot contain pair summaries")

def _samples(batch, item):
    for sample in batch.contacts:
        _contact(sample, batch)
    for pose in batch.contact_body_poses + batch.event_body_poses:
        _pose(pose, batch)
    _summaries(batch)
    _occupancy(batch, item)

def _summaries(batch):
    seen = set()
    for sample in batch.pair_summaries:
        _summary_identity(sample, batch)
        key = (sample.world, sample.shape0, sample.shape1)
        if key in seen:
            raise ValueError("duplicate pair summary")
        seen.add(key)

def _occupancy(batch, item):
    rows = batch.pair_summaries
    if not rows:
        return
    values = item.get("pair_summary_occupancy", [None] * len(rows))
    _occupancy_count(values, len(rows))
    for sample, bits in zip(rows, values):
        _occupancy_matches(sample, bits)
def _occupancy_matches(sample, bits):
    if bits != sample.occupancy_packed_bits:
        raise ValueError("pair-summary occupancy metadata disagrees")
def _occupancy_count(values, count):
    if not isinstance(values, list) or len(values) != count:
        raise ValueError("pair-summary occupancy count disagrees")
def _summary_identity(sample, batch):
    names = ("world", "shape0", "shape1", "substep_count",
             "occupied_substeps", "first_occupied_substep",
             "last_occupied_substep", "longest_absent_substeps")
    for name in names:
        _integer(getattr(sample, name), name)
    _summary_order(sample)
    _ids((sample.shape0, sample.shape1), batch.shape_labels, "shape")
    for shape in (sample.shape0, sample.shape1):
        _summary_shape(shape, sample, batch)
def _summary_order(sample):
    if sample.world < 0:
        raise ValueError("summary world must be nonnegative")
    if sample.shape0 >= sample.shape1:
        raise ValueError("summary shapes must be canonical and distinct")

def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"summary {name} must be an integer")

def _summary_shape(shape, sample, batch):
    if shape == -1:
        return
    if batch.shape_world[shape] not in (-1, sample.world):
        raise ValueError("summary shape world disagrees")
    _summary_body(batch.shape_body[shape], sample, batch)

def _summary_body(body, sample, batch):
    if body == -1:
        return
    _summary_body_id(body, batch)
    if batch.body_world[body] != sample.world:
        raise ValueError("summary body world disagrees")

def _summary_body_id(body, batch):
    if body not in batch.body_labels:
        raise ValueError("summary shape body is out of bounds")

def _equal(actual, expected):
    if isinstance(expected, dict):
        expected = {int(key): value for key, value in expected.items()}
    return actual == expected

def _clock(batch):
    if (not math.isfinite(batch.time_s) or batch.time_s < 0
            or not math.isfinite(batch.duration_s) or batch.duration_s <= 0):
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

def _endpoints(v): return (v[0] if v else None, v[-1] if v else None)

def _increasing(v): return all(a < b for a, b in zip(v, v[1:]))
