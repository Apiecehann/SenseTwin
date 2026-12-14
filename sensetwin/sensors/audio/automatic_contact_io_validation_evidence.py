"""Cross-row validation for reconstructed automatic-contact batches."""
from __future__ import annotations

import math

from .automatic_contact_io_validation_order import order
from .automatic_contact_summary_evidence import validate_peak_force


def batches(manifest, arrays, restored):
    if len(restored) != len(manifest["batches"]):
        raise ValueError("artifact batch manifest count disagrees")
    order(manifest, restored)
    capacity = capacities(manifest)
    for batch, item in zip(restored, manifest["batches"]):
        batch_evidence(batch, item, capacity)


def capacities(manifest):
    values = manifest["cfg"]
    names = ("summary_capacity", "impact_run_capacity")
    for name in names:
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    return values["summary_capacity"], values["impact_run_capacity"]


def batch_evidence(batch, item, capacity):
    keys = ("sample_index", "capture_sequence", "time_s", "duration_s",
            "shape_labels", "body_labels", "shape_body", "shape_world",
            "body_world", "dropped_samples")
    if any(not equal(getattr(batch, key), item[key]) for key in keys):
        raise ValueError("artifact batch metadata disagrees")
    clock(batch)
    maps(batch)
    samples(batch, item)
    counts(batch, item, capacity)


def counts(batch, item, capacity):
    bounds = (
        ("pair_summaries", "pair_summary_count", "summary_capacity"),
        ("pair_impact_runs", "pair_impact_run_count", "impact_run_capacity"),
    )
    for (name, field, capacity_name), limit in zip(bounds, capacity):
        count = item[field]
        _count_value(count, field)
        _count_bound(count, len(getattr(batch, name)), limit,
                     name, capacity_name)


def _count_value(count, field):
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError(f"{field} must be an integer")


def _count_bound(count, actual, limit, name, capacity_name):
    if count != actual or count > limit:
        raise ValueError(f"{name} count exceeds {capacity_name}")


def samples(batch, item):
    for sample in batch.contacts:
        contact(sample, batch)
    for pose in batch.contact_body_poses + batch.event_body_poses:
        pose_evidence(pose, batch)
    summaries(batch)
    occupancy(batch, item)
    impacts(batch)


def summaries(batch):
    seen = set()
    for sample in batch.pair_summaries:
        summary_identity(sample, batch)
        key = (sample.world, sample.shape0, sample.shape1)
        if key in seen:
            raise ValueError("duplicate pair summary")
        seen.add(key)


def occupancy(batch, item):
    rows = batch.pair_summaries
    values = item["pair_summary_occupancy"]
    occupancy_count(values, rows)
    for sample, bits in zip(rows, values):
        if bits != sample.occupancy_packed_bits:
            raise ValueError("pair-summary occupancy metadata disagrees")


def occupancy_count(values, rows):
    if not isinstance(values, list) or len(values) != len(rows):
        raise ValueError("pair-summary occupancy count disagrees")


def impacts(batch):
    summaries = {(row.world, row.shape0, row.shape1): row
                 for row in batch.pair_summaries}
    seen = set()
    for run in batch.pair_impact_runs:
        impact_summary(run, batch, summaries, seen)


def impact_summary(run, batch, summaries, seen):
    impact_identity(run, batch)
    key = (run.world, run.shape0, run.shape1)
    identity = (key, run.first_positive_substep)
    if identity in seen:
        raise ValueError("duplicate impact run")
    seen.add(identity)
    summary = summaries.get(key)
    if summary is None:
        raise ValueError("impact run has no pair summary")
    impact_window(run, summary, batch)


def impact_identity(run, batch):
    names = ("sample_index", "world", "shape0", "shape1",
             "first_positive_substep", "peak_substep_index")
    for name in names:
        integer(getattr(run, name), name)
    if run.sample_index != batch.sample_index:
        raise ValueError("impact run sample disagrees")
    summary_order(run)
    impact_clock(run)
    impact_shapes(run, batch)


def impact_clock(run):
    if run.first_positive_substep < 0:
        raise ValueError("impact run substep must be nonnegative")
    if run.peak_substep_index < run.first_positive_substep:
        raise ValueError("impact peak precedes first positive substep")


def impact_shapes(run, batch):
    ids((run.shape0, run.shape1), batch.shape_labels, "shape")
    for shape in (run.shape0, run.shape1):
        summary_shape(shape, run, batch)


def impact_window(run, summary, batch):
    impact_bounds(run, summary)
    impact_rise(run)
    impact_force(run)
    validate_peak_force(run, batch.duration_s / summary.substep_count)


def impact_bounds(run, summary):
    first, peak = run.first_positive_substep, run.peak_substep_index
    if not summary.first_occupied_substep <= first <= peak <= (
            summary.last_occupied_substep):
        raise ValueError("impact run lies outside occupied window")
    mask = ((1 << (peak - first + 1)) - 1) << first
    if summary.occupancy_packed_bits & mask != mask:
        raise ValueError("impact run crosses an absent substep")


def impact_rise(run):
    rise = run.rise_normal_impulse_ns
    if not math.isfinite(rise) or rise <= 0.0:
        raise ValueError("impact rise impulse must be finite and positive")
    if rise + 1.0e-6 < run.first_positive_normal_impulse_ns:
        raise ValueError("impact rise impulse is below first impulse")


def impact_force(run):
    force = run.peak_normal_force_n
    if not math.isfinite(force) or force <= 0.0:
        raise ValueError("impact peak normal force must be finite and positive")


def summary_identity(sample, batch):
    names = ("world", "shape0", "shape1", "substep_count",
             "occupied_substeps", "first_occupied_substep",
             "last_occupied_substep", "longest_absent_substeps")
    for name in names:
        integer(getattr(sample, name), name)
    summary_order(sample)
    ids((sample.shape0, sample.shape1), batch.shape_labels, "shape")
    for shape in (sample.shape0, sample.shape1):
        summary_shape(shape, sample, batch)


def summary_order(sample):
    if sample.world < 0:
        raise ValueError("summary world must be nonnegative")
    if sample.shape0 >= sample.shape1:
        raise ValueError("summary shapes must be canonical and distinct")


def integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"summary {name} must be an integer")


def summary_shape(shape, sample, batch):
    if shape == -1:
        return
    if batch.shape_world[shape] not in (-1, sample.world):
        raise ValueError("summary shape world disagrees")
    summary_body(batch.shape_body[shape], sample, batch)


def summary_body(body, sample, batch):
    if body == -1:
        return
    summary_body_id(body, batch)
    if batch.body_world[body] != sample.world:
        raise ValueError("summary body world disagrees")


def summary_body_id(body, batch):
    if body not in batch.body_labels:
        raise ValueError("summary shape body is out of bounds")


def equal(actual, expected):
    if isinstance(expected, dict):
        expected = {int(key): value for key, value in expected.items()}
    return actual == expected


def clock(batch):
    if (not math.isfinite(batch.time_s) or batch.time_s < 0
            or not math.isfinite(batch.duration_s) or batch.duration_s <= 0):
        raise ValueError("artifact capture clock is invalid")


def maps(batch):
    labels(batch)
    shape_maps(batch)
    if set(batch.body_world) != set(batch.body_labels):
        raise ValueError("body_world map length disagrees with labels")


def shape_maps(batch):
    for name in ("shape_body", "shape_world"):
        if set(getattr(batch, name)) != set(batch.shape_labels):
            raise ValueError(f"{name} map length disagrees with labels")


def labels(batch):
    labels = (tuple(batch.shape_labels.values())
              + tuple(batch.body_labels.values()))
    if not all(isinstance(value, str) for value in labels):
        raise ValueError("artifact labels must be strings")


def contact(sample, batch):
    ids((sample.shape0, sample.shape1), batch.shape_labels, "shape")
    ids((sample.body0, sample.body1), batch.body_labels, "body")
    shape_worlds(sample, batch)
    body_worlds(sample, batch)


def shape_worlds(sample, batch):
    for shape in (sample.shape0, sample.shape1):
        shape_world(shape, sample, batch)


def shape_world(shape, sample, batch):
    if shape == -1:
        return
    world = batch.shape_world[shape]
    if world >= 0 and world != sample.world:
        raise ValueError("contact shape world disagrees")


def body_worlds(sample, batch):
    for body in (sample.body0, sample.body1):
        if body != -1 and batch.body_world[body] != sample.world:
            raise ValueError("contact body world disagrees")


def ids(values, labels, name):
    for value in values:
        if value != -1 and value not in labels:
            raise ValueError(f"contact {name} id is out of bounds")


def pose_evidence(pose, batch):
    quaternion(pose.quaternion_world_xyzw)
    if pose.body_id == -1:
        return
    if pose.body_id not in batch.body_labels:
        raise ValueError("pose body id is out of bounds")
    pose_world(pose, batch)


def pose_world(pose, batch):
    if batch.body_world[pose.body_id] != pose.world:
        raise ValueError("pose world disagrees")


def quaternion(quat):
    if abs(math.sqrt(sum(value * value for value in quat)) - 1.0) > 1e-6:
        raise ValueError("artifact quaternion must be unit length")
