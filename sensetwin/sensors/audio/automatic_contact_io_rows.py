"""Numeric row encoding and reconstruction for automatic-contact batches."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .automatic_contact_io_manifest import map_values, samples
from .automatic_contact_io_schema import ARRAY_KEYS, WIDTHS
from .automatic_contact_model import PairAcousticSummary, PairImpactRun


def rows(batches, name):
    values = []
    for batch in batches:
        base = capture_base(batch, name)
        values.extend(tuple(base) + row(sample, name, batch)
                      for sample in samples(batch, name))
    return np.asarray(values, dtype=np.float64).reshape(-1, WIDTHS[name])


def capture_base(batch, name):
    fields = {
        "contacts": ("sample_index", "capture_sequence", "time_s",
                     "duration_s"),
        "pair_summaries": ("sample_index", "capture_sequence"),
        "pair_impact_runs": (),
    }.get(name, ("sample_index",))
    return tuple(getattr(batch, field) for field in fields)


def row(sample, name, batch):
    handlers = {"pair_summaries": summary_row, "pair_impact_runs": impact_row,
                "contacts": contact_row}
    handler = handlers.get(name)
    if handler is not None:
        return handler(sample)
    return (pose_world(sample, batch), sample.body_id,
            *sample.position_world_m, *sample.quaternion_world_xyzw)


def contact_row(sample):
    return (sample.world, sample.shape0, sample.shape1,
            sample.body0, sample.body1, *sample.point0_world_m,
            *sample.point1_world_m,
            *sample.midpoint_world_m, *sample.normal_a_to_b,
            *sample.force_on_body0_world_n, *sample.torque_on_body0_contact_nm)


def pose_world(sample, batch):
    world = getattr(sample, "world", None)
    if world is not None:
        return world
    world = map_values(batch.body_world).get(str(sample.body_id))
    if world is None:
        raise ValueError("pose has no world or body-world mapping")
    return world


def batches_from_manifest(manifest, arrays):
    cursors = dict.fromkeys(arrays, 0)
    batches = []
    for item in manifest["batches"]:
        selected = {
            name: take(name, arrays[name], cursors, item["sample_index"],
                       item["capture_sequence"]) for name in arrays}
        batches.append(batch_from_rows(item, selected))
    if any(cursors[name] != len(arrays[name]) for name in arrays):
        raise ValueError("artifact contains unclaimed numeric rows")
    return tuple(batches)


def take(name, array, cursors, sample, sequence):
    start, stop = cursors[name], cursors[name]
    while stop < len(array) and array[stop, 0] == sample:
        if name in ARRAY_KEYS["sequence"] and array[stop, 1] != sequence:
            raise ValueError("artifact row capture sequence disagrees")
        stop += 1
    cursors[name] = stop
    return array[start:stop]


def batch_from_rows(item, rows):
    from .automatic_contact_io import AutomaticContactBatch

    maps = {name: {int(key): value for key, value in item[name].items()}
            for name in ("shape_labels", "body_labels", "shape_body",
                         "shape_world", "body_world")}
    return AutomaticContactBatch(
        item["sample_index"], item["capture_sequence"], item["time_s"],
        item["duration_s"], tuple(contact(row) for row in rows["contacts"]),
        tuple(pose(row) for row in rows["contact_poses"]),
        tuple(pose(row) for row in rows["event_poses"]), **maps,
        dropped_samples=item["dropped_samples"],
        pair_summaries=summaries(item, rows["pair_summaries"]),
        pair_impact_runs=impacts(rows["pair_impact_runs"]))


def contact(row):
    names = ("world", "shape0", "shape1", "body0", "body1",
             "point0_world_m", "point1_world_m", "midpoint_world_m",
             "normal_a_to_b", "force_on_body0_world_n",
             "torque_on_body0_contact_nm")
    values = (*map(int, row[4:9]), *(point(row[i:i + 3])
                                    for i in range(9, 27, 3)))
    return SimpleNamespace(**dict(zip(names, values)))


def pose(row):
    return SimpleNamespace(world=int(row[1]), body_id=int(row[2]),
                           position_world_m=point(row[3:6]),
                           quaternion_world_xyzw=point(row[6:10]))


def summaries(item, rows):
    values = item["pair_summary_occupancy"]
    if len(values) != len(rows):
        raise ValueError("pair-summary occupancy count disagrees")
    return tuple(summary(row, bits) for row, bits in zip(rows, values))


def summary(row, bits):
    names = ("world", "shape0", "shape1", "substep_count",
             "occupied_substeps", "first_occupied_substep",
             "last_occupied_substep", "longest_absent_substeps",
             "normal_impulse_ns", "tangential_impulse_ns", "friction_work_j",
             "slip_distance_m", "first_closing_speed_m_s",
             "first_midpoint_world_m", "first_normal_a_to_b",
             "occupancy_packed_bits")
    values = (*map(int, row[2:10]), float(row[10]), point(row[11:14]),
              float(row[14]), float(row[15]), float(row[16]),
              point(row[17:20]), point(row[20:23]), bits)
    return PairAcousticSummary(**dict(zip(names, values)))


def summary_row(sample):
    return (sample.world, sample.shape0, sample.shape1, sample.substep_count,
            sample.occupied_substeps, sample.first_occupied_substep,
            sample.last_occupied_substep, sample.longest_absent_substeps,
            sample.normal_impulse_ns, *sample.tangential_impulse_ns,
            sample.friction_work_j, sample.slip_distance_m,
            sample.first_closing_speed_m_s, *sample.first_midpoint_world_m,
            *sample.first_normal_a_to_b)


def impacts(rows):
    names = PairImpactRun.__dataclass_fields__
    return tuple(PairImpactRun(**dict(zip(names, (
        *map(int, row[:5]), float(row[5]), float(row[6]),
        point(row[7:10]), point(row[10:13]), float(row[13]),
        int(row[14]), float(row[15]), float(row[16]))))) for row in rows)


def impact_row(sample):
    return (sample.sample_index, sample.world, sample.shape0, sample.shape1,
            sample.first_positive_substep,
            sample.first_positive_normal_impulse_ns,
            sample.first_positive_closing_speed_m_s,
            *sample.midpoint_world_m, *sample.normal_a_to_b,
            sample.peak_substep_normal_impulse_ns, sample.peak_substep_index,
            sample.rise_normal_impulse_ns, sample.peak_normal_force_n)


def point(values):
    return tuple(float(value) for value in values)
