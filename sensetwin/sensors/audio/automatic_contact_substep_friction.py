"""Replace control-rate friction rows with measured pair-substep traction."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .automatic_contact_measures import FIELDS, WORK
from .automatic_contact_substep_schema import FIELD_ORDER
from .automatic_contact_substep_blocks import (
    compact_substep_rows, has_excitation, validate_block_size,
)

_TIME_TOLERANCE_S = 1.0e-9


@dataclass(frozen=True)
class _Substep:
    shape0: int
    shape1: int
    index: int
    start_s: float
    end_s: float
    dt_s: float
    normal_impulse_ns: float
    tangential_impulse_ns: tuple
    friction_work_j: float
    slip_distance_m: float
    normal_a_to_b: tuple
    midpoint_world_m: tuple
    rolling_work_j: float
    spin_work_j: float
    slip_speed_m_s: float
    rolling_speed_rad_s: float
    spin_speed_rad_s: float

    @property
    def work_j(self):
        return self.friction_work_j + self.rolling_work_j + self.spin_work_j

    @property
    def key(self):
        return self.shape0, self.shape1, self.index


def expand_friction_rows(rows, captures, registry, world, diagnostics,
                         block_size=1):
    """Replace friction only; leave control-rate impacts intact."""
    validate_block_size(block_size)
    mode = _friction_mode(captures)
    if mode == "mixed":
        raise ValueError(
            "cannot mix substep and control-rate friction sources")
    if mode == "control":
        diagnostics["friction_source"] = "control_pair_summary"
        return tuple(rows)
    return _expand_substep_rows(
        rows, captures, registry, world, diagnostics, block_size)


def _expand_substep_rows(rows, captures, registry, world, diagnostics,
                         block_size):
    result, audit = [], {"rows": 0, "work_j": 0.0, "unrendered_work_j": 0.0}
    for capture in captures:
        result.extend(_expand_capture(
            rows, capture, registry, world, audit, block_size))
    diagnostics.update({
        "friction_source": "contact_substeps_v2",
        "substep_friction_rows": audit["rows"],
        "substep_friction_work_j": audit["work_j"],
        "substep_unrendered_work_j": audit["unrendered_work_j"],
        "substep_friction_block_size": block_size,
        "substep_friction_emitted_rows": len(result),
    })
    return tuple(result)


def _friction_mode(captures):
    modes = {getattr(batch, "substep_forces", None) is not None
             for batch in captures}
    if len(modes) > 1:
        return "mixed"
    return "substep" if True in modes else "control"


def substep_source_options(rows):
    """Declare measured provenance and the exact sidecar sampling rate."""
    if not rows or getattr(rows[0], "evidence_source", "") != (
            "automatic_substep_measured"):
        return {"provenance": "automatic_measured"}
    durations = np.asarray([row.end_s - row.start_s for row in rows
                            if has_excitation(row)])
    rate = float(1.0 / np.median(durations))
    return {"provenance": "automatic_substep_measured",
            "sample_rate_hz": rate}


def _expand_capture(rows, capture, registry, world, audit, block_size):
    start = capture.time_s - capture.duration_s
    selected = tuple(row for row in rows
                     if row.world == world
                     and row.start_s >= start - _TIME_TOLERANCE_S
                     and row.end_s <= capture.time_s + _TIME_TOLERANCE_S)
    records = _records(capture, registry)
    by_shape = _records_by_shape(records)
    consumed, result = set(), []
    for row in selected:
        result.extend(_expand_row(row, by_shape, consumed, audit, block_size))
    _reject_unconsumed(selected, records, consumed)
    rendered = math.fsum(record.work_j for record in records
                         if record.key in consumed)
    total = math.fsum(np.sum(capture.substep_forces[key], dtype=np.float64)
                      for key in ("friction_work_j", *WORK))
    audit["unrendered_work_j"] += max(0.0, total - rendered)
    return result


def _expand_row(row, by_shape, consumed, audit, block_size):
    if not row.occupied:
        return (row,)
    records = _required_records(row, by_shape)
    rows = tuple(_expand_index(row, _group_at(records, index), consumed, audit)
                 for index in sorted({item.index for item in records}))
    return compact_substep_rows(rows, block_size)


def _required_records(row, by_shape):
    records = _row_records(row, by_shape)
    if not records:
        raise ValueError("occupied friction row lacks measured substep rows")
    return records


def _group_at(records, index):
    return tuple(record for record in records if record.index == index)


def _expand_index(row, group, consumed, audit):
    result = _substep_row(row, group)
    consumed.update(record.key for record in group)
    audit["rows"] += 1
    audit["work_j"] += math.fsum(record.work_j for record in group)
    return result


def _row_records(row, by_shape):
    shapes = row.shape_pairs or ((row.shape0, row.shape1),)
    candidates = tuple(record for shape in shapes
                       for record in by_shape.get(shape, ()))
    return tuple(record for record in candidates
                 if record.start_s >= row.start_s - _TIME_TOLERANCE_S
                 and record.end_s <= row.end_s + _TIME_TOLERANCE_S)


def _substep_row(row, group):
    from .automatic_contact_acoustics import AutomaticContactFrictionSource

    dt = group[0].dt_s
    if any(not math.isclose(record.dt_s, dt, rel_tol=0.0, abs_tol=1.0e-12)
           for record in group):
        raise ValueError("aggregated substep durations disagree")
    load, tangent, work, slip = _aggregate_measures(group)
    normal, position = tuple(row.normal_world), tuple(row.position_world_m)
    tangent = _project_tangent(tangent, normal)
    first = group[0]
    speeds = _weighted_speeds(group, load)
    angular = {}
    for key in WORK:
        angular[key.replace("work_j", "power_w")] = math.fsum(
            getattr(item, key) for item in group) / dt
    speed = speeds.pop("slip_speed_m_s")
    angular.update(speeds)
    return AutomaticContactFrictionSource(
        row.source_id, row.segment_id, row.world, row.shape0, row.shape1,
        row.port_a, row.port_b, first.start_s, first.end_s, first.start_s,
        work / dt, tuple(value / dt for value in tangent), speed, slip,
        position, normal, load / dt, row.material_a, row.material_b, True,
        row.member_a_poses_xyzw, row.member_b_poses_xyzw,
        evidence_source="automatic_substep_measured",
        shape_pairs=row.shape_pairs, **angular)


def _weighted_speeds(group, load):
    from .automatic_contact_measures import SPEED

    if load <= 0:
        return {key: 0.0 for key in SPEED}
    return {key: math.fsum(getattr(item, key) * item.normal_impulse_ns
                           for item in group) / load for key in SPEED}


def _aggregate_measures(group):
    load = math.fsum(record.normal_impulse_ns for record in group)
    tangent = tuple(math.fsum(record.tangential_impulse_ns[axis]
                              for record in group) for axis in range(3))
    work = math.fsum(record.work_j for record in group)
    slip = math.fsum(record.slip_distance_m for record in group)
    return load, tangent, work, slip


def _project_tangent(tangent, normal):
    values = np.asarray(tangent, dtype=np.float64)
    axial = float(np.dot(values, normal))
    return tuple(values - axial * np.asarray(normal))


def _require_fields(arrays):
    if not set(FIELD_ORDER).issubset(arrays):
        raise ValueError("Incomplete contact_substeps_v2 evidence")


def _records(capture, registry):
    arrays = capture.substep_forces
    _require_fields(arrays)
    summaries = {(row.world, row.shape0, row.shape1): row
                 for row in capture.pair_summaries}
    result = []
    for index in range(len(arrays["sequence"])):
        values = {name: arrays[name][index] for name in FIELD_ORDER}
        identity = (_scalar(values, "world"), _scalar(values, "shape0"),
                    _scalar(values, "shape1"))
        summary = summaries[identity]
        dt = capture.duration_s / summary.substep_count
        record = _record(values, dt, registry)
        if record is not None:
            result.append(record)
    return tuple(result)


def _record(values, dt, registry):
    shape0 = _scalar(values, "shape0")
    shape1 = _scalar(values, "shape1")
    member0 = registry.shape_members.get(shape0)
    member1 = registry.shape_members.get(shape1)
    if member0 is None or member1 is None or member0 == member1:
        return None
    sign = 1.0 if member0 < member1 else -1.0
    raw = np.asarray(values["tangential_impulse_ns"], dtype=np.float64)
    normal = sign * np.asarray(values["normal_a_to_b"], dtype=np.float64)
    end = _scalar(values, "substep_time_s")
    return _Substep(
        shape0, shape1, _scalar(values, "substep_index"), end - dt, end, dt,
        _scalar(values, "normal_impulse_ns"), tuple(-sign * raw),
        _scalar(values, "friction_work_j"), _scalar(values, "slip_distance_m"),
        tuple(normal), tuple(float(x) for x in values["midpoint_world_m"]),
        **{key: _scalar(values, key) for key in FIELDS})


def _records_by_shape(records):
    result = {}
    for record in records:
        if record is not None:
            key = record.shape0, record.shape1
            result.setdefault(key, []).append(record)
    return result


def _reject_unconsumed(selected, records, consumed):
    mapped = {shape for row in selected
              for shape in (row.shape_pairs or ((row.shape0, row.shape1),))}
    missing = _unconsumed_excitation(records, consumed, mapped)
    if missing:
        raise ValueError(
            "measured substep friction was not consumed exactly once")


def _unconsumed_excitation(records, consumed, mapped):
    return tuple(record for record in records
                 if record is not None and record.key not in consumed
                 and _has_excitation(record)
                 and (record.shape0, record.shape1) in mapped)


def _has_excitation(record):
    return (record.normal_impulse_ns != 0.0
            or any(record.tangential_impulse_ns)
            or record.work_j != 0.0)


def _unit(values):
    norm = float(np.linalg.norm(values))
    if norm <= 0.0:
        raise ValueError("aggregated contact normal has zero magnitude")
    return values / norm


def _scalar(values, name):
    return np.asarray(values[name]).reshape(()).item()
