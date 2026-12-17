"""Shared bounded friction chunks and canonical pair aggregation."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

_BOUNDARY_TOLERANCE_S = 1.e-12

@dataclass(frozen=True)
class MemberFrictionRow:
    """Normalized immutable friction evidence with interval semantics."""
    source_id: str
    segment_id: str
    start_s: float
    end_s: float
    member_a: str
    member_b: str
    normal: tuple
    normal_load_n: float
    tangential_force_world_n: tuple
    slip_speed_m_s: float
    power_w: float
    position_world_m: tuple
    material_a: str = "unknown"
    material_b: str = "unknown"
    port_a: str = ""
    port_b: str = ""
    member_a_poses_xyzw: tuple | None = None
    member_b_poses_xyzw: tuple | None = None
    power_evidence: str = "point"

    @property
    def pair(self) -> tuple[str, str]:
        return self.member_a, self.member_b


@dataclass(frozen=True)
class FrictionChunk:
    """Frozen capture-window payload; rows retain lifecycle identity."""
    source_id: str
    segment_id: str
    chunk_index: int
    member_a: str
    member_b: str
    start_sample: int
    stop_sample: int
    rows: tuple
    energy_j: float = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "energy_j", _rows_energy(self.rows))

    @property
    def identity(self) -> tuple[str, str, int]:
        return self.source_id, self.segment_id, self.chunk_index


@dataclass(frozen=True)
class PairFrictionEvidence:
    """Aggregate measured evidence for one canonical pair/window."""
    source_id: str
    segment_id: str
    member_a: str
    member_b: str
    normal: tuple
    normal_load_n: float
    tangential_force_world_n: tuple
    slip_speed_m_s: float
    power_w: float
    position_world_m: tuple
    material_a: str
    material_b: str
    port_a: str
    port_b: str
    member_a_poses_xyzw: tuple | None
    member_b_poses_xyzw: tuple | None

    @property
    def pair(self) -> tuple[str, str]:
        return self.member_a, self.member_b


def canonical_members(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((str(a), str(b))))


def row_from_contact(row) -> MemberFrictionRow:
    """Adapt v5 or existing automatic rows without changing capture schema."""
    result = _normalized_row(row)
    _validate_row(result)
    return result


def _normalized_row(row) -> MemberFrictionRow:
    a, b = _members(row)
    a, b = canonical_members(a, b)
    ports = _canonical_ports(row, a, b)
    return MemberFrictionRow(
        source_id=str(_value(row, "source_id", f"{a}|{b}")),
        segment_id=str(_value(row, "segment_id", "automatic:0")),
        start_s=float(_value(row, "start_s", 0.0)),
        end_s=float(_value(row, "end_s", _value(row, "sample_time_s", 0.0))),
        member_a=a, member_b=b, normal=_vector(row, "normal_world", "normal"),
        normal_load_n=float(_value(
            row, "normal_load_n", _value(row, "N", 0.0))),
        tangential_force_world_n=_vector(
            row, "tangential_force_world_n", "F"),
        slip_speed_m_s=float(_value(row, "slip_speed_m_s", 0.0)),
        power_w=float(_value(row, "power_w", _value(row, "P", 0.0))),
        position_world_m=_vector(row, "position_world_m", "position"),
        material_a=_material(row, a), material_b=_material(row, b),
        port_a=ports[0], port_b=ports[1],
        member_a_poses_xyzw=_value(row, "member_a_poses_xyzw", None),
        member_b_poses_xyzw=_value(row, "member_b_poses_xyzw", None),
        power_evidence=_value(row, "power_evidence", "point"))


def _validate_row(row):
    _validate_interval(row)
    _validate_scalars(row)
    vectors = (row.normal, row.tangential_force_world_n,
               row.position_world_m)
    for vector in vectors:
        _validate_vector(vector)
    _validate_poses(row)
    _validate_power(row)


def _validate_interval(row):
    if not math.isfinite(row.start_s) or not math.isfinite(row.end_s):
        raise ValueError("Friction interval times must be finite")
    if row.end_s <= row.start_s:
        raise ValueError("Friction intervals must be non-empty and half-open")


def _validate_scalars(row):
    values = (row.normal_load_n, row.slip_speed_m_s, row.power_w)
    for value in values:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(
                "Friction scalars must be finite and non-negative")


def _validate_power(row):
    _validate_power_evidence(row.power_evidence)
    if row.power_evidence == "interval_integrated":
        _validate_integrated_power(row)
        return
    traction = math.sqrt(sum(value * value
                             for value in row.tangential_force_world_n))
    work = traction * row.slip_speed_m_s
    if row.power_w > 0.0 and not math.isclose(
            row.power_w, work, rel_tol=1.e-3, abs_tol=1.e-12):
        raise ValueError(
            "Friction power must equal tangential force times slip")


def _validate_power_evidence(marker):
    if marker not in ("point", "interval_integrated"):
        raise ValueError("Unknown friction power evidence marker")

def _validate_integrated_power(row):
    if row.power_w <= 0.0:
        return
    traction = math.sqrt(sum(value * value
                             for value in row.tangential_force_world_n))
    if traction <= 0.0 or row.slip_speed_m_s <= 0.0:
        raise ValueError(
            "Integrated friction power requires traction and slip")


def _validate_vector(vector):
    if len(vector) != 3 or not all(math.isfinite(value) for value in vector):
        raise ValueError("Friction vectors must be finite triples")


def _validate_pose(pose):
    if len(pose) != 7 or not all(math.isfinite(value) for value in pose):
        raise ValueError("Friction member poses must be finite pose records")


def _validate_poses(row):
    poses = (row.member_a_poses_xyzw, row.member_b_poses_xyzw)
    for pose in filter(None, poses):
        _validate_pose(pose)


def _validate_rows(rows):
    ordered = sorted(rows, key=lambda row: (
        row.source_id, row.segment_id, row.pair,
        row.port_a, row.port_b, row.start_s))
    for previous, row in zip(ordered, ordered[1:]):
        if _material_overlap(previous, row):
            raise ValueError("Duplicate friction contact interval evidence")


def _material_overlap(first, second):
    return _same_contact(first, second) and (
        second.start_s < first.end_s - _BOUNDARY_TOLERANCE_S)


def _same_contact(first, second):
    return (first.source_id, first.segment_id, first.pair,
            first.port_a, first.port_b) == (
                second.source_id, second.segment_id, second.pair,
                second.port_a, second.port_b)


def _value(row, name, default):
    value = getattr(row, name, default)
    return default if value is None else value


def _members(row):
    a = _value(row, "member_a", None)
    b = _value(row, "member_b", None)
    if a is None or b is None:
        a = str(_value(row, "port_a", "")).partition(".")[0]
        b = str(_value(row, "port_b", "")).partition(".")[0]
    return a, b


def _vector(row, *names) -> tuple:
    for name in names:
        if hasattr(row, name) and getattr(row, name) is not None:
            return tuple(float(x) for x in getattr(row, name))
    return (0.0, 0.0, 0.0)


def _canonical_ports(row, a, b):
    pa = str(_value(row, "port_a", ""))
    pb = str(_value(row, "port_b", ""))
    if pa.partition(".")[0] != a and pb.partition(".")[0] == a:
        pa, pb = pb, pa
    return pa, pb


def _material(row, member):
    value = getattr(row, "material", None)
    if value is not None:
        return str(value)
    if member == str(_value(row, "member_a", "")).partition(".")[0]:
        return str(_value(row, "material_a", "unknown"))
    return str(_value(row, "material_b", "unknown"))


def aggregate_pair(chunk: FrictionChunk) -> PairFrictionEvidence:
    """Aggregate P/N/F/position and maximum speed per canonical pair."""
    rows = tuple(row_from_contact(row) for row in chunk.rows)
    if not rows:
        raise ValueError("An active friction chunk needs measured rows")
    _validate_rows(rows)
    if any(row.pair != (chunk.member_a, chunk.member_b) for row in rows):
        raise ValueError("Friction chunk mixes canonical member pairs")
    first = min(rows, key=lambda row: (row.source_id, row.segment_id))
    return _aggregate(first, rows)


def _rows_energy(rows):
    """Retain captured source work for flat telemetry record consumers."""
    normalized = tuple(row_from_contact(raw) for raw in rows)
    _validate_rows(normalized)
    energy = 0.0
    for row in normalized:
        energy += row.power_w * (row.end_s - row.start_s)
    return energy


def _aggregate(first, rows):
    load = sum(max(0.0, row.normal_load_n) for row in rows)
    normal = _load_weighted(rows, "normal", load)
    position = _load_weighted(rows, "position_world_m", load)
    force = tuple(sum(row.tangential_force_world_n[k] for row in rows)
                  for k in range(3))
    return PairFrictionEvidence(
        first.source_id, first.segment_id, first.member_a, first.member_b,
        _unit(normal), load, force,
        max((row.slip_speed_m_s for row in rows), default=0.0),
        sum(max(0.0, row.power_w) for row in rows), position,
        first.material_a, first.material_b, first.port_a, first.port_b,
        first.member_a_poses_xyzw, first.member_b_poses_xyzw)


def _load_weighted(rows, name, load):
    values = np.asarray([getattr(row, name) for row in rows], dtype=float)
    if load <= 0.0:
        return tuple(np.mean(values, axis=0))
    weights = np.asarray([max(0.0, row.normal_load_n) for row in rows])
    return tuple(np.average(values, axis=0, weights=weights))


def _unit(values):
    values = np.asarray(values, dtype=float)
    norm = float(np.linalg.norm(values))
    if not math.isfinite(norm) or norm <= 0.0:
        return (0.0, 0.0, 1.0)
    return tuple(values / norm)
