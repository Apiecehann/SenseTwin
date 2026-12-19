"""Immutable CPU records produced by an acoustic pair accumulator drain."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from typing import Iterator

from .newton_contact_accumulator_schema import RUN_FIELDS

Point = tuple[float, float, float]


@dataclass(frozen=True)
class PairSubstepForces:
    """Bounded pair-substep arrays with float64 clock and batch sequence."""

    arrays: dict[str, np.ndarray]
    overflowed: bool = False
    first_sequence: int = 0
    last_sequence: int = 0
    contact_points: dict[str, np.ndarray] | None = None

    def __len__(self):
        return len(self.arrays["sequence"])

    def __bool__(self):
        return bool(len(self))


@dataclass(frozen=True)
class PairAcousticSummary:
    """One canonical unordered pair accumulated over a control-step batch."""
    world: int
    shape0: int
    shape1: int
    substep_count: int
    occupied_substeps: int
    first_occupied_substep: int
    last_occupied_substep: int
    longest_absent_substeps: int
    normal_impulse_ns: float
    tangential_impulse_ns: Point
    friction_work_j: float
    slip_distance_m: float
    first_closing_speed_m_s: float
    first_midpoint_world_m: Point
    first_normal_a_to_b: Point
    occupancy_packed_bits: int
    rolling_work_j: float
    spin_work_j: float
    slip_speed_m_s: float
    rolling_speed_rad_s: float
    spin_speed_rad_s: float


@dataclass(frozen=True)
class PairImpactRun:
    """One maximal positive-impulse run within occupied pair-substeps."""
    world: int
    shape0: int
    shape1: int
    first_positive_substep: int
    first_positive_normal_impulse_ns: float
    first_positive_closing_speed_m_s: float
    midpoint_world_m: Point
    normal_a_to_b: Point
    peak_substep_normal_impulse_ns: float
    peak_substep_index: int
    rise_normal_impulse_ns: float
    peak_normal_force_n: float
    first_positive_relative_normal_speed_m_s: float
    post_peak_relative_velocity_m_s: Point
    post_peak_relative_angular_velocity_rad_s: Point
    substep_time_s: float


@dataclass(frozen=True)
class PairAcousticDrain:
    """CPU drain; sequence bounds include sparse substep gaps."""
    summaries: tuple[PairAcousticSummary, ...]
    substep_count: int
    time_s: float
    duration_s: float
    overflowed: bool
    dropped_contact_rows: int
    first_sequence: int
    last_sequence: int
    impact_runs: tuple[PairImpactRun, ...] = ()
    dropped_impact_runs: int = 0
    invalid_contact_normals: int = 0
    first_invalid_contact_row: int = -1
    first_invalid_contact_world: int = -1
    first_invalid_contact_shape0: int = -1
    first_invalid_contact_shape1: int = -1
    first_invalid_contact_normal: Point = (0.0, 0.0, 0.0)
    substep_forces: PairSubstepForces | None = None

    def __iter__(self) -> Iterator[PairAcousticSummary]:
        return iter(self.summaries)

    def __len__(self) -> int:
        return len(self.summaries)

    def __getitem__(self, index):
        return self.summaries[index]


def point(values):
    return tuple(float(value) for value in values)


def invalid_normal(views):
    return {
        "invalid_contact_normals": int(
            views["invalid_contact_normals"][0]),
        "first_invalid_contact_row": int(
            views["first_invalid_contact_row"][0]),
        "first_invalid_contact_world": int(
            views["first_invalid_contact_world"][0]),
        "first_invalid_contact_shape0": int(
            views["first_invalid_contact_shape0"][0]),
        "first_invalid_contact_shape1": int(
            views["first_invalid_contact_shape1"][0]),
        "first_invalid_contact_normal": point(
            views["first_invalid_contact_normal"][0]),
    }


def summary(views, index, substep_count):
    first = int(views["first_occupied"][index])
    last = int(views["last_occupied"][index])
    longest = max(int(views["longest_absent_substeps"][index]), first,
                  substep_count - 1 - last)
    slide, roll, spin = point(views["work_j"][index])
    impulse = float(views["normal_impulse_ns"][index])
    weighted = views["weighted_speeds"][index]
    speeds = point(weighted / impulse) if impulse > 0 else (0.0,) * 3
    return PairAcousticSummary(
        int(views["world"][index]), int(views["shape0"][index]),
        int(views["shape1"][index]), substep_count,
        int(views["occupied_substeps"][index]),
        int(views["first_occupied"][index]),
        last, longest,
        float(views["normal_impulse_ns"][index]),
        point(views["tangential_impulse_ns"][index]),
        slide,
        float(views["slip_distance_m"][index]),
        float(views["first_closing_speed_m_s"][index]),
        point(views["first_midpoint_world_m"][index]),
        point(views["first_normal_a_to_b"][index]),
        mask_bits(views, index), roll, spin, *speeds,
    )


def mask_bits(views, index):
    bits = 0
    for word in range(8):
        value = int(views[f"occupancy_word_{word}"][index]) & 0xFFFFFFFF
        bits |= value << (32 * word)
    return bits


def impact_run(views, index, dt=0.0):
    values = {name: views[f"run_{name}"][index]
               for name in RUN_FIELDS}
    return PairImpactRun(
        *(int(values[name]) for name in (
            "world", "shape0", "shape1", "first_positive_substep")),
        float(values["first_positive_normal_impulse_ns"]),
        float(values["first_positive_closing_speed_m_s"]),
        point(values["midpoint_world_m"]),
        point(values["normal_a_to_b"]),
        float(values["peak_substep_normal_impulse_ns"]),
        int(values["peak_substep_index"]),
        float(values["rise_normal_impulse_ns"]),
        float(values["peak_normal_force_n"]),
        float(values["first_positive_closing_speed_m_s"]),
        point(values["post_peak_relative_velocity_m_s"]),
        point(values["post_peak_relative_angular_velocity_rad_s"]),
        int(values["first_positive_substep"]) * dt,
    )
