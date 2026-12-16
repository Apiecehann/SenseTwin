"""Join version-4 impact runs to exact substep occupancy evidence."""
from dataclasses import dataclass
import math
from types import SimpleNamespace

from .automatic_contact_geometry import scale


@dataclass(frozen=True)
class Occupancy:
    """Canonical substep occupancy derived from an exact mask."""
    mask: int
    substep_count: int
    substep_dt: float
    first: int
    last: int
    duration_s: float
    absence_s: float
    internal_absence_s: float


def summary_occupancy(summary, duration_s):
    """Read one shape pair's exact occupancy mask."""
    dt = duration_s / summary.substep_count
    return mask_occupancy(summary.occupancy_packed_bits,
                          summary.substep_count, dt)


def merge_occupancy(first, second):
    """Union shape-pair occupancy before evaluating canonical absence."""
    if first.substep_count != second.substep_count:
        raise ValueError("canonical pair substep counts disagree")
    return mask_occupancy(first.mask | second.mask,
                          first.substep_count, first.substep_dt)


def representative_duration(occupancy):
    """Return the occupied run beginning at the representative substep."""
    return run_from(occupancy.mask, occupancy.first) * occupancy.substep_dt


def summary_evidence_batch(batch):
    """Expose measured summaries as evidence without raw manifold rows."""
    if not batch.pair_summaries:
        return batch
    values = dict(vars(batch))
    values["contacts"] = tuple(
        summary_sample(row, batch) for row in batch.pair_summaries)
    return SimpleNamespace(**values)


def impact_evidence_batch(batch):
    """Validate run/summary joins and expose one evidence row per run."""
    if not batch.pair_impact_runs:
        return batch
    values = dict(vars(batch))
    values["pair_impact_runs"] = tuple(
        joined_run(run, batch) for run in batch.pair_impact_runs)
    return SimpleNamespace(**values)


def joined_run(run, batch):
    summary = matching_summary(run, batch)
    validate_run(run, batch, summary)
    values = dict(vars(summary))
    values.update({name: getattr(run, name) for name in (
        "first_positive_substep", "first_positive_normal_impulse_ns",
        "first_positive_closing_speed_m_s", "midpoint_world_m",
        "normal_a_to_b", "peak_substep_normal_impulse_ns",
        "peak_substep_index", "rise_normal_impulse_ns",
        "peak_normal_force_n")})
    values.update(_motion_fields(run))
    return SimpleNamespace(**values)


def _motion_fields(run):
    return {
        "first_positive_relative_normal_speed_m_s": getattr(
            run, "first_positive_relative_normal_speed_m_s", 0.0),
        "post_peak_relative_velocity_m_s": getattr(
            run, "post_peak_relative_velocity_m_s", (0.0, 0.0, 0.0)),
        "post_peak_relative_angular_velocity_rad_s": getattr(
            run, "post_peak_relative_angular_velocity_rad_s", (0.0, 0.0, 0.0)),
        "substep_time_s": getattr(run, "substep_time_s", 0.0),
    }


def matching_summary(run, batch):
    identity = (run.sample_index, run.world, run.shape0, run.shape1)
    found = tuple(summary for summary in batch.pair_summaries
                  if summary_key(summary, batch) == identity)
    if len(found) != 1:
        raise ValueError(
            f"impact run {identity} needs exactly one matching summary")
    return found[0]


def summary_key(summary, batch):
    return (batch.sample_index, summary.world, summary.shape0, summary.shape1)


def validate_run(run, batch, summary):
    if run.sample_index != batch.sample_index:
        raise ValueError("impact run capture clock disagrees with batch")
    if run.shape0 >= run.shape1:
        raise ValueError("impact run shapes must be canonical and distinct")
    run_clock(run, summary)
    run_measures(run)
    validate_peak_force(run, batch.duration_s / summary.substep_count)


def validate_peak_force(run, dt):
    """Allow float32 rounding while rejecting inconsistent peak force."""
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("impact substep duration must be finite and positive")
    expected = run.peak_substep_normal_impulse_ns / dt
    if not math.isclose(run.peak_normal_force_n, expected,
                        rel_tol=1.0e-6, abs_tol=1.0e-7):
        raise ValueError(
            "impact peak normal force disagrees with peak impulse / dt")


def run_clock(run, summary):
    first, peak = run.first_positive_substep, run.peak_substep_index
    if not 0 <= first <= peak <= summary.last_occupied_substep:
        raise ValueError(
            "impact run first-positive or peak substep is invalid")
    mask = summary.occupancy_packed_bits
    occupied_run(mask, first, peak)


def occupied_run(mask, first, peak):
    if not mask & (1 << first):
        raise ValueError("impact run first-positive substep is unoccupied")
    if not mask & (1 << peak):
        raise ValueError("impact run peak substep is unoccupied")


def run_measures(run):
    finite_run_measures(run)
    representative_positive(run)
    rise_positive(run)
    peak_force_positive(run)
    peak_not_below(run)
    run_vectors(run)


def finite_run_measures(run):
    names = ("first_positive_normal_impulse_ns",
             "first_positive_closing_speed_m_s",
             "peak_substep_normal_impulse_ns", "rise_normal_impulse_ns",
             "peak_normal_force_n")
    for name in names:
        if not math.isfinite(getattr(run, name)):
            raise ValueError(f"impact run {name} must be finite")


def representative_positive(run):
    if run.first_positive_normal_impulse_ns <= 0.0:
        raise ValueError("impact run representative impulse must be positive")


def peak_not_below(run):
    peak = run.peak_substep_normal_impulse_ns
    first = run.first_positive_normal_impulse_ns
    if peak < first:
        raise ValueError("impact run peak is below representative impulse")


def rise_positive(run):
    rise = run.rise_normal_impulse_ns
    if rise <= 0.0:
        raise ValueError("impact run rise impulse must be positive")
    if rise < run.first_positive_normal_impulse_ns:
        raise ValueError("impact run rise is below representative impulse")


def peak_force_positive(run):
    if run.peak_normal_force_n <= 0.0:
        raise ValueError("impact run peak normal force must be positive")


def run_vectors(run):
    for name in ("midpoint_world_m", "normal_a_to_b"):
        finite_vector(getattr(run, name), name)
    if abs(math.sqrt(sum(x * x for x in run.normal_a_to_b)) - 1) > 1e-6:
        raise ValueError("impact run normal must be unit length")


def finite_vector(point, name):
    if len(point) != 3 or not all(math.isfinite(x) for x in point):
        raise ValueError(f"impact run {name} must be a finite 3-vector")


def summary_sample(summary, batch):
    mean = summary.normal_impulse_ns / batch.duration_s
    occupancy = summary_occupancy(summary, batch.duration_s)
    return SimpleNamespace(
        world=summary.world, shape0=summary.shape0, shape1=summary.shape1,
        body0=summary_body(batch, summary.shape0),
        body1=summary_body(batch, summary.shape1),
        midpoint_world_m=summary.first_midpoint_world_m,
        normal_a_to_b=summary.first_normal_a_to_b,
        force_on_body0_world_n=scale(summary.first_normal_a_to_b, -mean),
        torque_on_body0_contact_nm=(0.0, 0.0, 0.0),
        pair_summary=True, normal_impulse_ns=summary.normal_impulse_ns,
        tangential_impulse_ns=summary.tangential_impulse_ns,
        friction_work_j=summary.friction_work_j,
        slip_distance_m=summary.slip_distance_m,
        occupancy=occupancy,
        absence_s=occupancy.absence_s, source="newton_pair_summary")


def unloaded_summary(summary):
    """Return whether a summary has no normal or tangential excitation."""
    measures = (summary.normal_impulse_ns, *summary.tangential_impulse_ns,
                summary.friction_work_j)
    return not any(measures)


def summary_body(batch, shape):
    if shape == -1:
        return -1
    values = batch.shape_body
    return values.get(shape, -1) if hasattr(values, "get") else values[shape]


def mask_occupancy(mask, count, dt):
    occupied = set_bits(mask, count)
    first, last = (occupied[0], occupied[-1]) if occupied else (-1, -1)
    return Occupancy(
        mask, count, dt, first, last, len(occupied) * dt,
        longest_gap(mask, count) * dt,
        longest_internal_gap(mask, first, last) * dt)


def set_bits(mask, count):
    return tuple(index for index in range(count) if mask & (1 << index))


def longest_gap(mask, count):
    longest = current = 0
    for index in range(count):
        current = 0 if mask & (1 << index) else current + 1
        longest = max(longest, current)
    return longest


def longest_internal_gap(mask, first, last):
    if first < 0 or last <= first:
        return 0
    return longest_gap(mask >> (first + 1), last - first - 1)


def run_from(mask, first):
    length = 0
    while mask & (1 << first):
        length += 1
        first += 1
    return length
