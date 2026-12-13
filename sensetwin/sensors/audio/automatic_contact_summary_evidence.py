"""Adapt pair summaries to exact substep occupancy evidence."""
from dataclasses import dataclass
from types import SimpleNamespace

from .automatic_contact_geometry import scale


@dataclass(frozen=True)
class Occupancy:
    """Canonical substep occupancy and conservative legacy fallback."""

    mask: int | None
    substep_count: int
    substep_dt: float
    first: int
    last: int
    duration_s: float
    absence_s: float
    internal_absence_s: float

    @property
    def complete(self):
        return self.mask is not None


def summary_occupancy(summary, duration_s):
    """Read one shape pair's exact mask or conservative legacy bounds."""
    dt = duration_s / summary.substep_count
    if summary.occupancy_packed_bits is None:
        return _legacy_occupancy(summary, dt)
    return _mask_occupancy(summary.occupancy_packed_bits,
                           summary.substep_count, dt)


def merge_occupancy(first, second):
    """Union shape-pair occupancy before evaluating canonical absence."""
    if first.substep_count != second.substep_count:
        raise ValueError("canonical pair substep counts disagree")
    if first.mask is None or second.mask is None:
        return _legacy_union(first, second)
    dt = first.substep_dt
    return _mask_occupancy(first.mask | second.mask,
                           first.substep_count, dt)


def representative_duration(occupancy):
    """Return the occupied run beginning at the representative substep."""
    if occupancy.mask is None:
        return max(0, occupancy.last - occupancy.first + 1) * (
            occupancy.substep_dt)
    return _run_from(occupancy.mask, occupancy.first) * occupancy.substep_dt


def summary_evidence_batch(batch):
    """Expose measured summaries as evidence without raw manifold rows."""
    rows = getattr(batch, "pair_summaries", ())
    if not rows:
        return batch
    values = dict(vars(batch))
    values["contacts"] = tuple(_summary_sample(row, batch) for row in rows)
    return SimpleNamespace(**values)


def _summary_sample(summary, batch):
    mean = summary.normal_impulse_ns / batch.duration_s
    occupancy = summary_occupancy(summary, batch.duration_s)
    impulse = summary.first_contact_normal_impulse_ns
    return SimpleNamespace(
        world=summary.world, shape0=summary.shape0, shape1=summary.shape1,
        body0=_summary_body(batch, summary.shape0),
        body1=_summary_body(batch, summary.shape1),
        midpoint_world_m=summary.first_midpoint_world_m,
        normal_a_to_b=summary.first_normal_a_to_b,
        force_on_body0_world_n=scale(summary.first_normal_a_to_b, -mean),
        torque_on_body0_contact_nm=(0.0, 0.0, 0.0),
        pair_summary=True, normal_impulse_ns=summary.normal_impulse_ns,
        impact_impulse_ns=impulse, occupancy=occupancy,
        first_occupied_substep=summary.first_occupied_substep,
        compatibility_markers=summary.compatibility_markers,
        absence_s=occupancy.absence_s, source="newton_pair_summary")


def _summary_body(batch, shape):
    if shape == -1:
        return -1
    values = batch.shape_body
    return values.get(shape, -1) if hasattr(values, "get") else values[shape]


def _mask_occupancy(mask, count, dt):
    occupied = _set_bits(mask, count)
    first, last = (occupied[0], occupied[-1]) if occupied else (-1, -1)
    duration = len(occupied) * dt
    return Occupancy(mask, count, dt, first, last, duration,
                     _longest_gap(mask, count) * dt,
                     _longest_internal_gap(mask, first, last) * dt)


def _legacy_occupancy(summary, dt):
    first, last = summary.first_occupied_substep, summary.last_occupied_substep
    duration = max(0, last - first + 1) * dt
    return Occupancy(None, summary.substep_count, dt, first, last, duration,
                     max(first, summary.substep_count - last - 1) * dt, 0.0)


def _legacy_union(first, second):
    dt = first.substep_dt
    start = _first_present(first, second)
    last = _last_present(first, second)
    duration = max(0, last - start + 1) * dt
    absence = max(start, first.substep_count - last - 1) * dt
    return Occupancy(None, first.substep_count, dt, start, last, duration,
                     absence, 0.0)


def _first_present(first, second):
    values = [item.first for item in (first, second) if item.first >= 0]
    return min(values) if values else -1


def _last_present(first, second):
    values = [item.last for item in (first, second) if item.last >= 0]
    return max(values) if values else -1


def _set_bits(mask, count):
    return tuple(index for index in range(count) if mask & (1 << index))


def _longest_gap(mask, count):
    longest = current = 0
    for index in range(count):
        current = 0 if mask & (1 << index) else current + 1
        longest = max(longest, current)
    return longest


def _longest_internal_gap(mask, first, last):
    if first < 0 or last <= first:
        return 0
    return _longest_gap(mask >> (first + 1), last - first - 1)


def _run_from(mask, first):
    length = 0
    while mask & (1 << first):
        length += 1
        first += 1
    return length
