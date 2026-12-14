"""Derive representative impacts from unioned shape-pair substep evidence."""
from dataclasses import dataclass
import math

from .automatic_contact_geometry import unit


@dataclass(frozen=True)
class ImpactContribution:
    """One shape-pair first-positive witness in canonical port orientation."""

    shape_pair: tuple[int, int]
    port_a: str
    port_b: str
    first_substep: int
    impulse_ns: float
    closing_speed_m_s: float
    midpoint_world_m: tuple[float, float, float]
    normal_world: tuple[float, float, float]
    normal: tuple[float, float, float]
    peak_impulse_ns: float
    peak_substep_index: int
    rise_impulse_ns: float
    rise_duration_s: float
    peak_force_n: float


@dataclass(frozen=True)
class ImpactCandidate:
    """One representative after shape-pair union and macro separation."""

    first_substep: int
    first_contact_s: float
    closing_speed_m_s: float
    midpoint_world_m: tuple[float, float, float]
    normal_world: tuple[float, float, float]
    normal: tuple[float, float, float]
    peak_impulse_ns: float
    release_after_s: float | None
    shape_pair: tuple[int, int]
    port_a: str
    port_b: str
    rise_impulse_ns: float
    rise_duration_s: float
    first_impulse_ns: float
    peak_force_n: float

    @property
    def impulse_ns(self):
        return self.rise_impulse_ns

    @property
    def duration_s(self):
        return self.rise_duration_s


def impact_contribution(run, shapes, normal, port_a, port_b, dt):
    return ImpactContribution(
        shape_pair=shapes, port_a=port_a, port_b=port_b,
        first_substep=run.first_positive_substep,
        impulse_ns=run.first_positive_normal_impulse_ns,
        closing_speed_m_s=run.first_positive_closing_speed_m_s,
        midpoint_world_m=tuple(run.midpoint_world_m),
        normal_world=unit(run.normal_a_to_b), normal=normal,
        peak_impulse_ns=run.peak_substep_normal_impulse_ns,
        peak_substep_index=run.peak_substep_index,
        rise_impulse_ns=run.rise_normal_impulse_ns,
        peak_force_n=run.peak_normal_force_n,
        rise_duration_s=(run.peak_substep_index
                         - run.first_positive_substep + 1) * dt)


def impact_candidates(occupancy, contributions, start_s, separation_s):
    """Union occupancy before grouping positive witnesses into macro-runs."""
    groups = _macro_groups(occupancy, separation_s)
    return _collect_candidates(occupancy, contributions, start_s, groups,
                               separation_s)


def _collect_candidates(occupancy, contributions, start_s, groups,
                        separation_s):
    candidates = []
    for previous, group in zip((None, *groups[:-1]), groups):
        candidate = _macro_candidate(
            occupancy, contributions, start_s, group, previous, separation_s)
        if candidate is not None:
            candidates.append(candidate)
    return tuple(candidates)


def _macro_groups(occupancy, separation_s):
    groups = []
    for interval in _occupied_intervals(occupancy):
        if not groups or _separated(groups[-1][-1][1], interval[0],
                                    occupancy.substep_dt, separation_s):
            groups.append([])
        groups[-1].append(interval)
    return tuple(tuple(group) for group in groups)


def _separated(previous_end, first, dt, separation_s):
    return (first - previous_end) * dt >= separation_s - 1.0e-12


def _macro_candidate(occupancy, contributions, start_s, group, previous,
                     separation_s):
    release = _release_time(start_s, previous, separation_s,
                            occupancy.substep_dt)
    found = _interval_candidates(
        occupancy, contributions, start_s, group[0][0], group[-1][1], release)
    return found[0] if found else None


def _release_time(start_s, previous, separation_s, dt):
    if previous is None:
        return None
    return start_s + previous[-1][1] * dt + separation_s


def _occupied_intervals(occupancy):
    intervals, start = [], None
    for index in range(occupancy.substep_count + 1):
        start = _interval_state(intervals, start, index,
                                _occupied(occupancy, index))
    return tuple(intervals)


def _interval_state(intervals, start, index, occupied):
    if occupied:
        return _start_interval(start, index)
    return _end_interval(intervals, start, index)


def _start_interval(start, index):
    return index if start is None else start


def _end_interval(intervals, start, index):
    if start is not None:
        intervals.append((start, index))
        return None
    return start


def _occupied(occupancy, index):
    return index < occupancy.substep_count and (
        occupancy.mask & (1 << index))


def _interval_candidates(occupancy, contributions, start_s, first, end,
                         release):
    found = [item for item in contributions
             if first <= item.first_substep < end]
    grouped = {}
    for item in found:
        grouped.setdefault(item.first_substep, []).append(item)
    return tuple(_candidate(occupancy, start_s, index, items, release)
                 for index, items in sorted(grouped.items()))


def _candidate(occupancy, start_s, index, items, release):
    _same_geometry(items)
    representative = min(items, key=lambda item: (
        -item.rise_impulse_ns, item.shape_pair))
    dt = occupancy.substep_dt
    return ImpactCandidate(
        index, start_s + index * dt,
        representative.closing_speed_m_s, representative.midpoint_world_m,
        representative.normal_world, representative.normal,
        max(item.peak_impulse_ns for item in items),
        release,
        representative.shape_pair, representative.port_a,
        representative.port_b,
        sum(item.rise_impulse_ns for item in items),
        max(item.rise_duration_s for item in items),
        sum(item.impulse_ns for item in items),
        max(item.peak_force_n for item in items))


def _same_geometry(items):
    first = items[0]
    for item in items[1:]:
        position = math.dist(first.midpoint_world_m, item.midpoint_world_m)
        normal = sum(a * b for a, b in zip(first.normal, item.normal))
        if position > 1e-9 or normal < 1.0 - 1e-6:
            raise ValueError(
                "earliest summary substeps have conflicting geometry")


def qualifies(candidate, row, policy):
    if row.static_a and row.static_b:
        return False
    measures = (candidate.first_impulse_ns, candidate.rise_impulse_ns,
                candidate.peak_force_n)
    if not all(math.isfinite(value) and value > 0.0 for value in measures):
        return False
    return _threshold_qualifies(candidate, policy)


def censored_peak_force(candidate, policy, entry_proven):
    if candidate.first_substep != 0:
        return False
    if entry_proven:
        return False
    if (candidate.closing_speed_m_s >= policy.impact_closing_speed_m_s
            or candidate.rise_impulse_ns
            >= policy.impact_normal_impulse_ns):
        return False
    return candidate.peak_force_n >= policy.impact_peak_force_n


def _existing_qualifies(candidate, policy):
    if candidate.closing_speed_m_s >= policy.impact_closing_speed_m_s:
        return True
    return candidate.peak_force_n >= policy.impact_peak_force_n


def _rise_qualifies(candidate, policy):
    return candidate.rise_impulse_ns >= policy.impact_normal_impulse_ns


def _threshold_qualifies(candidate, policy):
    return (_existing_qualifies(candidate, policy)
            or _rise_qualifies(candidate, policy))


def strike_event(candidate, row):
    """Build one impulse-authoritative strike from representative evidence."""
    from .pbr_engine.core.contact_record import ContactRecord
    from .pbr_engine.core.observation import DiscreteStrikeEvent
    duration = max(candidate.duration_s, 1.0e-12)
    impulse = candidate.impulse_ns
    contact = ContactRecord(
        candidate.first_contact_s, candidate.port_a, candidate.port_b,
        candidate.normal,
        impulse_ns=impulse, duration_s=duration,
        peak_force_n=impulse / duration, source="automatic")
    mass = reduced_mass(row)
    energy = impulse * impulse / (2.0 * mass)
    return DiscreteStrikeEvent(
        candidate.first_contact_s, energy, v_impact_m_s=abs(impulse) / mass,
        tau_c_s=duration, position_m=candidate.midpoint_world_m,
        contact=contact)


def reduced_mass(row):
    if row.static_a:
        return row.mass_b
    if row.static_b:
        return row.mass_a
    return row.mass_a * row.mass_b / (row.mass_a + row.mass_b)
