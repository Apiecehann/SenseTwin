"""Derive representative impacts from unioned shape-pair substep evidence."""
from dataclasses import dataclass
import math

from .automatic_contact_geometry import unit
from .automatic_contact_impact_event import AutomaticStrikeEvent, Rise
from .automatic_contact_impact_macro import (
    aggregate_macro_evidence, contribution_index, impact_speed,
    measured_closing_speed,
    normal_cosine, normal_impulse_total,
    qualification_impulse_ns, qualification_peak_force_n, reduced_mass,
    single_macro_impulse)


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
    normal_a_to_b: tuple[float, float, float] = (0.0, 0.0, 1.0)
    relative_normal_speed_m_s: float = 0.0
    normal_cosine: float = 0.0
    normal_impulse_ns: float | None = None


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
    normal_a_to_b: tuple[float, float, float] = (0.0, 0.0, 1.0)
    normal_cosine: float = 1.0
    macro_release_s: float | None = None
    relative_normal_speed_m_s: float = 0.0
    momentum_impulse_ns: float | None = None
    qualification_impulse_ns: float | None = None
    qualification_peak_force_n: float | None = None
    closing_speed_source: str = ""
    confirmed_s: float | None = None
    rises: tuple[Rise, ...] = ()

    @property
    def impulse_ns(self):
        return self.rise_impulse_ns

    @property
    def duration_s(self):
        return self.rise_duration_s

def impact_contribution(run, shapes, normal, port_a, port_b, dt,
                        normal_impulse_ns=None):
    return ImpactContribution(
        shape_pair=shapes, port_a=port_a, port_b=port_b,
        first_substep=run.first_positive_substep,
        impulse_ns=run.first_positive_normal_impulse_ns,
        closing_speed_m_s=run.first_positive_closing_speed_m_s,
        midpoint_world_m=tuple(run.midpoint_world_m),
        normal_world=unit(run.normal_a_to_b), normal=normal,
        normal_a_to_b=unit(run.normal_a_to_b),
        normal_cosine=normal_cosine(run),
        normal_impulse_ns=normal_impulse_ns,
        relative_normal_speed_m_s=getattr(
            run, "first_positive_relative_normal_speed_m_s", 0.0),
        peak_impulse_ns=run.peak_substep_normal_impulse_ns,
        peak_substep_index=run.peak_substep_index,
        rise_impulse_ns=run.rise_normal_impulse_ns,
        peak_force_n=run.peak_normal_force_n,
        rise_duration_s=(run.peak_substep_index
                         - run.first_positive_substep + 1) * dt)


def impact_candidates(occupancy, contributions, start_s, separation_s):
    """Union occupancy before grouping positive witnesses into macro-runs."""
    groups = _macro_groups(occupancy, separation_s)
    macros = _macro_indices(occupancy, groups)
    by_substep, ambiguous = contribution_index(contributions)
    candidates = _scan_candidates(
        occupancy, start_s, separation_s, groups, macros, by_substep,
        ambiguous)
    representative = candidates[0].first_substep if candidates else None
    impulse = single_macro_impulse(contributions, len(groups), representative)
    return aggregate_macro_evidence(candidates, impulse)


def _scan_candidates(occupancy, start_s, separation_s, groups, macros,
                     by_substep, ambiguous):
    candidates = []
    for index in range(occupancy.substep_count):
        candidate = _candidate_at(
            occupancy, start_s, separation_s, groups, macros, by_substep,
            index, ambiguous)
        if candidate is not None:
            candidates.append(candidate)
    return tuple(candidates)


def _candidate_at(occupancy, start_s, separation_s, groups, macros,
                   by_substep, index, ambiguous):
    items = by_substep.get(index)
    macro = macros[index]
    if items is None or macro is None:
        return None
    previous = None if macro == 0 else groups[macro - 1]
    return _candidate(
        occupancy, start_s, index, items,
        _release_time(start_s, previous, separation_s, occupancy.substep_dt),
        _macro_release(start_s, groups[macro], separation_s,
                        occupancy.substep_dt), ambiguous)


def _macro_indices(occupancy, groups):
    result = [None] * (occupancy.substep_count + 1)
    for macro, group in enumerate(groups):
        _mark_macro(result, group, macro)
    return result


def _mark_macro(result, group, macro):
    for first, end in group:
        for index in range(first, end):
            result[index] = macro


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


def _release_time(start_s, previous, separation_s, dt):
    if previous is None:
        return None
    return start_s + previous[-1][1] * dt + separation_s


def _macro_release(start_s, group, separation_s, dt):
    return start_s + group[-1][1] * dt + separation_s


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


def _candidate(occupancy, start_s, index, items, release, macro_release,
               ambiguous):
    _same_geometry(items)
    _require_measures(items)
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
        max(item.peak_force_n for item in items),
        representative.normal_a_to_b,
        min(item.normal_cosine for item in items), macro_release,
        min(item.relative_normal_speed_m_s for item in items),
        rises=tuple(Rise(i.shape_pair, i.rise_duration_s, i.rise_impulse_ns)
                    for i in items),
        qualification_impulse_ns=normal_impulse_total(items, ambiguous),
        qualification_peak_force_n=max(item.peak_force_n for item in items),
        closing_speed_source=(
            "measured_contact_first_positive"
            if measured_closing_speed(representative) > 0.0 else ""))


def _require_measures(items):
    missing = next((getattr(item, name) for item in items for name in (
        "peak_impulse_ns", "rise_impulse_ns", "rise_duration_s",
        "peak_force_n") if getattr(item, name) is None), None)
    if missing is not None:
        raise TypeError(f"missing impact measure: {missing}")


def _same_geometry(items):
    first = items[0]
    for item in items[1:]:
        position = math.dist(first.midpoint_world_m, item.midpoint_world_m)
        normal = sum(a * b for a, b in zip(first.normal, item.normal))
        if position > 1e-9 or normal < 1.0 - 1e-6:
            raise ValueError(
                "earliest summary substeps have conflicting geometry")


def qualifies(candidate, row, policy):
    """Require accumulated contact strength; motion owns directionality."""
    return (not (row.static_a and row.static_b)
            and _rise_strength(candidate, policy))


def _rise_strength(candidate, policy):
    speed = measured_closing_speed(candidate)
    return (qualification_impulse_ns(candidate)
            >= policy.impact_normal_impulse_ns
            and speed >= policy.impact_closing_speed_m_s
            and qualification_peak_force_n(candidate)
            >= policy.impact_peak_force_n)


def strike_event(candidate, row):
    """Build one impulse-authoritative strike from representative evidence."""
    mass = reduced_mass(row)
    return _measured_strike(candidate, _contact(candidate), mass)


def _contact(candidate):
    from .pbr_engine.core.contact_record import ContactRecord
    return ContactRecord(
        candidate.first_contact_s, candidate.port_a, candidate.port_b,
        candidate.normal,
        impulse_ns=candidate.impulse_ns,
        duration_s=max(candidate.duration_s, 1.0e-12),
        peak_force_n=candidate.peak_force_n, source="automatic")


def _measured_strike(candidate, contact, mass):
    impulse = candidate.impulse_ns
    speed, source = impact_speed(candidate, mass)
    return AutomaticStrikeEvent(
        candidate.first_contact_s, impulse * impulse / (2.0 * mass),
        v_impact_m_s=speed, tau_c_s=contact.duration_s,
        position_m=candidate.midpoint_world_m, contact=contact,
        v_impact_source=source,
        qualification_impulse_ns=qualification_impulse_ns(candidate),
        qualification_peak_force_n=qualification_peak_force_n(candidate),
        qualification_closing_speed_m_s=measured_closing_speed(candidate),
        closing_speed_source=candidate.closing_speed_source)
