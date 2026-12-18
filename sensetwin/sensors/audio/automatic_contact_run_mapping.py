"""Map run geometry and allocate one capture's friction measures."""
from dataclasses import replace
import math

from .automatic_contact_impact_evidence import impact_contribution
from .automatic_contact_geometry import dot, unit
from .automatic_contact_measures import run_measures


def matching_runs(summary, batch):
    return tuple(run for run in batch.pair_impact_runs
                 if (run.world, run.shape0, run.shape1) == (
                     summary.world, summary.shape0, summary.shape1))


def map_runs(summary, runs, map_one, ports, registry, policy, batch):
    mapped = []
    for run in runs:
        geometry = replace(
            summary, first_midpoint_world_m=run.midpoint_world_m,
            first_normal_a_to_b=run.normal_a_to_b)
        row = _run_row(geometry, summary, run, map_one, ports, registry,
                       policy, batch)
        if row is None:
            return None, None
        mapped.append((run, row))
    representative = min(mapped, key=lambda item: (
        item[0].first_positive_substep, item[1].port_a, item[1].port_b))
    return mapped, representative


def _run_row(geometry, summary, run, map_one, ports, registry, policy, batch):
    row = map_one(geometry, ports, registry, policy, batch,
                  allow_unmatched=True)
    if row is not None:
        return row
    return _summary_fallback(summary, run, map_one, ports, registry,
                             policy, batch)


def _summary_fallback(summary, run, map_one, ports, registry, policy, batch):
    row = map_one(summary, ports, registry, policy, batch)
    if row is None or not _within_summary_drift(summary, run, row, ports,
                                                policy):
        raise ValueError(
            "contact maps to 0 support-port pairs within summary drift")
    return row


def _within_summary_drift(summary, run, row, ports, policy):
    position_limit = policy.capture_radius_m + (
        policy.graph_position_drift_m or 0.0)
    if math.dist(run.midpoint_world_m,
                 summary.first_midpoint_world_m) > position_limit:
        return False
    normal = unit(run.normal_a_to_b)
    minimum_dot = math.cos(math.radians(policy.graph_normal_drift_deg))
    by_name = {port.name: port for port in ports}
    return all(abs(dot(by_name[name].normal, normal)) >= minimum_dot
               for name in (row.port_a, row.port_b))


def run_friction(summary, row, run, representative, batch):
    dt = batch.duration_s / summary.substep_count
    contribution = impact_contribution(
        run, row.shape_pairs[0], row.normal, row.port_a, row.port_b, dt,
        summary.normal_impulse_ns)
    normal, tangent, work, slip = _friction_measures(
        summary, row, run is representative[0])
    return replace(
        row,
        normal_impulse_ns=normal, tangential_impulse_ns=tangent,
        friction_work_j=work, slip_distance_m=slip,
        impact_candidates=(contribution,),
        **run_measures(summary, run is representative[0]))


def _friction_measures(summary, row, selected):
    if selected:
        return (summary.normal_impulse_ns,
                row.tangential_impulse_ns,
                summary.friction_work_j, summary.slip_distance_m)
    return 0.0, (0.0, 0.0, 0.0), 0.0, 0.0
