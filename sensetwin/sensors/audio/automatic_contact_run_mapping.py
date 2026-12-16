"""Map version-4 run geometry and allocate one capture's friction measures."""
from dataclasses import replace

from .automatic_contact_impact_evidence import impact_contribution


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
        row = map_one(geometry, ports, registry, policy, batch)
        if row is None:
            return None, None
        mapped.append((run, row))
    representative = min(mapped, key=lambda item: (
        item[0].first_positive_substep, item[1].port_a, item[1].port_b))
    return mapped, representative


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
        impact_candidates=(contribution,))


def _friction_measures(summary, row, selected):
    if selected:
        return (summary.normal_impulse_ns,
                row.tangential_impulse_ns,
                summary.friction_work_j, summary.slip_distance_m)
    return 0.0, (0.0, 0.0, 0.0), 0.0, 0.0
