"""Start a device capture and reset its per-step scratch."""
from __future__ import annotations

import warp as wp

from .newton_contact_solve import SolverEvidence, count_claims
from .newton_contact_accumulator_points import PointTable, clock
from .newton_contact_accumulator_schema import F32, I32, V3


@wp.kernel(enable_backward=False)
def begin_pair_capture(
    contact_max: int, dt: wp.float64, substep_index: int,
    table: PointTable, count: I32,
    first_row: I32, first_positive_row: I32, capacity: int,
    evidence: SolverEvidence, substep_count: I32,
    capture_sequence: I32,
    duration_s: F32,
    current_substep: I32,
    out_substep_impulse: F32, tangent: V3, work: V3, weighted: V3,
):
    i = wp.tid()
    count_claims(evidence, i, capacity)
    first_row[i] = contact_max
    first_positive_row[i] = contact_max
    out_substep_impulse[i] = 0.0
    tangent[i] = wp.vec3()
    work[i] = wp.vec3()
    weighted[i] = wp.vec3()
    if i == 0:
        if substep_index < 0:
            current_substep[0] = substep_count[0]
        else:
            current_substep[0] = max(substep_index, substep_count[0])
        added = current_substep[0] + 1 - substep_count[0]
        clock(table, dt, count, contact_max)
        duration_s[0] += float(added) * wp.float32(dt)
        capture_sequence[0] += added
        substep_count[0] = current_substep[0] + 1
