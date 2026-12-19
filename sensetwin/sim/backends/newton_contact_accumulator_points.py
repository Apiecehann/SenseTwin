"""Bounded device table preserving solver rows before pair reduction."""
import numpy as np
import warp as wp

from .newton_contact_accumulator_schema import I32, Spatial, V3, Xform
from .newton_contact_accumulator_work import motion
from .newton_contact_solve import SolverEvidence, solve_sequence
from .newton_contact_accumulator_geometry import _body_transform
from .newton_contact_faces import certify


@wp.struct
class PointRow:
    step: wp.int32
    solver_row: wp.int32
    solve_sequence: wp.int32
    world: wp.int32
    shape0: wp.int32
    shape1: wp.int32
    body0: wp.int32
    body1: wp.int32
    point_world_m: wp.vec3
    normal_a_to_b: wp.vec3
    force_on_body0_world_n: wp.vec3
    torque_on_body0_contact_nm: wp.vec3
    relative_velocity_m_s: wp.vec3
    relative_angular_velocity_rad_s: wp.vec3
    post_relative_velocity_m_s: wp.vec3
    post_relative_angular_velocity_rad_s: wp.vec3
    pose0: wp.transform
    pose1: wp.transform


@wp.struct
class PointTable:
    rows: wp.array(dtype=PointRow)
    size: I32
    overflow: I32
    step: I32
    durations: wp.array(dtype=wp.float64)


def allocate(owner):
    table = PointTable()
    table.rows = wp.empty(
        owner.substep_force_capacity, dtype=PointRow, device=owner.device)
    table.size = wp.zeros(1, dtype=wp.int32, device=owner.device)
    table.step = owner.current_substep
    table.overflow = owner._substep_overflow
    table.durations = wp.zeros(
        owner.occupancy_substep_capacity, dtype=wp.float64,
        device=owner.device)
    return table


@wp.func
def clock(table: PointTable, dt: wp.float64, count: I32, capacity: int):
    if table.durations:
        _duration(table, dt, count[0], capacity)


@wp.func
def _duration(table: PointTable, dt: wp.float64, count: int, capacity: int):
    step = table.step[0]
    if step < table.durations.shape[0]:
        table.durations[step] = dt
    if count > capacity:
        table.overflow[0] = 1


@wp.func
def record(
    table: PointTable, row: int, world: int, a: int, b: int, bodies: I32,
    point: wp.vec3, normal: wp.vec3, force: wp.vec3, torque: wp.vec3,
    velocity: wp.vec3, angular: wp.vec3, poses: Xform, post: Spatial, com: V3,
    evidence: SolverEvidence, count: int, raw_normal: wp.vec3,
):
    if not table.rows:
        return
    index = wp.atomic_add(table.size, 0, 1)
    if index >= table.rows.shape[0]:
        wp.atomic_max(table.overflow, 0, 1)
        return
    after_v, after_w = motion(a, b, point, bodies, poses, post, com)
    sequence = solve_sequence(evidence, row, count, world, raw_normal)
    table.rows[index] = PointRow(
        table.step[0], row, sequence, world, a, b, bodies[a], bodies[b],
        point, normal, force, torque, velocity, angular, after_v, after_w,
        _body_transform(bodies[a], poses), _body_transform(bodies[b], poses))


def drain(table, steps, assets=None):
    size = int(table.size.numpy()[0])
    rows = (table.rows[:size].numpy() if size
            else np.empty(0, dtype=PointRow.numpy_dtype()))
    order = np.lexsort((rows["solver_row"], rows["step"]))
    counts = np.bincount(rows["step"], minlength=steps)
    return {
        "duration_s": table.durations.numpy()[:steps].copy(),
        "substep_index": np.arange(steps, dtype=np.int32),
        "point_count": counts.astype(np.int32),
        **{name: rows[name][order] for name in rows.dtype.names[1:-2]},
        **certify(assets, rows, order),
    }
