"""Keep unmodified observations and isolate defective interval inputs."""
import numpy as np
import warp as wp

from .newton_contact_accumulator_geometry import (
    _contact_normal_is_valid, _contact_world, _endpoint, _row_is_valid,
)
from .newton_contact_accumulator_schema import I32, Spatial, V3, Xform
from .newton_contact_accumulator_work import motion
from .newton_contact_inactivity import (
    SolverEvidence, _inactive_export, check_invalid,
)

INACTIVE = wp.constant(-1)
NORMAL = wp.constant(1)
GEOMETRY = wp.constant(2)
WRENCH = wp.constant(3)
MOTION = wp.constant(4)
IDENTITY = wp.constant(5)


def check_mode(tolerate_invalid, capture_substeps):
    if not isinstance(tolerate_invalid, bool):
        raise ValueError("tolerate_invalid must be a bool")
    if tolerate_invalid and not capture_substeps:
        raise ValueError("fault isolation requires substep capture")


@wp.func
def _reject(code: int, i: int, a: I32, b: I32, worlds: I32, overflow: I32):
    # Faulty normals still contribute to legacy rejection diagnostics.
    if code != 0 and code != NORMAL:
        return True
    if wp.max(a[i], b[i]) >= worlds.shape[0]:
        overflow[0] = 1
        return True
    return False


@wp.func
def admit(
    code: int, overflow: I32, view: SolverEvidence, i: int, count: int,
    normals: V3, forces: Spatial, a: I32, b: I32, worlds: I32,
    invalid_count: I32, invalid_row: I32, invalid_world: I32,
    invalid_shape0: I32, invalid_shape1: I32, invalid_normal: V3,
):
    if _reject(code, i, a, b, worlds, overflow):
        return False
    if code == NORMAL or not _contact_normal_is_valid(normals[i]):
        check_invalid(
            view, i, count, normals[i], forces[i], a, b, worlds,
            invalid_count, invalid_row, invalid_world,
            invalid_shape0, invalid_shape1, invalid_normal)
        return False
    return _row_is_valid(i, count, a[i], b[i]) != 0


@wp.struct
class Surface:
    point0_local_m: wp.vec3
    point1_local_m: wp.vec3
    raw_normal_a_to_b: wp.vec3
    signed_gap_m: float
    inclusion_margin_m: float
    gap_valid: int
    code: int


@wp.func
def surface(
    view: SolverEvidence, sequence: int, row: int, code: int,
    reverse: bool, pa: wp.vec3, pb: wp.vec3, normal: wp.vec3,
):
    gap, margin, valid = _distance(view, sequence, row)
    if reverse:
        return Surface(pb, pa, -normal, gap, margin, valid, code)
    return Surface(pa, pb, normal, gap, margin, valid, code)


@wp.func
def _distance(view: SolverEvidence, sequence: int, row: int):
    # Only a verified export witnesses the signed distance and threshold.
    if sequence <= 0:
        return 0.0, 0.0, 0
    gap = view.distance[row]
    margin = view.margin[row]
    if wp.isfinite(gap) and wp.isfinite(margin):
        return gap, margin, 1
    return 0.0, 0.0, 0


@wp.func
def _identity(a: int, b: int, worlds: I32):
    if wp.min(a, b) < 0 or wp.max(a, b) >= worlds.shape[0]:
        return -1, False
    return _contact_world(worlds, a, b), _same_pair(a, b, worlds)


@wp.func
def _same_pair(a: int, b: int, worlds: I32):
    if wp.min(worlds[a], worlds[b]) >= 0 and worlds[a] != worlds[b]:
        return False
    return a != b


@wp.func
def _finite_motion(
    a: int, b: int, point: wp.vec3, bodies: I32, poses: Xform,
    twists: Spatial, com: V3,
):
    v, w = motion(a, b, point, bodies, poses, twists, com)
    return wp.isfinite(v) and wp.isfinite(w)


@wp.func
def _mechanics(
    a: int, b: int, point: wp.vec3, bodies: I32, poses: Xform,
    pre: Spatial, post: Spatial, com: V3, wrench: wp.spatial_vector,
):
    if not wp.isfinite(point):
        return GEOMETRY
    if not wp.isfinite(wrench):
        return WRENCH
    return _twists(a, b, point, bodies, poses, pre, post, com)


@wp.func
def _twists(
    a: int, b: int, point: wp.vec3, bodies: I32, poses: Xform,
    pre: Spatial, post: Spatial, com: V3,
):
    if not _finite_motion(a, b, point, bodies, poses, pre, com):
        return MOTION
    if not _finite_motion(a, b, point, bodies, poses, post, com):
        return MOTION
    return 0


@wp.func
def reason(
    view: SolverEvidence, i: int, count: int, a: int, b: int,
    pa: wp.vec3, pb: wp.vec3, normal: wp.vec3, wrench: wp.spatial_vector,
    worlds: I32, bodies: I32, poses: Xform, pre: Spatial, post: Spatial,
    com: V3,
):
    world, valid = _identity(a, b, worlds)
    if not valid:
        return world, IDENTITY
    if not _unit(normal):
        return world, _normal(view, i, count, a, b, worlds, normal, wrench)
    p = _endpoint(a, pa, bodies, poses) + _endpoint(b, pb, bodies, poses)
    code = _mechanics(a, b, 0.5 * p, bodies, poses, pre, post, com, wrench)
    return world, code


@wp.func
def _unit(normal: wp.vec3):
    if not _contact_normal_is_valid(normal):
        return False
    return wp.abs(wp.length(wp.vec3d(normal)) - wp.float64(1.0)) <= (
        wp.float64(0.0001))


@wp.func
def _normal(
    view: SolverEvidence, i: int, count: int, a: int, b: int,
    worlds: I32, normal: wp.vec3, wrench: wp.spatial_vector,
):
    if _inactive_export(view, i, count, a, b, worlds, normal, wrench):
        return INACTIVE
    return NORMAL


def _order(rows):
    return np.lexsort((rows["solver_row"], rows["step"]))


def separate(table, rows, steps):
    """Drain both sets in the original order of the live Newton export."""
    if table.raw is None:
        return rows, _order(rows), {}
    size = len(rows)
    raw = (table.raw[:size].numpy() if size
           else np.empty(0, dtype=Surface.numpy_dtype()))
    good = raw["code"] == 0
    faults = _faults(rows[~good], raw[~good], steps)
    points = rows[good]
    order = _order(points)
    fields = {k: raw[k][good][order] for k in raw.dtype.names[:-1]}
    fields.update(pose0=points["pose0"][order], pose1=points["pose1"][order])
    return points, order, {**fields, **faults}


def _faults(rows, raw, steps):
    order = _order(rows)
    count = np.bincount(rows["step"], minlength=steps)
    names = ("world", "shape0", "shape1", "solver_row",
             "force_on_body0_world_n", "torque_on_body0_contact_nm")
    return {
        "fault_count": count.astype(np.int32),
        "fault_code": raw["code"][order],
        "fault_normal_a_to_b": raw["raw_normal_a_to_b"][order],
        "fault_point0_local_m": raw["point0_local_m"][order],
        "fault_point1_local_m": raw["point1_local_m"][order],
        **{"fault_" + k: rows[k][order] for k in names},
    }
