"""Witness a converged inflated Minkowski portal for level support."""
from inspect import signature

import numpy as np

_EPS = float(np.finfo(np.float32).eps)
_INFLATE = 1.e-4  # Newton convex dispatch with zero shape margins.


def dispatch(model, manager):
    """Bind the unsplit Newton convex path. Unknown paths get no witness."""
    try:
        pipeline = manager._collision_pipeline
        if pipeline.model is not model or not _newton(manager):
            return None
        return _settings(model, pipeline.narrow_phase)
    except (AttributeError, ImportError, KeyError, TypeError, ValueError):
        return None


def _newton(manager):
    from newton.solvers import SolverMuJoCo

    rigid = getattr(manager, "_entry_solvers", {}).get("rigid")
    solver = rigid or manager._solver
    return type(solver) is SolverMuJoCo and not solver._use_mujoco_contacts


def _settings(model, phase):
    from newton import ShapeFlags
    from newton._src.geometry.mpr import create_solve_mpr
    from newton._src.geometry.support_function import support_map

    kernel = phase.narrow_phase_kernel
    if phase.split_gjk_mpr or phase.speculative:
        return None
    if kernel.func.__name__ != "narrow_phase_kernel_gjk_mpr":
        return None
    core = create_solve_mpr(support_map).core.func
    depth = signature(core).parameters["COLLIDE_EPSILON"].default
    margins = model.shape_margin.numpy()
    hydro = model.shape_flags.numpy() & int(ShapeFlags.HYDROELASTIC)
    return (margins == 0) & (hydro == 0), float(depth)


def limit(settings, pair, box, hull, rows, chord):
    if settings is None or not chord:
        return 0.
    enabled, depth = settings
    if not np.all(enabled[list(pair)]):
        return 0.
    return _limit(box, hull, rows, chord, depth)


def _limit(box, hull, rows, chord, depth):
    normals = rows["normal_a_to_b"].astype(float)
    with np.errstate(invalid="ignore"):
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    delta = np.linalg.norm(normals - [0., 0., 1.], axis=1)
    offset = (rows["pose1"][0, :3].astype(float) - rows["pose0"][0, :3])
    length = np.linalg.norm(box) + hull[1] + np.linalg.norm(offset)
    bound = depth / length
    if not chord < delta.max() <= bound <= np.sqrt(_EPS):
        return 0.
    return _witness(box, hull[2], offset, normals, depth, bound)


def _witness(box, vertices, offset, normals, depth, bound):
    # Only centered shapes, matching Newton's center ray.
    with np.errstate(invalid="ignore", divide="ignore"):
        plane = _portal(box, vertices, offset, depth)
    if plane is None:
        return 0.
    if not np.all(np.linalg.norm(normals - plane, axis=1) <= _EPS):
        return 0.
    return bound


def _portal(box, vertices, offset, depth):
    if np.any(vertices.max(axis=0) != -vertices.min(axis=0)):
        return None

    # Construct a single candidate triangle, without a solver loop.
    def support(d):
        corner = vertices[np.argmin(vertices @ d)]
        point = np.sign(d) * box - offset - corner
        return point + _INFLATE * d / np.linalg.norm(d)

    a = support(offset)
    b = support(np.cross(a, -offset))
    c = support(np.cross(a + offset, b + offset))
    d = support(np.cross(b - a, c - a))
    return _check(d, b, c, offset, support, depth)


def _check(a, b, c, offset, support, depth):
    plane = np.cross(b - a, c - a)
    plane /= np.linalg.norm(plane)
    if not _inside_ray(a, b, c, offset, plane):
        return None
    if not 0 <= (support(plane) - a) @ plane <= depth:
        return None
    return plane


def _inside_ray(a, b, c, ray, plane):
    edges = np.cross([a, b, c], [b, c, a])
    return plane @ a > 0 and np.all(edges @ ray > 0)
