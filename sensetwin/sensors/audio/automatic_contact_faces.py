"""Bind a sealed upward support certificate to its original solve."""
import numpy as np

from .pbr_engine.core.point_binding import Face

_FIELD = "horizontal_face_chord"
_PORTAL = "mpr_face_chord"


def validate(data, count):
    if _PORTAL in data and _FIELD not in data:
        raise ValueError("missing footprint evidence")
    for field in {_FIELD, _PORTAL}.intersection(data):
        _validate(data, count, field)


def _validate(data, count, field):
    values = data[field]
    if "solve_sequence" not in data or not isinstance(values, np.ndarray):
        raise ValueError("invalid support certificate")
    _check(values, count)


def _check(values, count):
    if values.shape != (count,) or values.dtype != np.float64:
        raise ValueError("invalid support column")
    if not np.all((values >= 0) & (values < 1)):
        raise ValueError("invalid support chord")


def faces(data, solves):
    if _FIELD not in data:
        return ()
    return tuple(filter(None, (_face(data, solve) for solve in solves)))


def _face(data, solve):
    if len(solve.points) != 4:
        return None
    if any(p.status == "normal_only" for p in solve.points):
        return None
    indices = [p.ordinal for p in solve.points]
    limits = data[_FIELD][indices]
    return _measured(data, indices, solve, limits)


def _measured(data, indices, solve, limits):
    chord = float(limits[0])
    if not chord or not np.all(limits == chord):
        return None
    return _compatible(data, indices, solve, _bound(data, indices, chord))


def _bound(data, indices, chord):
    if _PORTAL not in data:
        return chord
    extra = data[_PORTAL][indices]
    if not np.all(extra == extra[0]):
        return chord
    return max(chord, float(extra[0]))


def _compatible(data, indices, solve, chord):
    axis = (0., 0., 1.)
    normals = data["normal_a_to_b"][indices].astype(float)
    unit = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    if not np.all(np.linalg.norm(unit - axis, axis=1) <= chord):
        return None
    forces = data["force_on_body0_world_n"][indices].astype(float)
    if np.any(np.maximum((forces * unit).sum(axis=1), forces[:, 2]) > 0):
        return None
    return Face(solve, axis, chord)
