"""Local uncertainty in sliding work from an independently certified face."""

from math import fsum, sqrt

import numpy as np

from ..core.contact_work import impulse_work_j


def tolerances(binding, coupled, faces):
    """Return the change in available sliding loss, by verified solve."""
    result = {}
    for face in faces:
        key = face.solve.interaction
        if key in result:
            raise ValueError("duplicate face evidence")
        result[key] = _tolerance(binding.contact_points(), face,
                                 coupled.get(key))
    return result


def _tolerance(data, face, verified):
    if verified != face.solve:
        raise ValueError("unmatched face evidence")
    points = face.solve.points
    _coverage(points)
    rows = _rows(data, face.solve)
    actual = impulse_work_j(rows)
    if not np.array_equal(actual, [p.signed_work_j for p in points]):
        raise ValueError("inconsistent measured work")
    normal = _normal(rows, face)
    nominal = impulse_work_j(dict(rows, normal_a_to_b=normal))
    # The cross products in impulse_work_j keep small tangents intact.
    # Sliding changes by P.T @ (n n.T - m m.T) @ V for unit n and m.
    # Roll and spin stay charged in their original frame.
    return _difference(actual, nominal)


def _difference(actual, nominal):
    # A purely axial measurement cannot establish a sliding residual.
    projected = np.where(actual[:, 1] == 0., np.maximum(nominal[:, 1], 0.),
                         nominal[:, 1])
    measured = fsum(fsum(row[1:]) for row in actual)
    changed = fsum((*projected, *actual[:, 2:].flat))
    delta = fsum((*actual[:, 1], *-projected))
    available = max(0., -changed) - max(0., -measured)
    return max(0., min(delta, available))


def _coverage(points):
    if any(p.status == "normal_only" for p in points):
        raise ValueError("face requires unchanged full loads")
    if len({(p.shapes, p.bodies) for p in points}) != 1:
        raise ValueError("inconsistent face orientation")


def _rows(data, solve):
    indices = [p.ordinal for p in solve.points]
    step = solve.substep_index
    try:
        return _select(data, indices, step)
    except (KeyError, IndexError) as error:
        raise ValueError("missing face work evidence") from error


def _select(data, indices, step):
    counts = data["point_count"]
    start = sum(counts[:step])
    if not start <= min(indices) <= max(indices) < start + counts[step]:
        raise ValueError("wrong face substep")
    rows = dict(point_count=np.array([len(indices)]),
                duration_s=data["duration_s"][[step]])
    for key in ("normal_a_to_b", "force_on_body0_world_n",
                "torque_on_body0_contact_nm", "relative_velocity_m_s",
                "relative_angular_velocity_rad_s",
                "post_relative_velocity_m_s",
                "post_relative_angular_velocity_rad_s"):
        rows[key] = data[key][indices].astype(float)
    return rows


def _axis(face):
    if not 0 <= face.max_chord < sqrt(2.):
        raise ValueError("invalid face uncertainty")
    axis = np.asarray(face.nominal_a_to_b, float)
    if axis.shape != (3,):
        raise ValueError("invalid nominal normal")
    return axis


def _normal(rows, face):
    axis = _axis(face)
    actual = rows["normal_a_to_b"]
    with np.errstate(all="ignore"):
        unit = actual / np.linalg.norm(actual, axis=1, keepdims=True)
        delta = unit - axis / np.linalg.norm(axis)
    if not np.all(np.linalg.norm(delta, axis=1) <= face.max_chord):
        raise ValueError("outside certified face uncertainty")
    _compression(rows["force_on_body0_world_n"], actual, axis)
    return np.broadcast_to(axis, actual.shape)


def _compression(force, actual, axis):
    if np.any((force * actual).sum(axis=1) > 0):
        raise ValueError("tensile measured force")
    if np.any(force @ axis > 0):
        raise ValueError("tensile nominal force")
