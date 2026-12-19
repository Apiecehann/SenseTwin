"""Local bound on unresolved free-center displacement under compression."""
from math import fsum

import numpy as np

from ..core.contact_work import impulse_work_j
from .geometry_tolerance import _rows


def allowance(data, solve, trial):
    """Return a one-step error bound, never a source of work."""
    if "final_velocity_dt" not in data or _outputs(trial, solve.interaction):
        return 0.
    if not _attested(data, solve):
        return 0.
    with np.errstate(all="ignore"):
        return _bound(data, solve)


def _outputs(trial, key):
    contact = dict(trial.contacts)[key]
    if contact.compression_j or any(contact.direct_air_j):
        return True
    return any(max(dict(m.sources).get(key, (0.,))) > 0.
               for _, m in trial.banks)


def _attested(data, solve):
    if "solve_checksum" not in data:
        return False
    stamp = data["solve_checksum"].tobytes().hex()
    points = solve.points
    return (solve.solve_id.endswith(":" + stamp)
            and len({(p.bodies, p.shapes) for p in points}) == 1)


def _bound(data, solve):
    i = solve.substep_index
    dt = data["final_velocity_dt"][i]
    if dt <= 0 or dt != np.float32(data["duration_s"][i]):
        return 0.
    ids = [p.ordinal for p in solve.points]
    pair = _pair(data, solve.points[0].bodies, i)
    if pair is None:
        return 0.
    body, sign = pair
    rows = _rows(data, solve)
    center = data["body_pose_pre"][i, body, :3]
    end = data["body_pose_post"][i, body, :3]
    arms = data["point_world_m"][ids] - center
    twists = np.stack([data[name][i, body] for name in
                       ("body_twist_pre", "body_twist_post")])
    return _verified(rows, solve, arms, twists, sign, center, end, dt)


def _pair(data, bodies, step):
    index = {int(x): i for i, x in enumerate(data["pose_body"])}
    roles = dict(zip(index, data["body_role"], strict=True))
    roles[-1] = -1
    a, b = bodies
    if {roles.get(a), roles.get(b)} != {-1, 1}:
        return None
    sign = int(roles[a])
    free, fixed = bodies[::sign]
    if fixed >= 0 and not _static(data, step, index[fixed]):
        return None
    return index[free], sign


def _static(data, step, body):
    start = data["body_pose_pre"][step, body]
    end = data["body_pose_post"][step, body]
    twists = ("body_twist_pre", "body_twist_post")
    return np.array_equal(start, end) and not any(
        data[name][step, body].any() for name in twists)


def _verified(rows, solve, arms, twists, sign, center, end, dt):
    work = impulse_work_j(rows)
    if not np.array_equal(work, [p.signed_work_j for p in solve.points]):
        return 0.
    if not _consistent(rows, arms, twists * sign):
        return 0.
    velocity = twists[:, :3].astype(float)
    mask = _stalled(center, end, velocity, dt)
    return _debit(rows, velocity * sign, mask)


def _consistent(rows, arms, twists):
    return all(_matches(rows, prefix, arms, twist)
               for twist, prefix in zip(twists, ("", "post_"), strict=True))


def _matches(rows, prefix, arms, twist):
    angular = rows[prefix + "relative_angular_velocity_rad_s"]
    if not np.all(angular == twist[3:]):
        return False
    observed = rows[prefix + "relative_velocity_m_s"]
    v = twist[:3].astype(float)
    w = twist[3:].astype(float)
    r = arms.astype(float)
    predicted = v + np.cross(w, r)
    # Two FP32 products, subtraction and final addition, including FMA.
    a, b, c = abs(w)
    x, y, z = abs(r.T)
    scale = abs(v) + np.column_stack((b*z + c*y, c*x + a*z, a*y + b*x))
    error = 4 * np.finfo(np.float32).eps * scale
    return np.all(abs(predicted - observed) <= error)


def _stalled(center, end, velocity, dt):
    delta = velocity * float(dt)
    start = center.astype(float)
    if not np.array_equal((start + delta[1]).astype("f"), end):
        return np.zeros(3, bool)
    target = np.copysign(np.float32(np.inf), velocity[1].astype("f"))
    width = abs(np.nextafter(center, target) - start)
    worst = np.maximum(abs(delta), abs(delta.astype("f")))
    inside = (2 * worst < width).all(axis=0)
    unchanged = ((start + delta).astype("f") == center).all(axis=0)
    return inside & unchanged & (center == end) & np.isfinite(width)


def _debit(rows, velocity, mask):
    normal = rows["normal_a_to_b"]
    force = rows["force_on_body0_world_n"]
    if not np.all((normal * force).sum(axis=1) < 0):
        return 0.
    if not np.all(normal @ velocity.T < 0):
        return 0.
    separating = (normal[:, None] * velocity < 0).all(axis=(0, 1))
    loaded = (force[:, None] * velocity > 0).all(axis=(0, 1))
    axes = mask & separating & loaded
    speed = velocity.mean(0) * axes
    return _normal_work(rows, speed)


def _normal_work(rows, speed):
    shape = rows["relative_velocity_m_s"].shape
    linear = np.broadcast_to(speed, shape)
    projected = impulse_work_j(dict(
        rows, relative_velocity_m_s=linear,
        post_relative_velocity_m_s=linear))
    return fsum(projected[:, 0])
