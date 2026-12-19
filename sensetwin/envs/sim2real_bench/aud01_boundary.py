"""Open vessel profiles from aud01_props, expressed in centimetres."""

import warp as wp

TOTAL_ML = 115.0
COUNT = 65536
VOLUME = TOTAL_ML / COUNT
SPACING = VOLUME ** (1 / 3)
R = wp.constant(SPACING / 2)


@wp.func
def radii(z: float, mug: bool):
    if mug:
        inner = 3.1 + 0.2 * wp.clamp((z - 0.8) / 2.1, 0.0, 1.0)
        inner -= 0.1 * wp.clamp((z - 2.9) / 3.8, 0.0, 1.0)
        inner -= 0.32 * wp.clamp((z - 6.7) / 4.8, 0.0, 1.0)
        inner += 0.02 * wp.clamp((z - 11.5) / 0.3, 0.0, 1.0)
        outer = 2.9 + 0.6 * wp.clamp(z / 0.6, 0.0, 1.0)
        outer += 0.1 * wp.clamp((z - 0.6) / 2.3, 0.0, 1.0)
        outer -= 0.1 * wp.clamp((z - 2.9) / 4.0, 0.0, 1.0)
        outer -= 0.3 * wp.clamp((z - 6.9) / 4.9, 0.0, 1.0)
        return wp.vec2(inner, outer)
    u = wp.clamp((z - 1.5) / 8.0, 0.0, 1.0)
    inner = 3.65 + 0.02 * wp.clamp((z - 0.4) / 1.1, 0.0, 1.0) - 0.29 * u
    return wp.vec2(inner, 3.4 + 0.4 * wp.clamp(z / 0.3, 0.0, 1.0) - 0.3 * u)


@wp.func
def radius(p: wp.vec3, mug: bool):
    a = wp.vec2(p[0], p[1])
    if mug or p[1] < 2.0 or p[2] < 3.3:
        return wp.length(a)
    u = wp.clamp((p[2] - 3.3) / 6.2, 0.0, 1.0)
    for _ in range(4):
        d = wp.abs(wp.atan2(a[0], a[1]))
        lip = wp.max(0.0, 1.0 - d / 0.47) * u * wp.sqrt(u)
        a = wp.vec2(p[0] / (1.0 - 0.15 * lip), p[1] - 1.3 * lip)
    return wp.length(a)


@wp.func
def side(p: wp.vec3, mug: bool, idx: int):
    return radius(p, mug) - radii(p[2], mug)[idx]


@wp.func
def project_side(p: wp.vec3, mug: bool, idx: int):
    if (2.0 * float(idx) - 1.0) * side(p, mug, idx) > 3.0 * R:
        return p
    g = wp.vec3(0.0)
    for i in range(3):
        e = wp.vec3(0.0)
        e[i] = 0.001
        g[i] = (side(p + e, mug, idx) - side(p - e, mug, idx)) / 0.002
    norm = wp.max(wp.length(g), 0.001)
    sign = 2.0 * float(idx) - 1.0
    shift = wp.max(0.0, R - sign * side(p, mug, idx) / norm)
    return p + sign * shift * g / norm


@wp.func
def rim_or_side(old: wp.vec3, p: wp.vec3, mug: bool, top: float):
    if old[2] >= top and p[2] >= top:
        return p
    if old[2] >= top and side(p, mug, 0) > -R and side(p, mug, 1) < R:
        p[2] = top + R
        return p
    idx = int(side(old, mug, 0) > 0.0)
    return project_side(p, mug, idx)


@wp.func
def vessel(old: wp.vec3, p: wp.vec3, mug: bool):
    top = wp.where(mug, 11.8, 9.5)
    floor = wp.where(mug, 0.8, 0.4)
    if p[2] >= top + R or p[2] <= -R:
        return p
    if old[2] < 0.0 and side(p, mug, 1) <= 0.0:
        p[2] = -R
        return p
    p[2] = wp.where(side(old, mug, 0) <= 0.0, wp.max(floor + R, p[2]), p[2])
    return rim_or_side(old, p, mug, top)


@wp.func
def project(
    old: wp.vec3,
    x: wp.vec3,
    prev: wp.transform,
    pose: wp.transform,
    mug: wp.vec3,
):
    a = wp.transform_point(wp.transform_inverse(prev), old)
    b = wp.transform_point(wp.transform_inverse(pose), x)
    if wp.length(b) < 11.5:
        x += wp.transform_vector(pose, vessel(a, b, False) - b)
    if wp.length(x - mug) < 13.0:
        x = mug + vessel(old - mug, x - mug, True)
    x[2] = wp.max(R, x[2])
    return x


@wp.func
def inside(p: wp.vec3, mug: bool):
    bottom = wp.where(mug, 0.8, 0.4)
    top = wp.where(mug, 11.8, 9.5)
    return p[2] >= bottom and p[2] < top and side(p, mug, 0) < 0.0


@wp.func
def solid(p: wp.vec3, mug: bool):
    top = wp.where(mug, 11.8, 9.5)
    above_base = p[2] >= 0.0 and p[2] < top
    return above_base and side(p, mug, 1) < 0.0 and not inside(p, mug)
