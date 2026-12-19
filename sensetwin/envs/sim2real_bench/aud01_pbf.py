"""Wendland C2 position-based fluid kernels in centimetres."""

import warp as wp

from .aud01_boundary import inside, project


@wp.kernel
def predict(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    old: wp.array(dtype=wp.vec3),
    prev: wp.transform,
    pose: wp.transform,
    mug: wp.vec3,
    dt: float,
    candidate: wp.array2d(dtype=wp.vec3),
    correction: wp.array2d(dtype=wp.vec3),
):
    i = wp.tid()
    old[i] = x[i]
    y = x[i] + dt * (v[i] + wp.vec3(0.0, 0.0, -981.0 * dt))
    x[i] = project(x[i], y, prev, pose, mug)
    if candidate:
        candidate[0, i] = y
        correction[0, i] = x[i] - y


@wp.kernel
def constrain(
    x: wp.array(dtype=wp.vec3),
    dx: wp.array(dtype=wp.vec3),
    pose: wp.transform,
    mug: wp.vec3,
    index: int,
    candidate: wp.array2d(dtype=wp.vec3),
    correction: wp.array2d(dtype=wp.vec3),
):
    i = wp.tid()
    y = x[i] + dx[i]
    x[i] = project(x[i], y, pose, pose, mug)
    if candidate:
        candidate[index, i] = y
        correction[index, i] = x[i] - y


@wp.kernel
def velocity(
    x: wp.array(dtype=wp.vec3),
    old: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    dt: float,
):
    i = wp.tid()
    v[i] = (x[i] - old[i]) / dt


@wp.kernel
def classify(
    x: wp.array(dtype=wp.vec3),
    pose: wp.transform,
    mug: wp.vec3,
    region: wp.array(dtype=int),
    counts: wp.array(dtype=int),
):
    i = wp.tid()
    local = wp.transform_point(wp.transform_inverse(pose), x[i])
    idx = int(1)
    if inside(local, False):
        idx = 0
    if inside(x[i] - mug, True):
        idx = 2
    region[i] = idx
    wp.atomic_add(counts, idx, 1)


@wp.func
def wendland_w(r: wp.vec3, h: float) -> float:
    d = wp.length(r)
    if d >= h:
        return 0.0
    q = d / h
    a = 1.0 - q
    c = 21.0 / (2.0 * 3.141592653589793 * h * h * h)
    return c * a * a * a * a * (1.0 + 4.0 * q)


@wp.func
def wendland_grad(r: wp.vec3, h: float) -> wp.vec3:
    d = wp.length(r)
    if d >= h or d < 1.0e-7:
        return wp.vec3(0.0, 0.0, 0.0)
    q = d / h
    a = 1.0 - q
    coef = -210.0 / (3.141592653589793 * h * h * h * h * h) * (a * a * a)
    return coef * r


@wp.kernel
def pbf_compute_lambda(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    lam: wp.array(dtype=float),
    rho_out: wp.array(dtype=float),
    h: float,
    p_vol: float,
):
    i = wp.tid()
    xi = x[i]
    rho = float(0.0)
    grad_i = wp.vec3(0.0, 0.0, 0.0)
    sum_grad2 = float(0.0)

    for j in wp.hash_grid_query(grid, xi, h):
        r = xi - x[j]

        g = p_vol * wendland_grad(r, h)
        rho += p_vol * wendland_w(r, h)
        grad_i += g
        sum_grad2 += wp.dot(g, g)
    rho_out[i] = rho
    c = wp.max(rho - 1.0, 0.0)
    lam[i] = -c / (sum_grad2 + wp.dot(grad_i, grad_i) + 1.2e-3)


@wp.kernel
def pbf_apply_delta(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    lam: wp.array(dtype=float),
    delta: wp.array(dtype=wp.vec3),
    h: float,
    p_vol: float,
):
    i = wp.tid()
    xi = x[i]
    li = lam[i]
    corr = wp.vec3(0.0, 0.0, 0.0)
    w_ref = wendland_w(wp.vec3(0.28 * h, 0.0, 0.0), h)

    k_scorr = -0.0008 * h * h
    for j in wp.hash_grid_query(grid, xi, h):
        r = xi - x[j]
        ratio = wendland_w(r, h) / w_ref
        s_corr = k_scorr * (ratio * ratio * ratio * ratio)
        corr += (li + lam[j] + s_corr) * p_vol * wendland_grad(r, h)
    len_c = wp.length(corr)
    max_step = 0.18 * h
    if len_c > max_step:
        corr = corr * (max_step / len_c)
    delta[i] = 0.32 * corr


@wp.kernel
def pbf_apply_xsph(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    v_in: wp.array(dtype=wp.vec3),
    rho: wp.array(dtype=float),
    v_out: wp.array(dtype=wp.vec3),
    h: float,
    p_vol: float,
):
    i = wp.tid()
    xi = x[i]
    vi = v_in[i]
    dv = wp.vec3(0.0, 0.0, 0.0)
    for j in wp.hash_grid_query(grid, xi, h):
        r = xi - x[j]
        rj = wp.max(rho[j], 0.25)
        dv += (p_vol / rj) * wendland_w(r, h) * (v_in[j] - vi)
    v_out[i] = vi + 0.024 * dv
