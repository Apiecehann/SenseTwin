"""Display-only density reconstruction from particle positions."""

import warp as wp

from .aud01_boundary import solid


@wp.func
def relax(
    mean_shift: wp.vec3, w_sum: float, nb_count: int, r_query_cm: float
):
    shift = wp.vec3(0.0, 0.0, 0.0)
    if nb_count >= 6:
        shift = 0.52 * (mean_shift / w_sum)
        s_len = wp.length(shift)
        max_s = 0.45 * r_query_cm
        if s_len > max_s:
            shift = shift * (max_s / s_len)

    return shift


@wp.func
def neighbors(
    grid: wp.uint64,
    x_cm: wp.array(dtype=wp.vec3),
    xi: wp.vec3,
    r_query_cm: float,
):
    w_sum = float(0.0)
    mean_shift = wp.vec3(0.0, 0.0, 0.0)
    nb_count = int(0)

    for j in wp.hash_grid_query(grid, xi, r_query_cm):
        d_vec = x_cm[j] - xi
        dist = wp.length(d_vec)
        if dist < r_query_cm:
            u = 1.0 - (dist / r_query_cm)
            w = u * u * u
            w_sum += w
            mean_shift += w * d_vec
            nb_count += 1

    return relax(mean_shift, w_sum, nb_count, r_query_cm), nb_count


@wp.kernel
def compute_relaxed_anisotropy(
    grid: wp.uint64,
    x_cm: wp.array(dtype=wp.vec3),
    v_cm: wp.array(dtype=wp.vec3),
    phase: wp.array(dtype=int),
    centres_m: wp.array(dtype=wp.vec3),
    inv_G: wp.array(dtype=wp.mat33),
    extents_m: wp.array(dtype=wp.vec3),
    amps: wp.array(dtype=float),
    r_query_cm: float,
    base_rad_m: float,
):
    i = wp.tid()
    xi = x_cm[i]

    shift, nb_count = neighbors(grid, x_cm, xi, r_query_cm)
    outside = phase[i] == 1
    min_nb = wp.where(outside, 4, 8)
    c_m = (xi + shift) * 0.01
    centres_m[i] = c_m

    if nb_count < min_nb:
        amps[i] = 0.0
        extents_m[i] = wp.vec3(0.0, 0.0, 0.0)
        inv_G[i] = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        return

    vi_m = v_cm[i] * 0.01
    spd = wp.length(vi_m)

    scale = wp.where(nb_count < 10, 0.85, 1.0)
    r_perp = base_rad_m * wp.where(outside, 1.08, scale)
    stretch = 1.0 + wp.where(
        outside, wp.min(spd * 2.25, 2.85), wp.min(spd * 0.45, 0.55)
    )
    r_para = r_perp * stretch

    if spd > 0.04:
        d_hat = vi_m / spd
    else:
        d_hat = wp.vec3(0.0, 0.0, 1.0)

    inv_perp = 1.0 / r_perp
    inv_para = 1.0 / r_para
    diff_inv = inv_para - inv_perp
    g00 = inv_perp + diff_inv * d_hat[0] * d_hat[0]
    g01 = diff_inv * d_hat[0] * d_hat[1]
    g02 = diff_inv * d_hat[0] * d_hat[2]
    g11 = inv_perp + diff_inv * d_hat[1] * d_hat[1]
    g12 = diff_inv * d_hat[1] * d_hat[2]
    g22 = inv_perp + diff_inv * d_hat[2] * d_hat[2]

    inv_G[i] = wp.mat33(g00, g01, g02, g01, g11, g12, g02, g12, g22)
    ext = r_para + 0.0004
    extents_m[i] = wp.vec3(ext, ext, ext)
    amps[i] = 1.0 / wp.max(1.0, 0.030 * float(nb_count))


@wp.kernel
def splat_anisotropic_field(
    centres_m: wp.array(dtype=wp.vec3),
    extents_m: wp.array(dtype=wp.vec3),
    inv_G: wp.array(dtype=wp.mat33),
    amps: wp.array(dtype=float),
    field_1d: wp.array(dtype=float),
    lo_m: wp.vec3,
    cell_m: wp.vec3,
    nx: int,
    ny: int,
    nz: int,
):
    i = wp.tid()
    amp = amps[i]
    c = centres_m[i]
    ext = extents_m[i]
    G = inv_G[i]

    ix0 = wp.max(1, int(wp.floor((c[0] - ext[0] - lo_m[0]) / cell_m[0])))
    ix1 = wp.min(nx - 2, int(wp.ceil((c[0] + ext[0] - lo_m[0]) / cell_m[0])))
    iy0 = wp.max(1, int(wp.floor((c[1] - ext[1] - lo_m[1]) / cell_m[1])))
    iy1 = wp.min(ny - 2, int(wp.ceil((c[1] + ext[1] - lo_m[1]) / cell_m[1])))
    iz0 = wp.max(1, int(wp.floor((c[2] - ext[2] - lo_m[2]) / cell_m[2])))
    iz1 = wp.min(nz - 2, int(wp.ceil((c[2] + ext[2] - lo_m[2]) / cell_m[2])))
    for ix in range(ix0, ix1 + 1):
        px = lo_m[0] + float(ix) * cell_m[0] - c[0]
        for iy in range(iy0, iy1 + 1):
            py = lo_m[1] + float(iy) * cell_m[1] - c[1]
            base_xy = (ix * ny + iy) * nz
            splat_z(
                iz0, iz1, lo_m, cell_m, c, px, py, G, field_1d, base_xy, amp
            )


@wp.func
def splat_z(
    iz0: int,
    iz1: int,
    lo_m: wp.vec3,
    cell_m: wp.vec3,
    c: wp.vec3,
    px: float,
    py: float,
    G: wp.mat33,
    field_1d: wp.array(dtype=float),
    base_xy: int,
    amp: float,
):
    for iz in range(iz0, iz1 + 1):
        pz = lo_m[2] + float(iz) * cell_m[2] - c[2]
        q = G * wp.vec3(px, py, pz)
        wt = wp.max(0.0, 1.0 - wp.dot(q, q))
        wp.atomic_add(field_1d, base_xy + iz, amp * wt * wt * wt)


@wp.kernel
def exclude_solid_vessel_walls(
    field_1d: wp.array(dtype=float),
    lo_m: wp.vec3,
    cell_m: wp.vec3,
    ket_tf_m: wp.transform,
    mug_pos_m: wp.vec3,
    ny: int,
    nz: int,
):
    idx = wp.tid()
    val = field_1d[idx]
    if val <= 0.0:
        return

    ix = idx // (ny * nz)
    rem = idx - ix * (ny * nz)
    iy = rem // nz
    iz = rem - iy * nz

    w_m = wp.vec3(
        lo_m[0] + float(ix) * cell_m[0],
        lo_m[1] + float(iy) * cell_m[1],
        lo_m[2] + float(iz) * cell_m[2],
    )

    pk = wp.transform_point(wp.transform_inverse(ket_tf_m), w_m) * 100.0
    qm = (w_m - mug_pos_m) * 100.0
    if solid(pk, False) or solid(qm, True):
        field_1d[idx] = 0.0
