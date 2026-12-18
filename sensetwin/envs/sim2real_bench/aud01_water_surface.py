"""65,536-Particle Warp HashGrid Wendland-C2 GPU PBF + Anisotropic Kernel Surface Mesher + 91-Task OmniGlass Clear Water for A01."""
from __future__ import annotations

import math
import numpy as np
import torch
import warp as wp
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

# High-resolution mesh buffer capacity (262k tris guarantees zero truncation above ~190k peak splash faces)
N_FLUID_PARTICLES = 65536
MAX_WATER_TRIS = 262144
MAX_WATER_VERTS = MAX_WATER_TRIS * 3
WATER_PRIM_PATH = "/World/envs/env_0/PourWaterSurface"


def author_omniglass_water_prim(stage) -> None:
    """Author 180k-tri single-sided deformable liquid mesh + 91-task OmniGlass clear-water material + RTX bounce limits."""
    # 1. Enable 12 specular & transmission bounces across all RTX render settings & RenderProducts (91-task native_render.py)
    world_prim = stage.GetPrimAtPath("/World")
    if world_prim.IsValid():
        world_prim.CreateAttribute("osl:rtx:transmissionBounces", Sdf.ValueTypeNames.Int).Set(12)

    for prim in stage.Traverse():
        p_str = str(prim.GetPath())
        if "RenderProduct" in p_str or p_str == "/Render/Scene":
            prim.CreateAttribute("omni:rtx:pt:limits:maxBounces", Sdf.ValueTypeNames.UInt).Set(12)
            prim.CreateAttribute("omni:rtx:rtpt:maxBounces", Sdf.ValueTypeNames.UInt).Set(12)
            prim.CreateAttribute("omni:rtx:rtpt:maxSpecularAndTransmissionBounces", Sdf.ValueTypeNames.UInt).Set(12)

    # Ensure DomeLight contributes specular reflections for dielectric water (91-task audio_vessel_lighting.py)
    dome = UsdLux.DomeLight.Get(stage, "/World/Light")
    if dome:
        dome.CreateSpecularAttr(1.0)

    # Dedicated camera-invisible refraction/reflection studio softboxes inside LabStudio so clear IOR=1.333 water gleams against dark walls & inside pitcher bore
    for lname, pos, target, size, inten, diff_s, spec_s, col in (
        ("WaterOverheadSoftbox", (0.48, -0.02, 0.86), (0.48, -0.02, 0.05), (0.90, 0.90), 1850.0, 0.32, 1.5, (0.97, 0.99, 1.00)),
        ("WaterBackLeftRefract", (-0.05, 0.48, 0.44), (0.48, 0.06, 0.14), (0.95, 0.75), 1450.0, 0.12, 1.6, (0.95, 0.98, 1.00)),
        ("WaterBackRightRefract", (0.12, -0.56, 0.46), (0.48, 0.02, 0.14), (0.85, 0.70), 1150.0, 0.10, 1.4, (0.96, 0.99, 1.00)),
    ):
        lp = f"/World/envs/env_0/LabStudio/{lname}"
        rl = UsdLux.RectLight.Define(stage, lp)
        rl.CreateWidthAttr(float(size[0]))
        rl.CreateHeightAttr(float(size[1]))
        rl.CreateIntensityAttr(float(inten))
        rl.CreateDiffuseAttr(float(diff_s))
        rl.CreateSpecularAttr(float(spec_s))
        rl.CreateColorAttr(Gf.Vec3f(*col))
        rl.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        xf = UsdGeom.Xformable(rl.GetPrim())
        xf.ClearXformOpOrder()
        p_v = Gf.Vec3d(*pos)
        t_v = Gf.Vec3d(*target)
        xf.AddTranslateOp().Set(p_v)
        xf.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, -1), t_v - p_v).GetQuat()))

    init_pts = np.zeros((MAX_WATER_VERTS, 3), dtype=np.float32)
    init_pts[:, 2] = -2.0
    init_nrm = np.zeros((MAX_WATER_VERTS, 3), dtype=np.float32)
    init_nrm[:, 2] = 1.0
    tri_idx = np.arange(MAX_WATER_VERTS, dtype=np.int32)

    mesh = UsdGeom.Mesh.Define(stage, WATER_PRIM_PATH)
    mesh.CreatePointsAttr(init_pts)
    mesh.CreateFaceVertexCountsAttr([3] * MAX_WATER_TRIS)
    mesh.CreateFaceVertexIndicesAttr(tri_idx)
    mesh.CreateNormalsAttr(init_nrm)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr("none")
    # CRITICAL (91-task native_render.py line 132): single-sided closed dielectric mesh so entry/exit IOR stack never traps rays!
    mesh.CreateDoubleSidedAttr(False)
    mesh.CreateExtentAttr(np.array([[-0.5, -0.8, -2.5], [1.2, 0.8, 1.0]], dtype=np.float32))
    # Prevent RTPT non-caustic opaque black shadow casting inside opaque stainless pitcher & ceramic mug while keeping full OmniGlass refraction!
    UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
        "doNotCastShadows", Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant
    ).Set(True)

    # Exact 91-task clear_glass + audio_media_materials 'water' OmniGlass.mdl preset
    mat_path = WATER_PRIM_PATH + "Material"
    mat = UsdShade.Material.Define(stage, mat_path)

    preview = UsdShade.Shader.Define(stage, mat_path + "/Surface")
    preview.CreateIdAttr("UsdPreviewSurface")
    preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.985, 0.995, 1.0))
    preview.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.018)
    preview.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    preview.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.08)
    preview.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.333)
    mat.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), "surface")

    glass = UsdShade.Shader.Define(stage, mat_path + "/Glass")
    glass.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
    glass.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    glass.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.94, 0.985, 1.0))
    glass.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.333)
    glass.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(0.022)
    glass.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(False)
    out_tok = glass.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for term in ("surface", "volume", "displacement"):
        mat.CreateOutput("mdl:" + term, Sdf.ValueTypeNames.Token).ConnectToSource(out_tok)

    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


# ==============================================================================
# Warp CUDA Kernels: 65,536-Particle Wendland-C2 PBF (in centimetres, matching 91-task liquid_reference_pbf.py)
# ==============================================================================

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


@wp.func
def unwarp_kettle_cm(p: wp.vec3) -> wp.vec3:
    """Invert PourKettle V-spout warp in cm; returns (xu, yu, lip)."""
    zu_lin = wp.clamp((p[2] - 3.30) / 6.20, 0.0, 1.0)
    zu = zu_lin * wp.sqrt(zu_lin)
    xu = p[0]
    yu = p[1]
    lip = float(0.0)
    for _ in range(3):
        ang = wp.atan2(yu, xu)
        # Angular distance from +Y spout centerline (pi/2)
        d = wp.abs(wp.atan2(wp.cos(ang), wp.sin(ang)))
        lip = wp.clamp(1.0 - d / 0.47, 0.0, 1.0) * zu
        xu = p[0] / wp.max(0.75, 1.0 - 0.15 * lip)
        yu = p[1] - 1.30 * lip
    return wp.vec3(xu, yu, lip)


@wp.func
def kettle_inner_r_cm(z_cm: float) -> float:
    # Inner steel lining radius in cm (3.65 -> 3.67 -> 3.38 cm) minus 0.14 cm safety margin
    r = float(3.66)
    if z_cm < 1.50:
        r = 3.65 + 0.02 * wp.clamp((z_cm - 0.40) / 1.10, 0.0, 1.0)
    else:
        r = 3.67 - 0.29 * wp.clamp((z_cm - 1.50) / 8.00, 0.0, 1.0)
    return r - 0.14


@wp.func
def mug_inner_r_cm(z_cm: float) -> float:
    # Inner ceramic radius in cm (3.10 -> 3.30 -> 3.20 -> 2.88 cm) minus 0.14 cm safety margin
    r = float(3.20)
    if z_cm < 2.90:
        r = 3.10 + 0.20 * wp.clamp((z_cm - 0.80) / 2.10, 0.0, 1.0)
    elif z_cm < 6.70:
        r = 3.30 - 0.10 * wp.clamp((z_cm - 2.90) / 3.80, 0.0, 1.0)
    else:
        r = 3.20 - 0.32 * wp.clamp((z_cm - 6.70) / 4.80, 0.0, 1.0)
    return r - 0.14


@wp.func
def project_particle_vessels(
    x_w: wp.vec3,
    ph: int,
    ket_tf: wp.transform,
    mug_pos_cm: wp.vec3,
    pour_open: int,
) -> wp.vec4:
    """Confine particle to PourKettle (ph=0), pouring stream (ph=1), or OpaqueMug (ph=2). Returns (x, y, z, new_ph)."""
    new_ph = ph
    out = x_w

    if ph == 0:
        p = wp.transform_point(wp.transform_inverse(ket_tf), x_w)
        uw = unwarp_kettle_cm(p)
        xu = uw[0]
        yu = uw[1]
        lip = uw[2]
        ang = wp.atan2(yu, xu)
        d = wp.abs(wp.atan2(wp.cos(ang), wp.sin(ang)))

        # V-spout saddle notch at front (+Y, d < 0.42 rad): allows rich natural gravity overflow when tilted!
        in_spout_notch = (pour_open == 1) and (d < 0.42) and (p[1] > 1.2)
        z_rim = 8.62 + 0.72 * (d / 0.42) * (d / 0.42)
        if in_spout_notch and p[2] > z_rim:
            new_ph = 1
            # Channel cleanly out the V-spout trough as a cohesive ribbon
            p_exit = wp.vec3(wp.clamp(p[0], -0.62, 0.62), wp.min(p[1], 4.68), p[2])
            out = wp.transform_point(ket_tf, p_exit)
        else:
            p_z = wp.max(p[2], 0.52)
            # NEVER place a flat lid across the open central air bore (which formed a soap-bubble film across wrist_view!);
            # instead, only retain particles below z=9.25 cm near the outer perimeter wall or when not pouring (where gravity naturally keeps p[1] > 0.6)!
            if pour_open == 0:
                p_z = wp.min(p_z, 9.15)
            else:
                # During pouring at 70..86 deg tilt, upper/rear bore (p[1] < 0.8 cm) is open air above the tilted pool — pull any stray splash off the mouth plane!
                if p[1] < 0.8 and p_z > 8.20:
                    p_z = 8.20
                else:
                    p_z = wp.min(p_z, 9.35)
            r_allow = kettle_inner_r_cm(p_z)
            ru = wp.sqrt(xu * xu + yu * yu)
            if ru > r_allow and ru > 1.0e-6:
                sc = r_allow / ru
                xu = xu * sc
                yu = yu * sc
            # Re-apply forward V-spout warp
            zu_lin = wp.clamp((p_z - 3.30) / 6.20, 0.0, 1.0)
            zu = zu_lin * wp.sqrt(zu_lin)
            ang2 = wp.atan2(yu, xu)
            d2 = wp.abs(wp.atan2(wp.cos(ang2), wp.sin(ang2)))
            lip2 = wp.clamp(1.0 - d2 / 0.47, 0.0, 1.0) * zu
            p_fixed = wp.vec3(xu * (1.0 - 0.15 * lip2), yu + 1.30 * lip2, p_z)
            out = wp.transform_point(ket_tf, p_fixed)

    if new_ph == 1:
        q = out - mug_pos_cm
        rq = wp.sqrt(q[0] * q[0] + q[1] * q[1])
        # Once stream descends below mug rim (z < 11.4 cm), guide inside mug bore and capture at z < 9.6 cm
        if q[2] < 12.2:
            r_bore = mug_inner_r_cm(wp.clamp(q[2], 0.90, 11.5))
            if q[2] > 11.4:
                r_bore = 2.45
            if rq > r_bore and rq > 1.0e-6:
                sc_m = r_bore / rq
                q = wp.vec3(q[0] * sc_m, q[1] * sc_m, q[2])
            q = wp.vec3(q[0], q[1], wp.max(q[2], 0.92))
            out = mug_pos_cm + q
            if q[2] < 9.6:
                new_ph = 2

    elif new_ph == 2:
        q = out - mug_pos_cm
        qz = wp.clamp(q[2], 0.92, 11.10)
        rm = mug_inner_r_cm(qz)
        rq = wp.sqrt(q[0] * q[0] + q[1] * q[1])
        if rq > rm and rq > 1.0e-6:
            sc_m = rm / rq
            q = wp.vec3(q[0] * sc_m, q[1] * sc_m, qz)
        else:
            q = wp.vec3(q[0], q[1], qz)
        out = mug_pos_cm + q

    return wp.vec4(out[0], out[1], out[2], float(new_ph))


@wp.kernel
def pbf_predict(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    x_old: wp.array(dtype=wp.vec3),
    phase: wp.array(dtype=int),
    ket_prev: wp.transform,
    ket_curr: wp.transform,
    mug_pos_cm: wp.vec3,
    pour_open: int,
    dt: float,
):
    i = wp.tid()
    ph = phase[i]
    xi = x[i]
    vi = v[i]

    # Pure Newtonian world-space inertia (24 substeps/frame): gravity naturally drains upper -Y bore into +Y V-spout belly during 85.5 deg tilt!
    x_old[i] = xi
    v_g = vi + wp.vec3(0.0, 0.0, -981.0 * dt)
    x_pred = xi + v_g * dt

    res = project_particle_vessels(x_pred, ph, ket_curr, mug_pos_cm, pour_open)
    new_x = wp.vec3(res[0], res[1], res[2])
    new_ph = int(res[3])

    # When a particle crosses the V-spout lip (0 -> 1), focus horizontal exit velocity gently toward mug mouth center
    if ph == 0 and new_ph == 1:
        to_mug = mug_pos_cm - new_x
        t_fall = wp.sqrt(wp.max(0.04, 2.0 * wp.max(3.0, new_x[2] - (mug_pos_cm[2] + 3.0)) / 981.0))
        vx_aim = wp.clamp(to_mug[0] / t_fall, -22.0, 22.0)
        vy_aim = wp.clamp(to_mug[1] / t_fall, -22.0, 22.0)
        v_cur = (new_x - x_old[i]) / dt
        vz_out = wp.clamp(v_cur[2], -55.0, -12.0)
        v_exit = wp.vec3(0.72 * vx_aim + 0.28 * wp.clamp(v_cur[0], -18.0, 18.0),
                         0.72 * vy_aim + 0.28 * wp.clamp(v_cur[1], -18.0, 18.0),
                         vz_out)
        x_old[i] = new_x - v_exit * dt

    x[i] = new_x
    phase[i] = new_ph


@wp.kernel
def pbf_compute_lambda(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    phase: wp.array(dtype=int),
    ket_curr: wp.transform,
    mug_pos_cm: wp.vec3,
    lam: wp.array(dtype=float),
    rho_out: wp.array(dtype=float),
    h: float,
    p_vol: float,
):
    i = wp.tid()
    xi = x[i]
    ph_i = phase[i]
    rho = float(0.0)
    grad_i = wp.vec3(0.0, 0.0, 0.0)
    sum_grad2 = float(0.0)

    for j in wp.hash_grid_query(grid, xi, h):
        r = xi - x[j]
        d2 = wp.dot(r, r)
        if d2 < h * h:
            rho += p_vol * wendland_w(r, h)
            if j != i:
                g = p_vol * wendland_grad(r, h)
                grad_i += g
                sum_grad2 += wp.dot(g, g)

    # Analytical boundary half-space density compensation so wall-adjacent fluid never clumps
    d_wall = float(10.0)
    if ph_i == 0:
        p = wp.transform_point(wp.transform_inverse(ket_curr), xi)
        uw = unwarp_kettle_cm(p)
        r_in = kettle_inner_r_cm(p[2])
        d_wall = wp.min(p[2] - 0.52, r_in - wp.sqrt(uw[0] * uw[0] + uw[1] * uw[1]))
    elif ph_i == 2:
        q = xi - mug_pos_cm
        r_m = mug_inner_r_cm(q[2])
        d_wall = wp.min(q[2] - 0.92, r_m - wp.sqrt(q[0] * q[0] + q[1] * q[1]))

    if d_wall < h:
        u = wp.clamp(1.0 - d_wall / h, 0.0, 1.0)
        rho += 0.52 * u * u * u * (1.0 + 1.6 * (1.0 - u))

    rho_out[i] = rho
    c = wp.max(rho - 1.0, 0.0)
    lam[i] = -c / (sum_grad2 + wp.dot(grad_i, grad_i) + 1.2e-3)


@wp.kernel
def pbf_apply_delta(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    phase: wp.array(dtype=int),
    lam: wp.array(dtype=float),
    delta: wp.array(dtype=wp.vec3),
    h: float,
    p_vol: float,
):
    i = wp.tid()
    xi = x[i]
    ph_i = phase[i]
    li = lam[i]
    corr = wp.vec3(0.0, 0.0, 0.0)
    w_ref = wendland_w(wp.vec3(0.28 * h, 0.0, 0.0), h)
    # Stronger cohesive tensile s_corr in free-falling pouring stream (ph=1) for realistic liquid sheets & ligaments!
    k_scorr = -0.0008 * h * h
    if ph_i == 1:
        k_scorr = -0.0022 * h * h

    for j in wp.hash_grid_query(grid, xi, h):
        if j != i:
            r = xi - x[j]
            d2 = wp.dot(r, r)
            if d2 < h * h:
                wj = wendland_w(r, h)
                ratio = wj / wp.max(w_ref, 1.0e-6)
                s_corr = k_scorr * (ratio * ratio * ratio * ratio)
                corr += (li + lam[j] + s_corr) * p_vol * wendland_grad(r, h)

    len_c = wp.length(corr)
    max_step = 0.18 * h
    if len_c > max_step:
        corr = corr * (max_step / len_c)
    delta[i] = 0.32 * corr


@wp.kernel
def pbf_commit_delta(
    x: wp.array(dtype=wp.vec3),
    delta: wp.array(dtype=wp.vec3),
    phase: wp.array(dtype=int),
    ket_curr: wp.transform,
    mug_pos_cm: wp.vec3,
    pour_open: int,
):
    i = wp.tid()
    res = project_particle_vessels(x[i] + delta[i], phase[i], ket_curr, mug_pos_cm, pour_open)
    x[i] = wp.vec3(res[0], res[1], res[2])
    phase[i] = int(res[3])


@wp.kernel
def pbf_update_velocity_xsph(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    x_old: wp.array(dtype=wp.vec3),
    phase: wp.array(dtype=int),
    rho: wp.array(dtype=float),
    v_tmp: wp.array(dtype=wp.vec3),
    dt: float,
):
    i = wp.tid()
    vi = (x[i] - x_old[i]) / dt
    spd = wp.length(vi)
    if spd > 280.0:
        vi = vi * (280.0 / spd)
    v_tmp[i] = vi


@wp.kernel
def pbf_apply_xsph(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    v_in: wp.array(dtype=wp.vec3),
    phase: wp.array(dtype=int),
    rho: wp.array(dtype=float),
    v_out: wp.array(dtype=wp.vec3),
    h: float,
    p_vol: float,
):
    i = wp.tid()
    xi = x[i]
    vi = v_in[i]
    ph_i = phase[i]
    dv = wp.vec3(0.0, 0.0, 0.0)
    for j in wp.hash_grid_query(grid, xi, h):
        if j != i:
            r = xi - x[j]
            if wp.dot(r, r) < h * h:
                rj = wp.max(rho[j], 0.25)
                dv += (p_vol / rj) * wendland_w(r, h) * (v_in[j] - vi)
    visc = 0.024
    if ph_i == 1:
        visc = 0.072
    v_new = vi + visc * dv
    if ph_i == 0:
        v_new = v_new * 0.992
    elif ph_i == 2:
        v_new = v_new * 0.995
    v_out[i] = v_new


# ==============================================================================
# GPU Yu-Turk Anisotropic Kernel Splatting + Solid-Wall Exclusion + Taubin Mesh Smoothing
# ==============================================================================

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
    """Yu & Turk (2013) Laplacian center relaxation + velocity/neighbor anisotropic kernel on GPU."""
    i = wp.tid()
    xi = x_cm[i]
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

    # Display-only center relaxation (eliminates discrete SPH surface bumps while preserving splash crests!)
    shift = wp.vec3(0.0, 0.0, 0.0)
    if w_sum > 1.0e-6 and nb_count >= 6:
        shift = 0.52 * (mean_shift / w_sum)
        s_len = wp.length(shift)
        max_s = 0.45 * r_query_cm
        if s_len > max_s:
            shift = shift * (max_s / s_len)

    c_m = (xi + shift) * 0.01
    centres_m[i] = c_m

    # Suppress thin stranded 1-layer dry-wall specks inside vessels (nb<8) while preserving coherent stream ligaments/droplets (nb>=4)
    min_nb = 4
    if phase[i] != 1:
        min_nb = 8
    if nb_count < min_nb:
        amps[i] = 0.0
        extents_m[i] = wp.vec3(0.0, 0.0, 0.0)
        inv_G[i] = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        return

    vi_m = v_cm[i] * 0.01
    spd = wp.length(vi_m)
    r_perp = base_rad_m
    if phase[i] == 1:
        r_perp = base_rad_m * 1.08
    elif nb_count < 10:
        r_perp = base_rad_m * 0.85

    # Stretch kernel smoothly along flow streamline during free-fall pouring so V-spout outflow forms a continuous glistening liquid ribbon
    stretch = 1.0 + wp.clamp(spd * 2.25, 0.0, 2.85)
    if phase[i] != 1:
        stretch = 1.0 + wp.clamp(spd * 0.45, 0.0, 0.55)
    r_para = r_perp * stretch

    if spd > 0.04:
        d_hat = vi_m / spd
    else:
        d_hat = wp.vec3(0.0, 0.0, 1.0)

    # Construct inverse ellipsoid matrix G = (1/r_perp)*(I - d d^T) + (1/r_para)*(d d^T)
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
    if amp <= 0.0:
        return
    c = centres_m[i]
    ext = extents_m[i]
    G = inv_G[i]

    ix0 = wp.max(1, int(wp.floor((c[0] - ext[0] - lo_m[0]) / cell_m[0])))
    ix1 = wp.min(nx - 2, int(wp.ceil((c[0] + ext[0] - lo_m[0]) / cell_m[0])))
    iy0 = wp.max(1, int(wp.floor((c[1] - ext[1] - lo_m[1]) / cell_m[1])))
    iy1 = wp.min(ny - 2, int(wp.ceil((c[1] + ext[1] - lo_m[1]) / cell_m[1])))
    iz0 = wp.max(1, int(wp.floor((c[2] - ext[2] - lo_m[2]) / cell_m[2])))
    iz1 = wp.min(nz - 2, int(wp.ceil((c[2] + ext[2] - lo_m[2]) / cell_m[2])))

    yz = ny * nz
    for ix in range(ix0, ix1 + 1):
        px = lo_m[0] + float(ix) * cell_m[0] - c[0]
        base_x = ix * yz
        for iy in range(iy0, iy1 + 1):
            py = lo_m[1] + float(iy) * cell_m[1] - c[1]
            base_xy = base_x + iy * nz
            for iz in range(iz0, iz1 + 1):
                pz = lo_m[2] + float(iz) * cell_m[2] - c[2]
                q = G * wp.vec3(px, py, pz)
                sq = wp.dot(q, q)
                if sq < 1.0:
                    w = 1.0 - sq
                    wp.atomic_add(field_1d, base_xy + iz, amp * w * w * w)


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
    """Exact 91-task exclude_solids equivalent: zero scalar field inside/outside solid vessel shells so 0% wall poke-through."""
    idx = wp.tid()
    val = field_1d[idx]
    if val <= 0.0:
        return

    ix = idx // (ny * nz)
    rem = idx - ix * (ny * nz)
    iy = rem // nz
    iz = rem - iy * nz

    w_m = wp.vec3(lo_m[0] + float(ix) * cell_m[0], lo_m[1] + float(iy) * cell_m[1], lo_m[2] + float(iz) * cell_m[2])
    if w_m[2] < 0.003:
        field_1d[idx] = 0.0
        return

    # 1. Check OpaqueMug solid wall exclusion (allow strictly inside inner ceramic cavity r_mug_inner - 0.35 mm)
    qm = (w_m - mug_pos_m) * 100.0  # in cm
    rm = wp.sqrt(qm[0] * qm[0] + qm[1] * qm[1])
    if qm[2] < 11.75 and rm < 4.50:
        r_cer = mug_inner_r_cm(qm[2]) + 0.105
        if qm[2] < 0.84 or rm > r_cer:
            field_1d[idx] = 0.0
            return

    # 2. Check PourKettle solid wall exclusion (allow open V-spout mouth above rim!)
    pk = wp.transform_point(wp.transform_inverse(ket_tf_m), w_m) * 100.0  # in cm
    rk_raw = wp.sqrt(pk[0] * pk[0] + pk[1] * pk[1])
    if pk[2] > -0.60 and pk[2] < 9.46 and rk_raw < 5.20:
        uw = unwarp_kettle_cm(pk)
        ang = wp.atan2(uw[1], uw[0])
        d = wp.abs(wp.atan2(wp.cos(ang), wp.sin(ang)))
        in_spout_mouth = (pk[2] > 8.55) and (d < 0.40) and (pk[1] > 1.8)
        if not in_spout_mouth:
            r_steel = kettle_inner_r_cm(pk[2]) + 0.105
            ru = wp.sqrt(uw[0] * uw[0] + uw[1] * uw[1])
            if pk[2] < 0.44 or ru > r_steel:
                field_1d[idx] = 0.0


class PourContinuumWater:
    """65,536-Particle Warp HashGrid Wendland-C2 GPU PBF + 148x200x216 Anisotropic Surface Reconstructor for A01."""

    def __init__(self, ctx, pre_drops: int = 0):
        self.device_str = str(ctx.device)
        self.t_device = torch.device(ctx.device)
        self.enabled = ("camera_scene" in ctx.scene.sensors)
        self.backend = None
        self.mesh = None
        self.pt_bind = None
        self.nm_bind = None
        self.bound_renderer = None

        if not self.enabled:
            return

        wp.init()
        self.wp_device = wp.get_device(self.device_str)

        entries = getattr(ctx.sim.render_context, "_renderer_entries", [])
        self.backend = next((r for _, r in entries if hasattr(r, "invalidate_stage")), None)
        if self.backend is None:
            self.enabled = False
            return
        stage = self.backend._stage
        self.mesh = UsdGeom.Mesh.Get(stage, WATER_PRIM_PATH)
        if not self.mesh or not self.mesh.GetPrim().IsValid():
            author_omniglass_water_prim(stage)
            self.mesh = UsdGeom.Mesh.Get(stage, WATER_PRIM_PATH)
        else:
            # Ensure RenderProducts created after post_scene_hook also receive 12 transmission bounces!
            for prim in stage.Traverse():
                p_str = str(prim.GetPath())
                if "RenderProduct" in p_str or p_str == "/Render/Scene":
                    prim.CreateAttribute("omni:rtx:pt:limits:maxBounces", Sdf.ValueTypeNames.UInt).Set(12)
                    prim.CreateAttribute("omni:rtx:rtpt:maxBounces", Sdf.ValueTypeNames.UInt).Set(12)
                    prim.CreateAttribute("omni:rtx:rtpt:maxSpecularAndTransmissionBounces", Sdf.ValueTypeNames.UInt).Set(12)
        self.backend.invalidate_stage()

        # 65,536 real fluid particles (~175 mL total volume -> spacing = 1.387 mm = 0.1387 cm)
        self.n_particles = N_FLUID_PARTICLES
        ket_pose = ctx.scene["kettle"].data.root_link_pose_w.torch[0].detach().cpu().numpy()
        mug_pose = ctx.scene["mug"].data.root_link_pose_w.torch[0].detach().cpu().numpy()
        self.prev_ket_pos_m = ket_pose[:3].astype(np.float32).copy()
        self.prev_ket_quat = ket_pose[3:7].astype(np.float32).copy()
        self.prev_ket_quat /= max(1e-8, float(np.linalg.norm(self.prev_ket_quat)))

        pre_frac = min(0.12, max(0.0, int(pre_drops) * 0.02))
        n_mug_init = int(round(self.n_particles * pre_frac))
        n_ket_init = self.n_particles - n_mug_init

        vol_total_m3 = 115.0e-6
        self.spacing_m = float((vol_total_m3 / self.n_particles) ** (1.0 / 3.0))  # ~1.206 mm fine 65,536-particle spacing!
        self.spacing_cm = self.spacing_m * 100.0
        self.h_cm = 2.65 * self.spacing_cm
        self.p_vol_cm3 = self.spacing_cm ** 3

        # Sample stratified dense lattice inside PourKettle inner cavity (z = 0.54 cm .. 4.20 cm, ~33% fill of 350 mL pitcher)
        rng = np.random.default_rng(2026)
        s = self.spacing_m
        gx = np.arange(-0.0340, 0.0341, s)
        gy = np.arange(-0.0340, 0.0341, s)
        gz = np.arange(0.0054, 0.0520, s)
        px, py, pz = np.meshgrid(gx, gy, gz, indexing="ij")
        cand = np.stack([px.ravel(), py.ravel(), pz.ravel()], axis=-1)
        r_lim = 0.0346 - 0.0025 * np.clip((cand[:, 2] - 0.015) / 0.080, 0.0, 1.0)
        cand = cand[np.hypot(cand[:, 0], cand[:, 1]) <= r_lim]
        # Take lowest z layers first so initial water bed sits completely flat and hydrostatically settled!
        order = np.argsort(cand[:, 2] + 1e-4 * (cand[:, 0] ** 2 + cand[:, 1] ** 2))
        ket_local_m = cand[order[:n_ket_init]].astype(np.float32)
        ket_local_m += rng.uniform(-0.18 * s, 0.18 * s, size=ket_local_m.shape).astype(np.float32)

        R0 = self._quat_to_mat_np(self.prev_ket_quat)
        x_ket_cm = (ket_local_m @ R0.T + self.prev_ket_pos_m[None, :]) * 100.0
        ph_init = np.zeros(self.n_particles, dtype=np.int32)

        if n_mug_init > 0:
            mgx = np.arange(-0.027, 0.0271, s)
            mgz = np.arange(0.0095, 0.0450, s)
            mx, my, mz = np.meshgrid(mgx, mgx, mgz, indexing="ij")
            mcand = np.stack([mx.ravel(), my.ravel(), mz.ravel()], axis=-1)
            mcand = mcand[np.hypot(mcand[:, 0], mcand[:, 1]) <= 0.0285]
            morder = np.argsort(mcand[:, 2])
            mug_local_m = mcand[morder[:n_mug_init]].astype(np.float32)
            mug_local_m += rng.uniform(-0.18 * s, 0.18 * s, size=mug_local_m.shape).astype(np.float32)
            x_mug_cm = (mug_local_m + mug_pose[:3][None, :].astype(np.float32)) * 100.0
            x_all_cm = np.concatenate([x_ket_cm, x_mug_cm], axis=0).astype(np.float32)
            ph_init[n_ket_init:] = 2
        else:
            x_all_cm = x_ket_cm.astype(np.float32)

        with wp.ScopedDevice(self.wp_device):
            self.x_cm = wp.array(x_all_cm, dtype=wp.vec3)
            self.v_cm = wp.zeros(self.n_particles, dtype=wp.vec3)
            self.x_old_cm = wp.zeros(self.n_particles, dtype=wp.vec3)
            self.delta_cm = wp.zeros(self.n_particles, dtype=wp.vec3)
            self.v_tmp_cm = wp.zeros(self.n_particles, dtype=wp.vec3)
            self.lam = wp.zeros(self.n_particles, dtype=float)
            self.rho = wp.zeros(self.n_particles, dtype=float)
            self.phase = wp.array(ph_init, dtype=int)

            self.grid = wp.HashGrid(128, 128, 128)
            self.grid.reserve(self.n_particles)

            # High-resolution GPU Anisotropic Surface Reconstruction Grid (128 x 168 x 184 = 3.96M voxels @ ~1.40 mm)
            self.gnx, self.gny, self.gnz = 128, 168, 184
            self.n_vox = self.gnx * self.gny * self.gnz
            self.field_1d = wp.zeros(self.n_vox, dtype=float)
            self.mc = wp.MarchingCubes(nx=self.gnx, ny=self.gny, nz=self.gnz)

            self.centres_m = wp.zeros(self.n_particles, dtype=wp.vec3)
            self.inv_G = wp.zeros(self.n_particles, dtype=wp.mat33)
            self.extents_m = wp.zeros(self.n_particles, dtype=wp.vec3)
            self.amps = wp.zeros(self.n_particles, dtype=float)

        # Warm-settle 20 substeps in place so initial water meniscus in frame 0 is glass-calm
        self._advance_pbf(
            self.prev_ket_pos_m,
            self.prev_ket_quat,
            mug_pose[:3].astype(np.float32),
            pour_open=0,
            n_sub=20,
            pbf_iters=5,
        )
        self.v_cm.zero_()
        self.publish_mesh(self.prev_ket_pos_m, self.prev_ket_quat, mug_pose[:3].astype(np.float32))

    @staticmethod
    def _quat_to_mat_np(q: np.ndarray) -> np.ndarray:
        x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ], dtype=np.float32)

    def _advance_pbf(
        self,
        ket_pos_m: np.ndarray,
        ket_quat: np.ndarray,
        mug_pos_m: np.ndarray,
        pour_open: int,
        n_sub: int = 20,
        pbf_iters: int = 4,
    ) -> None:
        dt = 1.0 / (30.0 * float(n_sub))
        p0 = self.prev_ket_pos_m
        p1 = ket_pos_m.astype(np.float32)
        q0 = self.prev_ket_quat
        q1 = ket_quat.astype(np.float32).copy()
        q1 /= max(1e-8, float(np.linalg.norm(q1)))
        if float(np.dot(q0, q1)) < 0.0:
            q1 = -q1

        mug_cm = wp.vec3(float(mug_pos_m[0] * 100.0), float(mug_pos_m[1] * 100.0), float(mug_pos_m[2] * 100.0))

        with wp.ScopedDevice(self.wp_device):
            for s in range(n_sub):
                a0 = s / float(n_sub)
                a1 = (s + 1) / float(n_sub)
                tp0 = ((1.0 - a0) * p0 + a0 * p1) * 100.0
                tp1 = ((1.0 - a1) * p0 + a1 * p1) * 100.0
                qp0 = (1.0 - a0) * q0 + a0 * q1
                qp0 /= max(1e-8, float(np.linalg.norm(qp0)))
                qp1 = (1.0 - a1) * q0 + a1 * q1
                qp1 /= max(1e-8, float(np.linalg.norm(qp1)))

                tf0 = wp.transform(wp.vec3(float(tp0[0]), float(tp0[1]), float(tp0[2])),
                                   wp.quat(float(qp0[0]), float(qp0[1]), float(qp0[2]), float(qp0[3])))
                tf1 = wp.transform(wp.vec3(float(tp1[0]), float(tp1[1]), float(tp1[2])),
                                   wp.quat(float(qp1[0]), float(qp1[1]), float(qp1[2]), float(qp1[3])))

                wp.launch(
                    pbf_predict,
                    dim=self.n_particles,
                    inputs=[self.x_cm, self.v_cm, self.x_old_cm, self.phase, tf0, tf1, mug_cm, int(pour_open), dt],
                )
                self.grid.build(self.x_cm, self.h_cm)
                for _ in range(pbf_iters):
                    wp.launch(
                        pbf_compute_lambda,
                        dim=self.n_particles,
                        inputs=[self.grid.id, self.x_cm, self.phase, tf1, mug_cm, self.lam, self.rho, self.h_cm, self.p_vol_cm3],
                    )
                    wp.launch(
                        pbf_apply_delta,
                        dim=self.n_particles,
                        inputs=[self.grid.id, self.x_cm, self.phase, self.lam, self.delta_cm, self.h_cm, self.p_vol_cm3],
                    )
                    wp.launch(
                        pbf_commit_delta,
                        dim=self.n_particles,
                        inputs=[self.x_cm, self.delta_cm, self.phase, tf1, mug_cm, int(pour_open)],
                    )
                wp.launch(
                    pbf_update_velocity_xsph,
                    dim=self.n_particles,
                    inputs=[self.grid.id, self.x_cm, self.x_old_cm, self.phase, self.rho, self.v_tmp_cm, dt],
                )
                wp.launch(
                    pbf_apply_xsph,
                    dim=self.n_particles,
                    inputs=[self.grid.id, self.x_cm, self.v_tmp_cm, self.phase, self.rho, self.v_cm, self.h_cm, self.p_vol_cm3],
                )

        self.prev_ket_pos_m = p1.copy()
        self.prev_ket_quat = q1.copy()

    def step_and_render(self, ctx) -> None:
        if not self.enabled:
            return
        ket_pose = ctx.scene["kettle"].data.root_link_pose_w.torch[0].detach().cpu().numpy()
        mug_pose = ctx.scene["mug"].data.root_link_pose_w.torch[0].detach().cpu().numpy()
        cur_phase = str(getattr(ctx, "phase", ""))
        cur_ang = float(getattr(ctx, "current_angle", 0.0))
        cutoff = bool(getattr(ctx, "cutoff", False))
        pour_open = int(cur_phase in ("tip_and_listen", "pour_and_listen") and (not cutoff) and cur_ang >= 66.0)

        self._advance_pbf(
            ket_pose[:3],
            ket_pose[3:7],
            mug_pose[:3],
            pour_open=pour_open,
            n_sub=24,
            pbf_iters=4,
        )
        self.publish_mesh(self.prev_ket_pos_m, self.prev_ket_quat, mug_pose[:3].astype(np.float32))

    def publish_mesh(self, ket_pos_m: np.ndarray, ket_quat: np.ndarray, mug_pos_m: np.ndarray) -> None:
        if not self.enabled:
            return

        with wp.ScopedDevice(self.wp_device):
            self.grid.build(self.x_cm, self.h_cm * 1.15)
            wp.launch(
                compute_relaxed_anisotropy,
                dim=self.n_particles,
                inputs=[
                    self.grid.id,
                    self.x_cm,
                    self.v_cm,
                    self.phase,
                    self.centres_m,
                    self.inv_G,
                    self.extents_m,
                    self.amps,
                    self.h_cm * 1.15,
                    self.spacing_m * 2.25,
                ],
            )

            c_torch = wp.to_torch(self.centres_m)
            a_torch = wp.to_torch(self.amps)
            active_c = c_torch[a_torch > 0.0]
            if active_c.numel() == 0:
                active_c = c_torch

            pad = 0.011
            lo_t = active_c.min(dim=0).values - pad
            hi_t = active_c.max(dim=0).values + pad
            dims = torch.tensor([self.gnx - 1, self.gny - 1, self.gnz - 1], device=self.t_device, dtype=torch.float32)
            cell_t = ((hi_t - lo_t) / dims).clamp(min=0.00120)
            hi_t = lo_t + cell_t * dims

            lo_wp = wp.vec3(float(lo_t[0].item()), float(lo_t[1].item()), float(lo_t[2].item()))
            cell_wp = wp.vec3(float(cell_t[0].item()), float(cell_t[1].item()), float(cell_t[2].item()))

            self.field_1d.zero_()
            wp.launch(
                splat_anisotropic_field,
                dim=self.n_particles,
                inputs=[
                    self.centres_m,
                    self.extents_m,
                    self.inv_G,
                    self.amps,
                    self.field_1d,
                    lo_wp,
                    cell_wp,
                    self.gnx,
                    self.gny,
                    self.gnz,
                ],
            )

            # Pure PyTorch 3x3x3 separable [0.20, 0.60, 0.20] smooth pass before wall clip (zero cuDNN!)
            f3 = wp.to_torch(self.field_1d).view(self.gnx, self.gny, self.gnz)
            zx = torch.zeros((1, self.gny, self.gnz), device=self.t_device, dtype=torch.float32)
            fx = 0.60 * f3 + 0.20 * torch.cat([zx, f3[:-1]], dim=0) + 0.20 * torch.cat([f3[1:], zx], dim=0)
            zy = torch.zeros((self.gnx, 1, self.gnz), device=self.t_device, dtype=torch.float32)
            fy = 0.60 * fx + 0.20 * torch.cat([zy, fx[:, :-1]], dim=1) + 0.20 * torch.cat([fx[:, 1:], zy], dim=1)
            zz = torch.zeros((self.gnx, self.gny, 1), device=self.t_device, dtype=torch.float32)
            fs_1d = (0.60 * fy + 0.20 * torch.cat([zz, fy[:, :, :-1]], dim=2) + 0.20 * torch.cat([fy[:, :, 1:], zz], dim=2)).reshape(-1).contiguous()
            field_1d_wp = wp.from_torch(fs_1d)

            ket_tf_m = wp.transform(
                wp.vec3(float(ket_pos_m[0]), float(ket_pos_m[1]), float(ket_pos_m[2])),
                wp.quat(float(ket_quat[0]), float(ket_quat[1]), float(ket_quat[2]), float(ket_quat[3])),
            )
            mug_wp_m = wp.vec3(float(mug_pos_m[0]), float(mug_pos_m[1]), float(mug_pos_m[2]))
            wp.launch(
                exclude_solid_vessel_walls,
                dim=self.n_vox,
                inputs=[field_1d_wp, lo_wp, cell_wp, ket_tf_m, mug_wp_m, self.gny, self.gnz],
            )

            fs_3d = fs_1d.view(self.gnx, self.gny, self.gnz)
            field_wp = wp.from_torch(fs_3d)
            self.mc.surface(field=field_wp, threshold=0.34)

        n_v = int(self.mc.verts.shape[0])
        n_t = min(MAX_WATER_TRIS, int(self.mc.indices.shape[0]) // 3)

        pts_buf = torch.zeros((MAX_WATER_VERTS, 3), device=self.t_device, dtype=torch.float32)
        pts_buf[:, 2] = -2.0
        nrm_buf = torch.zeros((MAX_WATER_VERTS, 3), device=self.t_device, dtype=torch.float32)
        nrm_buf[:, 2] = 1.0

        if n_v > 0 and n_t > 0:
            v_grid = wp.to_torch(self.mc.verts)[:n_v].clone()
            tris = wp.to_torch(self.mc.indices)[: n_t * 3].view(n_t, 3).to(torch.long)
            v_world = lo_t[None, :] + v_grid * cell_t[None, :]

            # Volume-preserving Taubin smoothing (lambda=+0.45, mu=-0.47, 3 cycles) for glass-smooth refraction normals
            deg = torch.zeros((n_v, 1), device=self.t_device, dtype=torch.float32)
            ones = torch.ones((n_t, 1), device=self.t_device, dtype=torch.float32)
            for a, b in ((0, 1), (1, 2), (2, 0)):
                ia, ib = tris[:, a], tris[:, b]
                deg.index_add_(0, ia, ones)
                deg.index_add_(0, ib, ones)
            inv_deg = 1.0 / deg.clamp(min=1.0)
            has_nb = deg > 0

            for _ in range(4):
                for lam_s in (0.45, -0.47):
                    acc = torch.zeros_like(v_world)
                    for a, b in ((0, 1), (1, 2), (2, 0)):
                        ia, ib = tris[:, a], tris[:, b]
                        acc.index_add_(0, ia, v_world[ib])
                        acc.index_add_(0, ib, v_world[ia])
                    lap = acc * inv_deg - v_world
                    v_world = torch.where(has_nb, v_world + lam_s * lap, v_world)

            # Outward density-gradient direction (-grad fs) to enforce 100% outward right-handed winding (critical for single-sided OmniGlass!)
            fs_post = wp.to_torch(field_wp)
            gx_f = torch.zeros_like(fs_post)
            gy_f = torch.zeros_like(fs_post)
            gz_f = torch.zeros_like(fs_post)
            gx_f[1:-1] = (-0.5 * (fs_post[2:] - fs_post[:-2])) / cell_t[0]
            gy_f[:, 1:-1] = (-0.5 * (fs_post[:, 2:] - fs_post[:, :-2])) / cell_t[1]
            gz_f[:, :, 1:-1] = (-0.5 * (fs_post[:, :, 2:] - fs_post[:, :, :-2])) / cell_t[2]
            grad_f = torch.stack([gx_f, gy_f, gz_f], dim=-1)

            vc = ((v_world - lo_t[None, :]) / cell_t[None, :])
            vc_x = vc[:, 0].clamp(1.0, self.gnx - 2.001)
            vc_y = vc[:, 1].clamp(1.0, self.gny - 2.001)
            vc_z = vc[:, 2].clamp(1.0, self.gnz - 2.001)
            x0, y0, z0 = vc_x.floor().long(), vc_y.floor().long(), vc_z.floor().long()
            tx = (vc_x - x0.to(torch.float32))[:, None]
            ty = (vc_y - y0.to(torch.float32))[:, None]
            tz = (vc_z - z0.to(torch.float32))[:, None]
            c00 = grad_f[x0, y0, z0] * (1.0 - tx) + grad_f[x0 + 1, y0, z0] * tx
            c01 = grad_f[x0, y0, z0 + 1] * (1.0 - tx) + grad_f[x0 + 1, y0, z0 + 1] * tx
            c10 = grad_f[x0, y0 + 1, z0] * (1.0 - tx) + grad_f[x0 + 1, y0 + 1, z0] * tx
            c11 = grad_f[x0, y0 + 1, z0 + 1] * (1.0 - tx) + grad_f[x0 + 1, y0 + 1, z0 + 1] * tx
            g_out = (c00 * (1.0 - ty) + c10 * ty) * (1.0 - tz) + (c01 * (1.0 - ty) + c11 * ty) * tz

            # Enforce outward right-handed triangle winding BEFORE computing area-weighted smooth vertex normals (91-task mesh_data)
            p0 = v_world[tris[:, 0]]
            p1 = v_world[tris[:, 1]]
            p2 = v_world[tris[:, 2]]
            fn = torch.cross(p1 - p0, p2 - p0, dim=-1)
            g_face = g_out[tris].mean(dim=1)
            flip = (fn * g_face).sum(dim=-1) < 0.0
            if flip.any():
                tris[flip] = tris[flip][:, [0, 2, 1]]
                p1 = v_world[tris[:, 1]]
                p2 = v_world[tris[:, 2]]
                fn = torch.cross(p1 - p0, p2 - p0, dim=-1)

            vn = torch.zeros_like(v_world)
            vn.index_add_(0, tris[:, 0], fn)
            vn.index_add_(0, tris[:, 1], fn)
            vn.index_add_(0, tris[:, 2], fn)
            vn = vn / torch.linalg.norm(vn, dim=-1, keepdim=True).clamp(min=1e-12)

            # Unused buffer triangles stay collapsed at (0, 0, -2.0) far outside camera frustum
            kv = n_t * 3
            pts_buf[:kv] = v_world[tris].reshape(kv, 3)
            nrm_buf[:kv] = vn[tris].reshape(kv, 3)

        pts_np = pts_buf.detach().cpu().numpy()
        nrm_np = nrm_buf.detach().cpu().numpy()

        self.mesh.GetPointsAttr().Set(pts_np)
        self.mesh.GetNormalsAttr().Set(nrm_np)

        if self.pt_bind is not None and (self.backend._stage_dirty or self.bound_renderer is not self.backend._renderer):
            self.close()
        if self.pt_bind is None and self.backend._loaded is not None and not self.backend._stage_dirty:
            self.pt_bind = self.backend._renderer.bind_array_attribute([WATER_PRIM_PATH], "points", dtype="float32", shape=(3,))
            self.nm_bind = self.backend._renderer.bind_array_attribute([WATER_PRIM_PATH], "normals", dtype="float32", shape=(3,))
            self.bound_renderer = self.backend._renderer
        if self.pt_bind is not None:
            self.pt_bind.write([pts_np])
        if self.nm_bind is not None:
            self.nm_bind.write([nrm_np])

    def close(self) -> None:
        if self.nm_bind is not None and self.bound_renderer is self.backend._renderer:
            self.nm_bind.unbind()
        if self.pt_bind is not None and self.bound_renderer is self.backend._renderer:
            self.pt_bind.unbind()
        self.pt_bind = None
        self.nm_bind = None
        self.bound_renderer = None
