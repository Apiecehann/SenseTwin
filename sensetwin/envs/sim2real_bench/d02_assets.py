"""130 mm beech tree and open PINYU mug, with independently bounded convex contacts."""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from pxr import Sdf, UsdGeom, UsdShade, Vt
from .d06_geometry import hull
from .d01_wood import HERE, convex_copy, finish
from .mesh_kit import MeshAsset

PEG_Z = 0.250 - 0.013 * 0.26  # Target centreline intercept on the post axis.
PEG_LENGTH = 0.091  # Radial reach measured from the post axis.
SLOPE = 0.26
APERTURE = np.array([0.062, 0.0, 0.050])


# Height in metres. Each stroke has its own length, angle, width and broken ends.
def chisel_height():
    ny, nx = 768, 2048
    height = np.zeros((ny, nx), dtype=np.float32)
    rng = np.random.default_rng(227311574)
    for count, sizes, depth in [(1100, (28, 108, 4, 13), 0.00045), (1900, (9, 45, 2, 6), 0.00016)]:
        for _ in range(count):
            length = rng.uniform(*sizes[:2])
            width = rng.uniform(*sizes[2:])
            slope = rng.uniform(0.55, 1.35)
            reach = int(length + width + 1)
            cx, cy = rng.integers([0, 0], [nx, ny])
            x = np.arange(-reach, reach + 1)
            y = np.arange(max(-cy, -reach), min(ny - cy, reach + 1))
            along = (x + slope * y[:, None]) / np.hypot(1, slope)
            cross = (y[:, None] - slope * x) / np.hypot(1, slope)
            cut = np.maximum(0, 1 - abs(along / length) ** 2 - abs(cross / width))
            ix = np.ix_(cy + y, (cx + x) % nx)
            height[ix] = np.minimum(height[ix], -rng.uniform(0.3, 1) * depth * cut)
    grit = rng.normal(0, 0.000026, height.shape).astype("f")
    relief = height + gaussian_filter(grit, 0.58, mode="wrap") + grit * 0.32
    dy, dx = np.gradient(relief)
    normal = np.stack((-dx * nx / 0.29, -dy * ny / 0.096, np.ones_like(dx)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    Image.fromarray(((normal[::-1] * 0.5 + 0.5) * 255).astype("uint8")).save(HERE / "d02_stone_normal.png")
    return height


PROFILE = np.array([(0, 42), (1.5, 44), (4, 45.4), (11, 46.8), (23, 48),
                    (36, 48.5), (42, 48.4), (61, 47.1), (82, 44.7), (95.4, 43), (96, 42.6)]) / 1000
WALL = 0.0042


def body_radius(z):
    return np.interp(z, PROFILE[:, 0], PROFILE[:, 1])


def ear_path(t):
    # Upper attachment exits horizontally. The lower tangent rises into the belly.
    return np.stack((0.042 + 0.044 * np.sin(t) + 0.003 * (1 - np.cos(t)) / 2,
                     np.zeros_like(t), 0.05 + 0.0325 * np.cos(t) - 0.005 * np.sin(t) ** 2 * (1 - np.cos(t))), axis=-1)


def generate():
    rack = MeshAsset("MugRack", mass_kg=0.386)
    mat = finish(rack, "beech")
    square = []
    for k in range(4):
        theta = k * np.pi / 2
        for a in np.linspace(theta, theta + np.pi / 2, 8):
            xy = 0.043 * np.sign([np.cos(theta + 0.78), np.sin(theta + 0.78)]) + 0.022 * np.array(
                [np.cos(a), np.sin(a)]
            )
            square.append(tuple(xy))
    base = rack.add_extruded_polygon("rounded_base", square, 0, 0.020, mat, bevel=0.002)
    convex_copy(rack, base, "base")
    post = rack.add_lathe(
        "round_post",
        [(0, 0.020), (0.013, 0.020), (0.013, 0.308), (0.0126, 0.3092), (0.0113, 0.310), (0, 0.310)],
        mat,
        segments=48,
    )
    convex_copy(rack, post, "post")
    # Target points toward -Y in the approach corridor. Lower prongs flank this corridor.
    for tier, seat_z, phase in (("upper", 0.250, -90), ("lower", 0.130, -30)):
        for k in range(3):
            name = "target" if tier == "upper" and k == 0 else f"neighbor_{tier}_{k}"
            az = np.deg2rad(phase + 120 * k)
            radius = np.array([0.010, PEG_LENGTH - 0.003, PEG_LENGTH - 0.001, PEG_LENGTH])
            path = np.column_stack((radius * np.cos(az), radius * np.sin(az), seat_z + (radius - 0.013) * SLOPE))
            peg = rack.add_tube_sweep(name, path, [0.0055, 0.0048, 0.0044, 0.0036], mat, segments=24)
            convex_copy(rack, peg, name)
    rack.stage.GetRootLayer().Export(str(HERE / "d02_tree.usdc"))

    m = MeshAsset("CeramicMug", mass_kg=0.30)
    ceramic = m.mat("porcelain", (0.93, 0.92, 0.90), roughness=0.78)
    height = chisel_height()
    normal = HERE / "d02_stone_normal.png"
    st = UsdShade.Shader.Define(m.stage, m.mat_root + "/porcelain/st")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(m.stage, m.mat_root + "/porcelain/normal_map")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./" + normal.name)
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
    tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((2, 2, 2, 1))
    tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((-1, -1, -1, 0))
    surf, _, _ = ceramic.ComputeSurfaceSource()
    surf.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    segments = 256
    levels = np.unique(np.r_[PROFILE[:, 0], np.linspace(0, 0.096, 101)])
    outer = [(body_radius(z), z) for z in levels]
    # A straight inner wall keeps each angular wall sector convex and the rim pinchable.
    def inside(z):
        return np.interp(z, [0.005, 0.096], [0.0413, 0.043 - WALL])

    profile = [(0, 0)] + outer + [(0.0392, 0.096), (inside(0.0954), 0.0954),
                                   (inside(0.005), 0.005), (0, 0.005)]
    surface = m.add_lathe("hollow_body", profile, ceramic, segments=segments, double_sided=True)
    pts = np.array(surface.GetPointsAttr().Get(), dtype="f").reshape(-1, segments, 3)
    skin = pts[1:1 + len(levels), :, :2]
    heights = height[np.ix_(np.rint((height.shape[0]-1) * levels / 0.096).astype(int),
                            np.arange(segments) * height.shape[1] // segments)]
    fade = np.clip(np.minimum(levels, 0.096 - levels) / 0.003, 0, 1)
    skin *= (1 + heights * fade[:, None] / body_radius(levels)[:, None])[:, :, None]
    surface.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts.reshape(-1, 3)))
    # Map the same physical cuts to the normal map, splitting UVs at the angular seam.
    angles = np.arange(segments) / segments
    tex_z = np.array([z for _, z in profile]) / 0.096
    uv = np.empty((len(profile)-1, segments, 4, 2), dtype="f")
    for corner, (du, dv) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
        uv[:, :, corner, 0] = angles + du / segments
        uv[:, :, corner, 1] = tex_z[dv:dv+len(profile)-1, None]
    st_uv = UsdGeom.PrimvarsAPI(surface).GetPrimvar("st")
    st_uv.SetInterpolation("faceVarying")
    st_uv.Set(Vt.Vec2fArray.FromNumpy(uv.reshape(-1, 2)))

    m.add_col_cylinder("wall_base", (0, 0, 0.0025), 0.042, 0.005)
    for i in range(18):
        angles = np.linspace(i, i + 1, 4) * (2 * np.pi / 18)
        points = [(r * np.cos(a), r * np.sin(a), z)
                  for z, outside in PROFILE for a in angles for r in (inside(z), outside)]
        collider = hull(m.stage, m.root_path + f"/Collision/wall_w{i}", np.array(points) * 1000, collision=True)
        m._bind_phys(collider.GetPrim())

    path = ear_path(np.linspace(0, np.pi, 49))
    ear = m.add_tube_sweep("ear", path, 0.0038, ceramic, segments=20)
    vertices = np.array(ear.GetPointsAttr().Get(), dtype="f")
    vertices[:, 1] *= 0.85
    ear.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices))
    for i, (a, b) in enumerate(zip(path[::6], path[6::6])):
        m.add_col_capsule(f"ear_{i}", a, b, 0.0035)
    m.stage.GetRootLayer().Export(str(HERE / "d02_mug.usdc"))


if __name__ == "__main__":
    generate()
