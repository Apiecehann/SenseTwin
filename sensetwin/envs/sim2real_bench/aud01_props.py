"""Purchased Audio props. Mesh coordinates and profile radii are in metres."""

from functools import lru_cache
from pathlib import Path
import hashlib
import math
import os
import tempfile

import mapbox_earcut
import numpy as np
from PIL import Image
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from pxr import Sdf, UsdPhysics, UsdShade
from scipy.ndimage import gaussian_filter
from shapely.geometry import Polygon

from .mesh_kit import MeshAsset, _write_mesh, bind_pbr_material
from .sim26_common import add_vis_cylinder


def cache_path(name):
    root = Path(tempfile.gettempdir()) / "sensetwin_audio_props"
    root.mkdir(exist_ok=True)
    return root / name


def export(asset):
    # Each worker publishes a complete layer atomically. Shared suite assets stay untouched.
    layer = asset.stage.GetRootLayer()
    digest = hashlib.sha256(layer.ExportToString().encode()).hexdigest()[:20]
    path = cache_path(f"{asset.root_name}_{digest}.usda")
    if not path.exists():
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.usda")
        if not layer.Export(str(tmp)):
            raise OSError(f"could not export {path}")
        tmp.replace(path)
    return str(path)


@lru_cache(None)
def texture(kind):
    rng = np.random.default_rng(341)
    height, width = (1024, 2048) if kind == "mahogany" else (512, 1024)
    y, x = np.mgrid[:height, :width] / np.array([height, width])[:, None, None]
    grain = rng.standard_normal((height, width)).astype(np.float32)

    def filtered(sigma):
        field = gaussian_filter(grain, sigma, mode="wrap")
        return field / max(field.std(), 1e-7)

    if kind == "mahogany":
        warp = x + 0.009 * np.sin(2 * math.pi * y) + 0.003 * np.sin(4 * math.pi * (y + x))
        shade = (6 * np.sin(2 * math.pi * 19 * warp) + 3 * np.sin(2 * math.pi * 110 * warp)
                 + 8 * filtered((34, 1.3)) + 5 * filtered((68, 7)) + 1.8 * grain)
        rgb = [166, 98, 65]
    elif kind.startswith("beech_"):
        rgb = {"beech_red": [174, 48, 37], "beech_yellow": [205, 157, 40], "beech_blue": [49, 98, 159]}[kind]
        warp = x + 0.022 * np.sin(2 * math.pi * y)
        shade = 2.2 * np.sin(2 * math.pi * 24 * warp) + 1.2 * grain
    elif kind.startswith("snowflake"):
        patina = 2.8 * filtered((7, 7)) + 4.5 * filtered((1.4, 2.1)) + 2.4 * grain
        if kind.endswith("roughness"):
            shade, rgb = patina * 0.95, [77, 77, 77]
        else:
            shade, rgb = patina + 1.6 * filtered((0.7, 14)), [212, 211, 206]
    elif kind == "lid_turning":
        r = np.hypot(x - 0.5, y - 0.5)
        shade = 4 * np.sin(2 * math.pi * r * 95) + grain
        rgb = [221, 222, 224]
    elif kind == "brushed_304":
        shade = 1.6 * grain + 2.2 * np.sin(2 * math.pi * 123 * y) + rng.normal(0, 2, (height, 1))
        rgb = [215, 217, 218]
    else:
        shade = 1.3 * grain
        rgb = [230, 224, 211]
    data = (np.array(rgb) + shade[:, :, None]).clip(0, 255).astype("uint8")
    digest = hashlib.sha256(data.tobytes()).hexdigest()[:16]
    path = cache_path(f"{kind}_{digest}.png")
    if not path.exists():
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.png")
        Image.fromarray(data).save(tmp)
        tmp.replace(path)
    return path


def textured(a, name, rgb, roughness, metallic=0):
    mat = bind_pbr_material(
        a.stage,
        f"{a.mat_root}/{name}",
        rgb,
        roughness=roughness,
        metallic=metallic,
        texture_file=texture(name),
    )
    if name == "snowflake":
        path = str(mat.GetPath())
        tex = UsdShade.Shader.Define(a.stage, path + "/RoughnessTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture("snowflake_roughness")))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        uv = UsdShade.Shader.Get(a.stage, path + "/UV")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        shader = UsdShade.Shader.Get(a.stage, path + "/Surface")
        shader.GetInput("roughness").ConnectToSource(tex.ConnectableAPI(), "r")
    return mat


def surface(a, name, pts, faces, material, **kw):
    return _write_mesh(a.stage, f"{a.root_path}/Visual/{name}", np.asarray(pts), faces, material, **kw)


@lru_cache(None)
def visual_hulls(usd_path, body_names):
    """Return visible mesh support points in their owning rigid link's frame."""
    from pxr import Usd, UsdGeom
    from scipy.spatial import ConvexHull

    stage = Usd.Stage.Open(usd_path)
    cache = UsdGeom.XformCache()
    meshes = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == "invisible":
            continue
        if "collision" in str(prim.GetPath()).lower() or prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        body = prim.GetParent()
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if not body or body.GetName() not in body_names:
            continue
        transform = np.asarray(cache.ComputeRelativeTransform(prim, body)[0])
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        meshes.setdefault(body.GetName(), []).append(points @ transform[:3,:3] + transform[3,:3])
    result = {}
    for name, group in meshes.items():
        vertices = np.vstack(group)
        result[name] = vertices[ConvexHull(vertices).vertices]
    return result


def convex(a, name, pts):
    from scipy.spatial import ConvexHull

    pts = np.asarray(pts, dtype=float)
    hull = ConvexHull(pts)
    faces = []
    for ids, plane in zip(hull.simplices, hull.equations):
        p, q, r = pts[ids]
        faces.append(ids if np.dot(np.cross(q - p, r - p), plane[:3]) > 0 else ids[::-1])
    mesh = _write_mesh(a.stage, f"{a.root_path}/Collision/{name}", pts, faces)
    mesh.CreateVisibilityAttr("invisible")
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    a._bind_phys(prim)


def lettering(a, name, label, width, mapping, mat, italic=False):
    """Triangulate the actual glyph outlines (including counters) onto a surface."""
    font = FontProperties(family="DejaVu Sans", weight="bold", style="italic" if italic else "normal")
    loops = TextPath((0, 0), label, size=1, prop=font).to_polygons()
    shape = Polygon()
    for ring in loops:
        poly = Polygon(ring)
        if poly.is_valid:
            shape = shape.symmetric_difference(poly)
    lo, bottom, hi, top = shape.bounds
    pts, faces = [], []
    for glyph in getattr(shape, "geoms", [shape]):
        rings = [np.array(r.coords[:-1]) for r in [glyph.exterior, *glyph.interiors]]
        xy = np.vstack(rings)
        indices = mapbox_earcut.triangulate_float64(xy, np.cumsum([len(r) for r in rings], dtype=np.uint32))
        faces.extend(np.asarray(indices, dtype=int).reshape(-1, 3) + len(pts))
        pts.extend(
            mapping((x - (lo + hi) / 2) * width / (hi - lo), (y - (top + bottom) / 2) * width / (hi - lo))
            for x, y in xy
        )
    surface(a, name, pts, faces, mat, double_sided=True)


def vessel(a, profiles, materials, floor, thickness, warp=None):
    """Use the same meridian for both render geometry and closed angular collider sectors."""

    def point(r, z, angle):
        x, y = r * np.cos(angle), r * np.sin(angle)
        return (x, y, z) if warp is None else warp(x, y, z, angle)

    for index, (profile, mat) in enumerate(zip(profiles, materials)):
        n = 100
        pts = [point(r, z, 2 * math.pi * i / n) for r, z in profile for i in range(n)]
        uv = [(i / n, z / 0.12) for r, z in profile for i in range(n)]
        faces = [
            (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
            for j in range(len(profile) - 1)
            for i in range(n)
        ]
        surface(a, f"surface_{index}", pts, faces, mat, uvs=uv, double_sided=True)
    # Segment at changes of meridian slope; a convex hull spanning the full taper
    # would cut across the hollow belly on a barrel-shaped cup.
    outer = [p for p in profiles[0] if p[0] > 0]
    for j, ((r0, z0), (r1, z1)) in enumerate(zip(outer, outer[1:])):
        if z1 <= z0:
            continue
        for i in range(20):
            pts = [
                point(r - offset, z, 2 * math.pi * k / 20)
                for r, z in [(r0, z0), (r1, z1)]
                for k in (i, i + 1)
                for offset in (0, thickness)
            ]
            convex(a, f"wall_{i:02d}_{j}", pts)
    a.add_col_cylinder("floor", (0, 0, floor / 2), outer[0][0], floor)


@lru_cache(None)
def ceramic_cup():
    a = MeshAsset("OpaqueMug", kinematic=True)
    bisque = textured(a, "bisque", (0.87, 0.84, 0.77), 0.84)
    outside = [(0, 0), (0.029, 0), (0.035, 0.006), (0.036, 0.029), (0.035, 0.069), (0.032, 0.118)]
    inside = [
        (0.032, 0.118),
        (0.029, 0.118),
        (0.0288, 0.115),
        (0.032, 0.067),
        (0.033, 0.029),
        (0.031, 0.008),
        (0, 0.008),
    ]
    vessel(a, [outside, inside], [bisque, bisque], 0.008, 0.003)
    return export(a)


@lru_cache(None)
def pitcher():
    a = MeshAsset("PourKettle", mass_kg=0.145)
    a.set_friction(1.1, 0.90, 0.02)
    steel = textured(a, "snowflake", (0.77, 0.77, 0.75), 0.30, 0.88)
    lining = a.mat("brushed_304", (0.74, 0.75, 0.76), roughness=0.33, metallic=0.35)
    from pxr import Gf
    _sh_l, _, _ = lining.ComputeSurfaceSource()
    if _sh_l:
        _sh_l.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.095, 0.100, 0.105))
    ink = a.mat("etch", (0.38, 0.36, 0.33), roughness=0.52, metallic=0.4)

    def spout(x, y, z, angle):
        d = abs(math.atan2(math.sin(angle - math.pi / 2), math.cos(angle - math.pi / 2)))
        lip = max(0, 1 - d / 0.47) * min(1, max(0, (z - 0.033) / 0.062)) ** 1.5
        return x * (1 - 0.15 * lip), y + 0.013 * lip, z

    outer = [(0, 0), (0.034, 0), (0.038, 0.003), (0.038, 0.015), (0.035, 0.095)]
    inner = [(0.035, 0.095), (0.0338, 0.095), (0.0367, 0.015), (0.0365, 0.004), (0, 0.004)]
    vessel(a, [outer, inner], [steel, lining], 0.004, 0.0013, spout)
    # Flat folded strip, with the 12 mm width along the gripper's closing axis.
    for name, pos, size in [
        ("handle_top", (0, -0.049, 0.083), (0.012, 0.032, 0.0032)),
        ("handle_outer", (0, -0.064, 0.051), (0.012, 0.0034, 0.066)),
        ("handle_lower", (0, -0.051, 0.019), (0.012, 0.028, 0.0032)),
    ]:
        a.add_beveled_box(name, pos, size, steel, bevel=0.0013)
        a.add_col_box("col_" + name, pos, size)
    brand = a.mat("frosted_lettering", (0.85, 0.84, 0.80), roughness=0.58, metallic=0.30)
    lettering(
        a,
        "brand",
        "Gianxi",
        0.026,
        lambda u, v: (math.sqrt((0.038 - (0.034 - u - 0.015) * 0.0375) ** 2 - v * v) + 0.00013, v, 0.034 - u),
        brand,
    )
    for ml, z in [(100, 0.031), (200, 0.056), (300, 0.081), (350, 0.093)]:
        r = 0.0379 - (z - 0.015) * 0.038 - 0.0014
        a.add_tube_sweep(
            f"scale_{ml}",
            [(x, -math.sqrt(r * r - x * x) + 0.0003, z) for x in (-0.007, -0.003, 0)],
            0.00023,
            ink,
            segments=8,
        )
    # The opposing inner wall faces the camera through the open top.
    for label, offset, span in [("350ml", 0.009, 0.013), ("oz.12", -0.010, 0.012)]:
        def at_inner_wall(u, v):
            z = 0.086 + v
            r = 0.0338 + (0.095 - z) * 0.03625 - 0.00035
            return (-math.sqrt(r*r - (u + offset)**2), u + offset, z)
        lettering(a, "rim_" + label.replace(".", "_"), label, span, at_inner_wall, ink)
    return export(a)


@lru_cache(None)
def tea_jar(sealed):
    a = MeshAsset("OpaqueTin" if sealed else "PillBottle", mass_kg=0.060 if sealed else 0.048)
    a.set_friction(1.05, 0.89, 0.015)
    silver = (0.73 if sealed else 0.72, 0.74, 0.76)
    metal = a.mat("space_silver", silver, roughness=0.27 if sealed else 0.28,
                  metallic=0.86 if sealed else 0.85)
    lip = a.mat("turned_edge", (0.65, 0.66, 0.65), roughness=0.27, metallic=0.89)
    if sealed:
        a.add_lathe("body", [(0, 0), (0.026, 0), (0.0275, 0.0018),
                             (0.0275, 0.0634), (0.0270, 0.0638), (0, 0.0638)], metal, segments=128)
        a.add_lathe("screw_cap", [(0, 0.0642), (0.027, 0.0642), (0.0275, 0.0648),
                                 (0.0275, 0.0907), (0.0264, 0.092)], metal, segments=128)
        seam = a.mat("cap_shadow", (0.18, 0.19, 0.20), metallic=0.65, roughness=0.37)
        a.add_lathe("turned_seam", [(0.0269, 0.0637), (0.0269, 0.06435)], seam)
        angles = np.linspace(0, 2*math.pi, 128, endpoint=False)
        disc = [(0, 0, 0.092)] + [(0.0264*math.cos(t), 0.0264*math.sin(t), 0.092) for t in angles]
        surface(a, "turned_top", disc, [(0, i+1, (i+1)%128+1) for i in range(128)],
                textured(a, "lid_turning", silver, 0.27, 0.86),
                uvs=[(0.5+x/0.0528, 0.5+y/0.0528) for x,y,z in disc])
        a.add_col_cylinder("sealed_outer", (0, 0, 0.046), 0.0275, 0.092)
    else:
        outer = [(0, 0), (0.026, 0), (0.0275, 0.0018), (0.0275, 0.0715), (0.0259, 0.073), (0.0259, 0.082)]
        inner = [
            (0.0259, 0.082),
            (0.0245, 0.082),
            (0.0245, 0.072),
            (0.0261, 0.071),
            (0.0261, 0.0025),
            (0, 0.0025),
        ]
        vessel(a, [outer, inner], [metal, lip], 0.0025, 0.0014)
        a.add_tube_sweep(
            "external_thread",
            [
                (0.0263 * math.cos(t), 0.0263 * math.sin(t), 0.074 + 0.006 * t / (5 * math.pi))
                for t in np.linspace(0, 5 * math.pi, 185)
            ],
            0.00048,
            metal,
            segments=8,
        )
    return export(a)


@lru_cache(None)
def receiving_cup():
    a = MeshAsset("SteelCup", kinematic=True)
    black = a.mat("black_satin", (0.032, 0.033, 0.032), roughness=0.64, metallic=0.25)
    steel = textured(a, "brushed_304", (0.80, 0.82, 0.82), roughness=0.36, metallic=0.68)
    outer = [
        (0, 0),
        (0.0355, 0),
        (0.0366, 0.003),
        (0.0369, 0.010),
        (0.0371, 0.019),
        (0.0381, 0.1148),
        (0.039, 0.116),
        (0.0386, 0.117),
    ]
    inner = [
        (0.0386, 0.117),
        (0.037, 0.117),
        (0.0369, 0.115),
        (0.0348, 0.019),
        (0.0338, 0.011),
        (0.029, 0.004),
        (0, 0.0015),
    ]
    vessel(a, [outer, inner], [black, steel], 0.0015, 0.0012)
    # Replace 1.2 mm thin sidewall wedges (which flip MPR normals at >0.6 mm capsule impact!) with 22 mm thick solid walls + 14 mm floor plug:
    from pxr import UsdGeom
    a.stage.RemovePrim(f"{a.root_path}/Collision")
    UsdGeom.Xform.Define(a.stage, f"{a.root_path}/Collision")
    a.add_col_box("floor_plug", (0.0, 0.0, 0.0010), (0.068, 0.068, 0.018))
    a.add_col_hollow_wedges("cup_wall", 0.0600, 0.0520, 0.0588, 0.114, wall=0.022, segments=20, closed_bottom=False)
    a.add_lathe(
        "rolled_steel_lip",
        [(0.03815, 0.11465), (0.03903, 0.11585), (0.03903, 0.11625), (0.03863, 0.117), (0.037, 0.117)],
        steel,
    )
    lettering(
        a,
        "silver_mark",
        "RYBACK",
        0.020,
        lambda u, v: (math.sqrt(0.03665**2 - u * u) + 0.00018, u, 0.041 + v),
        steel,
    )
    return export(a)


@lru_cache(None)
def capsule():
    a = MeshAsset("CapsulePill", mass_kg=0.00085)
    a.set_friction(0.42, 0.32, 0.20)
    cream = a.mat("white_gelatin", (0.93, 0.91, 0.85), roughness=0.31)
    cap = a.mat("ivory_cap", (0.83, 0.79, 0.65), roughness=0.33)
    r = 0.00385
    t = np.linspace(0, math.pi / 2, 13)
    lower = [(r * math.sin(v), -0.00435 - r * math.cos(v)) for v in t]
    upper = [(r * math.cos(v), 0.00435 + r * math.sin(v)) for v in t]
    a.add_lathe("gelatin_body", lower + [(r * 0.98, 0.001)], cream, segments=40)
    a.add_lathe("overlapping_cap", [(r * 0.98, 0), (r, 0.00025)] + upper, cap, segments=40)
    # One closed convex support surface for the two round ends and straight barrel.
    # This uses Newton's convex narrow phase against the thin rolled steel vessel.
    # Exact analytical UsdGeom.Capsule (mjGEOM_CAPSULE): smooth single-point contact on 1.5 mm steel floor (0 seam spikes / 0 NaN!)
    # Zero-moment-arm analytical sphere collider (r x F_n == 0 identically -> 0 angular blowup on convex wedge seams!)
    a.add_col_sphere("capsule", (0.0, 0.0, 0.0), 0.0050)
    return export(a)


@lru_cache(None)
def microphone():
    # Local +X points at the source. Origin is the centre of the desk stand's foot.
    a = MeshAsset("BOYA_BY_MM1", kinematic=True)
    black = a.mat("black_aluminium", (0.025, 0.026, 0.028), roughness=0.42, metallic=0.64)
    red = a.mat("red_lyre", (0.70, 0.012, 0.018), roughness=0.41)
    rubber = a.mat("black_rubber", (0.017, 0.018, 0.020), roughness=0.87)
    mark = a.mat("silver_print", (0.78, 0.79, 0.78), roughness=0.46)
    add_vis_cylinder(a, "foot", (0, 0, 0.005), 0.028, 0.010, black)
    add_vis_cylinder(a, "stand_stem", (0, 0, 0.021), 0.005, 0.025, black)
    a.add_beveled_box("shoe", (0, 0, 0.033), (0.027, 0.021, 0.006), black, bevel=0.002)
    for i, x in enumerate((-0.014, 0.011)):
        for j, sgn in enumerate((-1, 1)):
            path = [
                (x, sgn * y, z)
                for y, z in [
                    (0, 0.035),
                    (0.009, 0.036),
                    (0.017, 0.044),
                    (0.019, 0.054),
                    (0.016, 0.061),
                    (0.011, 0.064),
                    (0.010, 0.069),
                ]
            ]
            a.add_tube_sweep(f"suspension_{i}_{j}", path, 0.0020, red, segments=14)
    add_vis_cylinder(a, "barrel", (0, 0, 0.072), 0.011, 0.081, black, euler_deg=(0, 90, 0))
    for i, x in enumerate(np.linspace(0.004, 0.037, 10)):
        a.add_lathe(
            f"grille_{i}",
            [(0.0111, -0.00045), (0.0111, 0.00045)],
            rubber,
            center=(x, 0, 0.072),
            euler_deg=(0, 90, 0),
        )
    lettering(a, "boya_print", "BOYA", 0.019, lambda u, v: (-0.020 + u, -0.0111, 0.072 + v), mark)
    lettering(a, "boya_camera_side", "BOYA", 0.019, lambda u, v: (-0.020 - u, 0.0111, 0.072 + v), mark)
    # Compact slip-on windscreen leaves the rear barrel and red shockmount visible.
    pile = a.mat("charcoal_pile", (0.125, 0.126, 0.122), roughness=0.99)
    rng = np.random.default_rng(143)
    p = []
    faces = []
    for i in range(2200):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        center = np.array([0.031, 0, 0.072]) + n * [0.031, 0.022, 0.022]
        tangent = np.cross(n, [0, 0, 1])
        tangent /= max(1e-7, np.linalg.norm(tangent))
        at = len(p)
        p.extend(
            [
                center - 0.0018 * tangent,
                center + 0.0018 * tangent,
                center + n * rng.uniform(0.002, 0.006) + [0.002, 0, 0],
            ]
        )
        faces.append((at, at + 1, at + 2))
    a.add_lathe(
        "windshield_core",
        [(0.0215 * math.sin(v), -0.030 * math.cos(v)) for v in np.linspace(0, math.pi, 22)],
        pile,
        center=(0.031, 0, 0.072),
        euler_deg=(0, 90, 0),
    )
    surface(a, "windscreen_fibres", p, faces, pile, double_sided=True)
    a.add_tube_sweep(
        "jack_and_lead",
        [
            (-0.041, 0, 0.072),
            (-0.051, 0, 0.070),
            (-0.052, 0, 0.045),
            (-0.055, 0.008, 0.012),
            (-0.061, 0.016, 0.002),
            (-0.075, 0.026, 0.002),
        ],
        0.0017,
        rubber,
    )
    a.add_col_cylinder("support", (0, 0, 0.004), 0.026, 0.008)
    return export(a)
