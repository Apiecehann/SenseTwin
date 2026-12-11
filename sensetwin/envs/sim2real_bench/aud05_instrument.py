"""530 mm AODSK soprano, its padded neck cradle and a passive geared tuner."""

from functools import lru_cache
import math

import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics
from scipy.interpolate import PchipInterpolator

from .aud01_props import convex, export, lettering, surface, textured
from .mesh_kit import MeshAsset
from .sim26_common import add_vis_cylinder

HOLE_Y = -0.072
TOP = 0.057
STRING_X = 0.015
STRING_Z = 0.065
PEG = (-0.041, -0.219, 0.052)  # Installed pose, neck towards RobotRight.
REST_Y = 0.107


def polar_body():
    """Intersect rays from the soundhole with a smooth symmetric bout outline."""
    levels = np.array(
        [
            -0.265,
            -0.261,
            -0.248,
            -0.227,
            -0.199,
            -0.175,
            -0.148,
            -0.119,
            -0.096,
            -0.079,
            -0.057,
            -0.034,
            -0.013,
            0.006,
            0.017,
            0.022,
        ]
    )
    widths = [
        0,
        0.034,
        0.061,
        0.079,
        0.087,
        0.085,
        0.073,
        0.056,
        0.050,
        0.052,
        0.062,
        0.065,
        0.059,
        0.043,
        0.021,
        0,
    ]
    width = PchipInterpolator(levels, widths)
    from scipy.optimize import brentq

    rows = []
    for theta in np.linspace(0, 2 * np.pi, 256, endpoint=False):
        cs, sn = np.cos(theta), np.sin(theta)
        limit = (
            (levels[-1] - HOLE_Y) / sn if sn > 1e-8 else ((levels[0] - HOLE_Y) / sn if sn < -1e-8 else 0.2)
        )

        def boundary(r):
            return abs(r * cs) - float(width(np.clip(HOLE_Y + r * sn, levels[0], levels[-1])))

        r = brentq(boundary, 0, min(0.30, limit)) if boundary(min(0.30, limit)) > 1e-10 else limit
        rows.append((cs * r, HOLE_Y + sn * r))
    return np.asarray(rows)


@lru_cache(None)
def instrument():
    a = MeshAsset("Soundbox", mass_kg=0.36)
    wood = textured(a, "mahogany", (0.52, 0.25, 0.12), 0.61)
    rose = a.mat("rosewood", (0.079, 0.044, 0.035), roughness=0.65)
    steel = a.mat("nickel_silver", (0.87, 0.87, 0.84), roughness=0.30, metallic=0.65)
    ivory = a.mat("carbon_and_nut", (0.90, 0.87, 0.78), roughness=0.39)
    etch = a.mat("laser_etch", (0.115, 0.044, 0.018), roughness=0.80)
    outline = polar_body()
    theta = np.linspace(0, 2 * np.pi, len(outline), endpoint=False)
    hole = np.stack((0.026 * np.cos(theta), HOLE_Y + 0.026 * np.sin(theta)), axis=1)
    n = len(outline)

    def ring(xy, z):
        return np.column_stack([xy, np.full(n, z)])

    def skin(name, loops, mat):
        pts = np.vstack(loops)
        faces = [
            (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
            for j in range(len(loops) - 1)
            for i in range(n)
        ]
        uv = [(x / 0.18 + 0.5, (y + 0.265) / 0.30) for x, y, z in pts]
        return surface(a, name, pts, faces, mat, uvs=uv, double_sided=True)

    ribs = skin("bent_mahogany_sides", [ring(outline, 0.0015), ring(outline, TOP - 0.0015)], wood)
    tangent = np.roll(outline, -1, axis=0) - np.roll(outline, 1, axis=0)
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0], np.zeros(n)))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    ribs.CreateNormalsAttr(np.tile(normal, (2, 1)).astype(np.float32))
    ribs.SetNormalsInterpolation("vertex")
    lengths = np.linalg.norm(np.roll(outline, -1, axis=0) - outline, axis=1)
    u = np.r_[0, np.cumsum(lengths)] / lengths.sum()
    uv = [(h * 0.35, t * 2) for i in range(n) for h, t in [(0, u[i]), (0, u[i+1]), (1, u[i+1]), (1, u[i])]]
    st = UsdGeom.PrimvarsAPI(ribs).GetPrimvar("st")
    st.SetInterpolation("faceVarying")
    st.Set(uv)
    skin(
        "soundboard_and_open_hole",
        [ring(outline, TOP - 0.0015), ring(outline, TOP), ring(hole, TOP), ring(hole, TOP - 0.0022)],
        wood,
    )
    a.add_extruded_polygon("back", outline, 0, 0.0025, wood, bevel=0.0005)
    a.add_col_cylinder("internal_back", (0, HOLE_Y, 0.00125), 0.029, 0.0025)
    paper = a.mat("label_paper", (0.87, 0.76, 0.56), roughness=0.92)
    label_y = HOLE_Y - 0.001
    # Shift towards the far wall so the floor label is visible through the aperture.
    theta_label = np.linspace(0, 2*math.pi, 80, endpoint=False)
    center_x = 0.031
    disc = [(center_x, label_y, 0.0028)] + [(center_x + 0.019*math.cos(t), label_y + 0.026*math.sin(t), 0.0028) for t in theta_label]
    surface(a, "oval_paper_label", disc, [(0, j+1, (j+1)%80+1) for j in range(80)], paper)
    for word, width, dx in [("AODSK", 0.032, 0.001), ("ukulele", 0.021, -0.006)]:
        lettering(a, "label_" + word, word, width, lambda u,v: (center_x+dx+v, label_y-u, 0.0031), etch)
    # Separate soundboard, back and bent ribs enclose air at both bouts.
    for i in range(0, n, 4):
        inds = np.arange(i, i + 5) % n
        for name, lo, hi in (("soundboard", TOP - 0.0022, TOP), ("back", 0, 0.0025)):
            convex(
                a, f"{name}_{i}", [(*xy, z) for j in inds for xy in (outline[j], hole[j]) for z in (lo, hi)]
            )
        convex(
            a,
            f"rib_{i}",
            [
                (*(outline[j] + d * np.array([math.cos(theta[j]), math.sin(theta[j])])), z)
                for j in inds
                for d in (-0.002, 0)
                for z in (0.002, TOP - 0.002)
            ],
        )
    for i, (r, amp, freq) in enumerate(
        ((0.0284, 0, 1), (0.0325, 0, 1), (0.0303, 0.00155, 16), (0.0303, -0.00155, 16))
    ):
        t = np.linspace(0, 2 * np.pi, 384, endpoint=False)
        radius = r + amp * np.sin(freq * t)
        pts = np.column_stack(
            (radius * np.cos(t), HOLE_Y + radius * np.sin(t), np.full(len(t), TOP + 0.00015))
        )
        a.add_tube_sweep(f"rosette_{i}", pts, 0.00046, etch, segments=6, closed_loop=True)

    # Five-lobed flowers between two dark engraved rings.
    for i, angle in enumerate(np.linspace(0, 2*math.pi, 14, endpoint=False)):
        t = np.linspace(0, 2*math.pi, 65, endpoint=False)
        petals = 0.00135 + 0.00053*np.cos(5*t)
        xy = np.column_stack((0.0305*np.cos(angle) + petals*np.cos(t),
                              HOLE_Y + 0.0305*np.sin(angle) + petals*np.sin(t)))
        a.add_tube_sweep(f"rosette_flower_{i}",np.c_[xy,np.full(len(t),TOP+0.00021)],
                         0.00027,etch,segments=6,closed_loop=True)

    def plank(name, outline, zlo, zhi, material):
        a.add_extruded_polygon(name, outline, zlo, zhi, material, bevel=0.0006)
        convex(a, "col_" + name, [(*p, z) for p in outline for z in (zlo, zhi)])

    # Rounded neck underside touches the cradle at centre and clears its shoulders.
    neck_pts = []
    for y, half in ((-0.027, 0.020), (0.178, 0.015)):
        neck_pts.extend((half * s, y, 0.035 + 0.016 * s * s) for s in np.linspace(-1, 1, 17))
        neck_pts.extend(((half, y, 0.057), (-half, y, 0.057)))
    count = len(neck_pts) // 2
    faces = [(i, (i + 1) % count, (i + 1) % count + count, i + count) for i in range(count)]
    faces.extend([tuple(reversed(range(count))), tuple(range(count, 2 * count))])
    surface(a, "neck", neck_pts, faces, wood, double_sided=True)
    convex(a, "col_neck", neck_pts)
    plank(
        "fingerboard",
        [(-0.020, -0.048), (0, -0.041), (0.020, -0.048), (0.016, 0.161), (-0.016, 0.161)],
        0.056,
        0.061,
        rose,
    )
    head = [
        (-0.015, 0.160),
        (0.015, 0.160),
        (0.025, 0.192),
        (0.026, 0.253),
        (0.018, 0.265),
        (-0.021, 0.263),
        (-0.026, 0.250),
        (-0.024, 0.191),
    ]
    plank("headstock", head, 0.042, 0.058, wood)
    lettering(a, "headstock_script", "AODSK", 0.038, lambda u, v: (u, 0.249 + v, 0.0581), ivory, italic=True)
    for i in range(1, 16):
        y = 0.161 - 0.337 * (1 - 2 ** (-i / 12))
        half = 0.016 + (0.161 - y) * 0.021
        a.add_tube_sweep(f"fret_{i}", [(-half, y, 0.0618), (half, y, 0.0618)], 0.00092, steel, segments=10)
        if i in (5, 7, 10, 12):
            add_vis_cylinder(a, f"dot_{i}", (0, y + 0.005, 0.06115), 0.0018, 0.0004, ivory)
    for name, pos, size, mat in [
        ("bridge", (0, -0.178, 0.0595), (0.071, 0.021, 0.005), rose),
        ("saddle", (0, -0.176, 0.063), (0.052, 0.0027, 0.004), ivory),
        ("nut", (0, 0.161, 0.063), (0.034, 0.003, 0.004), ivory),
    ]:
        a.add_beveled_box(name, pos, size, mat, bevel=0.0005)
        a.add_col_box("col_" + name, pos, size)
    black = a.mat("black_ebonite", (0.027, 0.024, 0.022), roughness=0.53)

    def button_shell(asset, name, center, material):
        # Rounded face with a shallow waist on the inner edge of the kidney.
        t = np.linspace(0, 2*math.pi, 40, endpoint=False)
        profile = np.stack((0.008* np.cos(t)*(1-0.19*np.sin(t)),
                            0.011*np.sin(t)-0.0018*np.cos(2*t)), axis=1)
        pts = [(center[0]+x, center[1]+y*scale, center[2]+z*scale)
               for x,scale in [(-0.006,0.72),(-0.004,0.95),(0,1),(0.004,0.95),(0.006,0.72)]
               for y,z in profile]
        faces = [(k*40+i,k*40+(i+1)%40,(k+1)*40+(i+1)%40,(k+1)*40+i)
                 for k in range(4) for i in range(40)]
        faces += [tuple(reversed(range(40))),tuple(range(160,200))]
        surface(asset, name, pts, faces, material, double_sided=True)
        return pts

    for i, (note, xpos, post_y, radius) in enumerate([
        ("G",-0.015,0.219,0.00044), ("C",-0.005,0.245,0.00057),
        ("E",0.005,0.245,0.00049), ("A",STRING_X,0.219,0.00043)
    ]):
        side = -1 if xpos < 0 else 1
        post = side*0.014
        tie_x = 1.16*xpos
        add_vis_cylinder(a, "chrome_post_"+note, (post,post_y,0.059), 0.003,0.015,steel)
        add_vis_cylinder(a, "washer_"+note, (post,post_y,0.0588), 0.0049,0.0015,steel)
        if note == "A":
            path = [(tie_x,-0.187,0.0608),(tie_x,-0.181,0.0627),(tie_x,-0.176,STRING_Z),
                    (xpos,0.161,STRING_Z),(post+side*0.0022,post_y,0.0638)]
            a.add_tube_sweep("nylon_" + note, path, radius, ivory, segments=12)
            loop = [(tie_x+0.0013*math.cos(t),-0.186+0.0012*math.sin(t),0.0617+0.0014*math.sin(t))
                    for t in np.linspace(0,2*math.pi,20,endpoint=False)]
            a.add_tube_sweep("bridge_tie_"+note, loop, radius, ivory, segments=10, closed_loop=True)
            winding = [(post+0.0031*math.cos(t),post_y+0.0031*math.sin(t),0.0623+t*0.00016)
                       for t in np.linspace(0,3*math.pi,35)]
            a.add_tube_sweep("winding_"+note, winding, radius, ivory, segments=9)
        a.add_beveled_box("gear_"+note, (side*0.019,post_y,0.042), (0.016,0.020,0.012), steel, bevel=0.002)
        add_vis_cylinder(a, "worm_"+note, (side*0.030,post_y,0.052),0.0027,0.017,steel,euler_deg=(0,90,0))
        if note != "A":
            pts = button_shell(a, "button_"+note, (side*0.041,post_y,0.052), black)
            convex(a, "button_col_"+note, pts)
    for group in ("Visual","Collision"):
        xf = UsdGeom.Xformable(a.stage.GetPrimAtPath(f"{a.root_path}/{group}"))
        xf.AddRotateZOp().Set(180.)
    base = export(a)

    button = MeshAsset("Button", mass_kg=0.004)
    black = button.mat("black_ebonite", (0.027, 0.024, 0.022), roughness=0.53)
    button_shell(button, "kidney_button", (0,0,0), black)
    button.add_col_box("grip_faces", (0,0,0), (0.012,0.012,0.021))
    rotor = export(button)
    # Separate rigid links on an anchored USD articulation. Only the worm shaft can rotate.
    from pxr import Usd

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/SingleStringUkulele")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    body = UsdGeom.Xform.Define(stage, root.GetPath().AppendChild("Soundbox"))
    body.GetPrim().GetReferences().AddReference(base)
    rotor_link = UsdGeom.Xform.Define(stage, root.GetPath().AppendChild("Button"))
    rotor_link.GetPrim().GetReferences().AddReference(rotor)
    rotor_link.AddTranslateOp().Set(Gf.Vec3d(*PEG))
    anchor = UsdPhysics.FixedJoint.Define(stage, root.GetPath().AppendChild("Anchor"))
    anchor.CreateBody1Rel().SetTargets([body.GetPath()])
    joint = UsdPhysics.RevoluteJoint.Define(stage, root.GetPath().AppendChild("WormShaft"))
    joint.CreateAxisAttr("X")
    joint.CreateBody0Rel().SetTargets([body.GetPath()])
    joint.CreateBody1Rel().SetTargets([rotor_link.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*PEG))
    joint.CreateLowerLimitAttr(-155.0)
    joint.CreateUpperLimitAttr(155.0)
    from types import SimpleNamespace

    return export(SimpleNamespace(root_name="SingleStringUkulele", stage=stage))


@lru_cache(None)
def neck_rest():
    a = MeshAsset("BaiguoRest", kinematic=True)
    wood = textured(a, "mahogany", (0.54, 0.28, 0.15), 0.64)
    pad = a.mat("dark_eva", (0.039, 0.034, 0.033), roughness=0.93)
    # In the low orientation the two grained end faces face the camera.
    # The four inset foam strips stop short of the wooden shoulders.
    t = np.linspace(-1, 1, 33)
    half = 0.0425
    top = np.c_[half*t, 0.031+0.016*t*t]
    bottom = np.c_[half*t, 0.004+0.005*(1-t*t)]
    right = np.c_[half-0.009*(1-t*t), 0.0255+0.0215*t]
    left = right * [-1, 1]
    arcs = [bottom, right, top[::-1], left[::-1]]
    outline = np.vstack([arc[:-1] for arc in arcs])
    a.add_extruded_polygon("cradle_wood", outline, -0.020, 0.020, wood, euler_deg=(90,0,0), bevel=0.0004)
    from scipy.spatial import Delaunay
    from shapely.geometry import Polygon
    polygon = Polygon(outline)
    for i, indices in enumerate(Delaunay(outline).simplices):
        triangle = outline[indices]
        if polygon.covers(Polygon(triangle)):
            convex(a, f"wood_{i}", [(x,y,z) for x,z in triangle for y in (-0.020,0.020)])
    for k, (arc, outward) in enumerate(zip(arcs, [(0,-1),(1,0),(0,1),(-1,0)])):
        # Side pads are inset into their arc. The outside stays inside the 85 mm envelope.
        curve = arc[4:-4] if k%2 else arc
        outer = curve + np.array(outward)*0.004
        for j in range(len(curve)-1):
            section = [curve[j],curve[j+1],outer[j+1],outer[j]]
            pts = [(x,y,z) for y in (-0.018,0.018) for x,z in section]
            faces = [(0,1,2,3),(7,6,5,4),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)]
            surface(a, f"eva_{k}_{j}", pts, faces, pad, double_sided=True)
            convex(a, f"pad_{k}_{j}", pts)
    return export(a)


@lru_cache(None)
def pick():
    a = MeshAsset("SoftGripPick", mass_kg=0.012)
    a.set_friction(1.15, 1, 0.02)
    grip = a.mat("pick_rubber", (0.095, 0.21, 0.26), roughness=0.82)
    nylon = a.mat("ivory_nylon", (0.89, 0.85, 0.70), roughness=0.43)
    a.add_beveled_box("grip", (0, 0, .017), (.018,.018,.034), grip, bevel=.0015)
    a.add_col_box("col_grip", (0,0,.017), (.018,.018,.034))
    a.add_extruded_polygon("blade", [(-.006,.007),(.006,.007),(0,.019)], .002,.004,nylon,bevel=.0003)
    convex(a,"col_blade",[(x,y,z) for x,y in [(-.006,.007),(.006,.007),(0,.019)] for z in (.002,.004)])
    return export(a)
