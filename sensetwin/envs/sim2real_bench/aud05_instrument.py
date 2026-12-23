"""530 mm AODSK soprano, its padded neck cradle and a passive geared tuner."""

from functools import lru_cache
import math

import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics
from .aud05_body import HOLE_Y as HOLE_Y, TOP as TOP, body
from .aud05_accessories import neck_rest as neck_rest, pick as pick

from .aud01_props import convex, export, surface, textured
from .aud05_law import POST, RADIUS, STRING_X
from .aud05_neck import neck, frets
from .mesh_kit import MeshAsset
from .sim26_common import add_vis_cylinder

STRING_Z = 0.065
PEG = (-0.041, -0.219, 0.052)  # Installed pose, neck towards RobotRight.
REST_Y = 0.107


@lru_cache(None)
def instrument():
    a = MeshAsset("Soundbox", mass_kg=0.36)
    wood = textured(a, "mahogany", (0.52, 0.25, 0.12), 0.61)
    rose = a.mat("rosewood", (0.079, 0.044, 0.035), roughness=0.65)
    steel = a.mat(
        "nickel_silver", (0.87, 0.87, 0.84), roughness=0.30, metallic=0.65
    )
    ivory = a.mat("carbon_and_nut", (0.90, 0.87, 0.78), roughness=0.39)
    etch = a.mat("laser_etch", (0.115, 0.044, 0.018), roughness=0.80)
    body(a, wood, etch)
    neck(a, wood, rose, ivory)
    frets(a, steel, rose, ivory)
    headstock(a, steel, ivory)
    return assemble(a)


def headstock(a, steel, ivory):
    black = a.mat("black_ebonite", (0.027, 0.024, 0.022), roughness=0.53)

    for note, xpos, post_y, radius in [
        ("G", -0.015, 0.219, 0.00044),
        ("C", -0.005, 0.253, 0.00057),
        ("E", 0.005, 0.253, 0.00049),
        ("A", STRING_X, 0.219, RADIUS),
    ]:
        side = math.copysign(1, xpos)
        post = side * 0.014

        add_vis_cylinder(
            a,
            "chrome_post_" + note,
            (post, post_y, 0.059),
            POST,
            0.015,
            steel,
        )
        add_vis_cylinder(
            a, "washer_" + note, (post, post_y, 0.0588), 0.0049, 0.0015, steel
        )
        if note == "A":
            string(a, xpos, post, post_y, side, radius, ivory)
        a.add_beveled_box(
            "gear_" + note,
            (side * 0.019, post_y, 0.042),
            (0.016, 0.020, 0.012),
            steel,
            bevel=0.002,
        )
        add_vis_cylinder(
            a,
            "worm_" + note,
            (side * 0.030, post_y, 0.052),
            0.0027,
            0.017,
            steel,
            euler_deg=(0, 90, 0),
        )
        idle_button(a, note, side, post_y, black)


def idle_button(a, note, side, post_y, black):
    if note != "A":
        pts = button_shell(
            a, "button_" + note, (side * 0.041, post_y, 0.052), black,
            slim=note == "E",
        )
        convex(a, "button_col_" + note, pts)


def string(a, xpos, post, post_y, side, radius, ivory):
    tie_x = 1.16 * xpos
    note = "A"
    path = [
        (tie_x, -0.187, 0.0608),
        (tie_x, -0.181, 0.0627),
        (tie_x, -0.176, STRING_Z),
        (xpos, 0.161, STRING_Z),
        (post + side * 0.0022, post_y, 0.0638),
    ]
    a.add_tube_sweep("nylon_" + note, path, radius, ivory, segments=12)
    loop = [
        (
            tie_x + 0.0013 * math.cos(t),
            -0.186 + 0.0012 * math.sin(t),
            0.0617 + 0.0014 * math.sin(t),
        )
        for t in np.linspace(0, 2 * math.pi, 20, endpoint=False)
    ]
    a.add_tube_sweep(
        "bridge_tie_" + note,
        loop,
        radius,
        ivory,
        segments=10,
        closed_loop=True,
    )
    winding = [
        (
            post + 0.0031 * math.cos(t),
            post_y + 0.0031 * math.sin(t),
            0.0623 + t * 0.00016,
        )
        for t in np.linspace(0, 3 * math.pi, 35)
    ]
    a.add_tube_sweep("winding_" + note, winding, radius, ivory, segments=9)


GRIP_SIZE = (0.012, 0.012, 0.021)


def button_shell(asset, name, center, material, slim=False):
    # Rounded face with a shallow waist on the inner edge of the kidney.
    t = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    profile = np.stack(
        (
            0.008 * np.cos(t) * (1 - 0.19 * np.sin(t)),
            0.011 * np.sin(t) - 0.0018 * np.cos(2 * t),
        ),
        axis=1,
    )
    if slim:
        profile -= (profile.max(axis=0) + profile.min(axis=0)) / 2
        profile *= GRIP_SIZE[1:] / np.ptp(profile, axis=0)
    pts = [
        (center[0] + x, center[1] + y * scale, center[2] + z * scale)
        for x, scale in [
            (-0.006, 0.72),
            (-0.004, 0.95),
            (0, 1),
            (0.004, 0.95),
            (0.006, 0.72),
        ]
        for y, z in profile
    ]
    faces = [
        (
            k * 40 + i,
            k * 40 + (i + 1) % 40,
            (k + 1) * 40 + (i + 1) % 40,
            (k + 1) * 40 + i,
        )
        for k in range(4)
        for i in range(40)
    ]
    faces += [tuple(reversed(range(40))), tuple(range(160, 200))]
    surface(asset, name, pts, faces, material, double_sided=True)
    return pts


def assemble(a):
    for group in ("Visual", "Collision"):
        xf = UsdGeom.Xformable(a.stage.GetPrimAtPath(f"{a.root_path}/{group}"))
        xf.AddRotateZOp().Set(180.0)
    base = export(a)

    button = MeshAsset("Button", mass_kg=0.004)
    black = button.mat("black_ebonite", (0.027, 0.024, 0.022), roughness=0.53)
    button_shell(button, "kidney_button", (0, 0, 0), black, slim=True)
    button.add_col_box("grip_faces", (0, 0, 0), GRIP_SIZE)
    rotor = export(button)
    # Only the worm shaft rotates on the anchored articulation.
    from pxr import Usd

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/SingleStringUkulele")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    body = UsdGeom.Xform.Define(stage, root.GetPath().AppendChild("Soundbox"))
    body.GetPrim().GetReferences().AddReference(base)
    rotor_link = UsdGeom.Xform.Define(
        stage, root.GetPath().AppendChild("Button")
    )
    rotor_link.GetPrim().GetReferences().AddReference(rotor)
    rotor_link.AddTranslateOp().Set(Gf.Vec3d(*PEG))
    anchor = UsdPhysics.FixedJoint.Define(
        stage, root.GetPath().AppendChild("Anchor")
    )
    anchor.CreateBody1Rel().SetTargets([body.GetPath()])
    joint = UsdPhysics.RevoluteJoint.Define(
        stage, root.GetPath().AppendChild("WormShaft")
    )
    joint.CreateAxisAttr("X")
    joint.CreateBody0Rel().SetTargets([body.GetPath()])
    joint.CreateBody1Rel().SetTargets([rotor_link.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*PEG))
    joint.CreateLowerLimitAttr(-155.0)
    joint.CreateUpperLimitAttr(155.0)
    from types import SimpleNamespace

    return export(
        SimpleNamespace(root_name="SingleStringUkulele", stage=stage)
    )
