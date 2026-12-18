"""An oak cabinet carcass, clipped-edge leaf and passive right-hand hinge."""

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from .d01_wood import HERE, convex_copy, finish, panel
from .mesh_kit import MeshAsset

PIVOT = (-0.150, -0.132, 0.0)
BAR = (-0.029, 0.240, 0.179)


def generate():
    b = MeshAsset("Case", mass_kg=3.1)
    wood = finish(b, "oak")
    for name, z in (("floor", 0.008), ("roof", 0.292)):
        panel(b, name, (0, 0, z), (0.300, 0.300, 0.016), wood)
    for name, y in (("left", 0.142), ("right", -0.142)):
        panel(b, name, (0, y, 0.150), (0.300, 0.016, 0.268), wood)
    panel(b, "back", (0.146, 0, 0.150), (0.008, 0.268, 0.268), wood)
    d = MeshAsset("Leaf", mass_kg=0.66)
    grain = finish(d, "oak")
    black = d.mat("anodized_black", (0.115, 0.12, 0.13), roughness=0.35, metallic=0.72)
    face = [(0, 0.018), (0.249, 0.018), (0.264, 0.032), (0.264, 0.254), (0.252, 0.282), (0, 0.282)]
    leaf = d.add_extruded_polygon("door", face, 0, 0.012, grain, bevel=0.0007, euler_deg=(90, 0, 90))
    convex_copy(d, leaf, "door")
    # The stamped backplate and pull share their free-side mounting line.
    plate = []
    for corner in range(4):
        phi = corner * np.pi / 2
        sy, sz = np.sign([np.cos(phi + 0.78), np.sin(phi + 0.78)])
        for a in np.linspace(phi, phi + np.pi / 2, 7):
            plate.append(
                (0.240 + 0.0165 * sy + 0.0035 * np.cos(a), 0.150 + 0.0965 * sz + 0.0035 * np.sin(a))
            )
    faceplate = d.add_extruded_polygon(
        "backplate", plate, -0.003, 0.0, black, bevel=0.00035, euler_deg=(90, 0, 90)
    )
    convex_copy(d, faceplate, "backplate_col")
    # A flat aluminium strap rounds each bend into a straight central grip.
    # Each bend is a separate convex contact, leaving the aperture unobstructed.
    for name, sign in (("upper", 1), ("lower", -1)):
        zc = 0.150 + sign * 0.055
        outline = [(-0.002, zc + sign * 0.012)]
        for a in np.linspace(0, np.pi / 2, 11):
            outline.append((-0.021 - 0.012 * np.sin(a), zc + sign * 0.012 * np.cos(a)))
        for a in np.linspace(np.pi / 2, 0, 11):
            outline.append((-0.021 - 0.004 * np.sin(a), zc + sign * 0.004 * np.cos(a)))
        outline.append((-0.002, zc + sign * 0.004))
        bend = d.add_extruded_polygon(
            name,
            outline,
            -0.008,
            0.008,
            black,
            bevel=0.0006,
            center=(0, 0.240, 0),
            euler_deg=(90, 0, 0),
        )
        convex_copy(d, bend, name + "_col")
    panel(d, "grip", (-0.029, 0.240, 0.150), (0.008, 0.016, 0.110), black, 0.00075)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/OakCabinet").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    for a in (b, d):
        Sdf.CopySpec(
            a.stage.GetRootLayer(),
            a.root.GetPath(),
            stage.GetRootLayer(),
            root.GetPath().AppendChild(a.root_name),
        )
    case = "/OakCabinet/Case"
    door = "/OakCabinet/Leaf"
    UsdGeom.Xform(stage.GetPrimAtPath(door)).AddTranslateOp().Set(Gf.Vec3d(*PIVOT))
    anchor = UsdPhysics.FixedJoint.Define(stage, "/OakCabinet/Anchor")
    anchor.CreateBody1Rel().SetTargets([case])
    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/OakCabinet/SideHinge")
    hinge.CreateBody0Rel().SetTargets([case])
    hinge.CreateBody1Rel().SetTargets([door])
    hinge.CreateLocalPos0Attr(Gf.Vec3f(*PIVOT))
    hinge.CreateLocalPos1Attr(Gf.Vec3f(0))
    hinge.CreateAxisAttr("Z")
    hinge.CreateLowerLimitAttr(0)
    hinge.CreateUpperLimitAttr(102)
    hinge.GetPrim().CreateAttribute("newton:friction", Sdf.ValueTypeNames.Float).Set(0.025)
    stage.GetRootLayer().Export(str(HERE / "d04_cabinet.usdc"))


if __name__ == "__main__":
    generate()
