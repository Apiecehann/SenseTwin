"""USD water material, lighting and topology."""

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

MAX_WATER_TRIS = 262144
MAX_WATER_VERTS = MAX_WATER_TRIS * 3
WATER_PRIM_PATH = "/World/envs/env_0/PourWaterSurface"


def bounces(stage):
    for prim in stage.Traverse():
        p_str = str(prim.GetPath())
        if "RenderProduct" in p_str or p_str == "/Render/Scene":
            prim.CreateAttribute(
                "omni:rtx:pt:limits:maxBounces", Sdf.ValueTypeNames.UInt
            ).Set(12)
            prim.CreateAttribute(
                "omni:rtx:rtpt:maxBounces", Sdf.ValueTypeNames.UInt
            ).Set(12)
            prim.CreateAttribute(
                "omni:rtx:rtpt:maxSpecularAndTransmissionBounces",
                Sdf.ValueTypeNames.UInt,
            ).Set(12)


def lights(stage):
    dome = UsdLux.DomeLight.Get(stage, "/World/Light")
    if dome:
        dome.CreateSpecularAttr(1.0)

    for lname, pos, target, size, inten, diff_s, spec_s, col in (
        (
            "WaterOverheadSoftbox",
            (0.48, -0.02, 0.86),
            (0.48, -0.02, 0.05),
            (0.90, 0.90),
            1850.0,
            0.32,
            1.5,
            (0.97, 0.99, 1.00),
        ),
        (
            "WaterBackLeftRefract",
            (-0.05, 0.48, 0.44),
            (0.48, 0.06, 0.14),
            (0.95, 0.75),
            1450.0,
            0.12,
            1.6,
            (0.95, 0.98, 1.00),
        ),
        (
            "WaterBackRightRefract",
            (0.12, -0.56, 0.46),
            (0.48, 0.02, 0.14),
            (0.85, 0.70),
            1150.0,
            0.10,
            1.4,
            (0.96, 0.99, 1.00),
        ),
    ):
        lp = f"/World/envs/env_0/LabStudio/{lname}"
        rl = UsdLux.RectLight.Define(stage, lp)
        rl.CreateWidthAttr(float(size[0]))
        rl.CreateHeightAttr(float(size[1]))
        rl.CreateIntensityAttr(float(inten))
        rl.CreateDiffuseAttr(float(diff_s))
        rl.CreateSpecularAttr(float(spec_s))
        rl.CreateColorAttr(Gf.Vec3f(*col))
        rl.GetPrim().CreateAttribute(
            "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool
        ).Set(False)
        xf = UsdGeom.Xformable(rl.GetPrim())
        xf.ClearXformOpOrder()
        p_v = Gf.Vec3d(*pos)
        t_v = Gf.Vec3d(*target)
        xf.AddTranslateOp().Set(p_v)
        xf.AddOrientOp().Set(
            Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, -1), t_v - p_v).GetQuat())
        )


def author_omniglass_water_prim(stage):
    bounces(stage)
    lights(stage)
    world_prim = stage.GetPrimAtPath("/World")
    if world_prim.IsValid():
        world_prim.CreateAttribute(
            "osl:rtx:transmissionBounces", Sdf.ValueTypeNames.Int
        ).Set(12)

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
    mesh.CreateDoubleSidedAttr(False)
    mesh.CreateExtentAttr(
        np.array([[-0.5, -0.8, -2.5], [1.2, 0.8, 1.0]], dtype=np.float32)
    )
    UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
        "doNotCastShadows", Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant
    ).Set(True)

    mat_path = WATER_PRIM_PATH + "Material"
    mat = UsdShade.Material.Define(stage, mat_path)

    preview = UsdShade.Shader.Define(stage, mat_path + "/Surface")
    preview.CreateIdAttr("UsdPreviewSurface")
    preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.985, 0.995, 1.0)
    )
    preview.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.018)
    preview.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    preview.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.08)
    preview.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.333)
    mat.CreateSurfaceOutput().ConnectToSource(
        preview.ConnectableAPI(), "surface"
    )

    glass = UsdShade.Shader.Define(stage, mat_path + "/Glass")
    glass.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
    glass.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    glass.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.94, 0.985, 1.0)
    )
    glass.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.333)
    glass.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(
        0.022
    )
    glass.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(False)
    out_tok = glass.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for term in ("surface", "volume", "displacement"):
        mat.CreateOutput(
            "mdl:" + term, Sdf.ValueTypeNames.Token
        ).ConnectToSource(out_tok)

    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
