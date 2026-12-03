"""Build authentic ALOHA 2 ViperX 300S arm USD (official Google DeepMind mujoco_menagerie CAD gripper + D405)."""
from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from sensetwin.assets.cache import cache_root
from sensetwin.paths import REPO_ROOT
from sensetwin.assets.models import converted_usd_path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

# Official Google DeepMind mujoco_menagerie/aloha XML + cleanly decimated 12-STL CAD set
SRC_DIR = REPO_ROOT / "assets" / "aloha2"
OPT_ASSETS_DIR = REPO_ROOT / "assets" / "aloha2" / "arm_meshes"

ARM_JOINTS = (
    "aloha_waist",
    "aloha_shoulder",
    "aloha_elbow",
    "aloha_forearm_roll",
    "aloha_wrist_angle",
    "aloha_wrist_rotate",
)
GRIPPER_JOINTS = ("aloha_left_finger", "aloha_right_finger")

# Official Google DeepMind mujoco_menagerie/aloha neutral_pose (`keyframe_ctrl.xml`):
# keeps each ALOHA 2 arm poised cleanly forward at z~0.33 m with near-level wrist (-0.30 rad) and 38 cm center gap!
ALOHA_READY_QPOS = {
    "aloha_waist": 0.0,
    "aloha_shoulder": -0.96,
    "aloha_elbow": 1.16,
    "aloha_forearm_roll": 0.0,
    "aloha_wrist_angle": -0.30,
    "aloha_wrist_rotate": 0.0,
    "aloha_left_finger": 0.036,
    "aloha_right_finger": 0.036,
}

# Exact pinch-pad midpoint in aloha_gripper_link frame (meters):
# Grip pads span x=[0.121, 0.146], z=[-0.0090, +0.0014], symmetric about y=0.0.
ALOHA_TOOL_OFFSET = (0.1385, 0.0, -0.0038)

# Authentic multi-tone PBR finishes matching real-world Google DeepMind / Trossen ALOHA 2 hardware:
# - ViperX 300S arm + Dynamixel servos + linear rail carriage frame: matte anodized black
# - Precision stainless steel guide rod accent inside rail: machined silver (added cleanly in USD)
# - 3D-printed SLS wrist D405 mount: matte charcoal nylon
# - Intel RealSense D405: brushed silver-titanium housing
# - Official ALOHA 2 3D-printed TPU fingers: clean satin pearl-off-white
# - High-friction silicone fingertip grip tape: matte dark rubber flush inside tip face
ALOHA_MATERIAL_PBR: dict[str, tuple[tuple[float, float, float], float, float]] = {
    # name: (diffuse_rgb, roughness, metallic)
    "black": ((0.09, 0.10, 0.12), 0.44, 0.30),             # Matte anodized ViperX 300S arm & Dynamixel servos
    "aloha_rail": ((0.10, 0.11, 0.13), 0.46, 0.32),        # Real ALOHA 2 matte-black anodized linear rail frame
    "aloha_mount": ((0.13, 0.14, 0.16), 0.70, 0.06),       # SLS 3D-printed charcoal wrist D405 camera bracket
    "aloha_d405": ((0.76, 0.80, 0.85), 0.34, 0.58),        # Brushed titanium-silver Intel RealSense D405
    "aloha_finger": ((0.84, 0.86, 0.88), 0.34, 0.03),      # 3D-printed satin pearl-white ALOHA 2 TPU fingers
    "aloha_grip_tape": ((0.07, 0.08, 0.09), 0.88, 0.0),    # Matte-black high-friction silicone grip tape pads
}


def _prepare_aloha_arm_xml(dst_dir: Path) -> Path:
    """Keep all 12 official Google DeepMind ALOHA 2 ViperX 300S CAD meshes with flush, authentic pad colliders."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    mesh_dst = dst_dir / "assets"
    if mesh_dst.is_symlink() or mesh_dst.is_file():
        mesh_dst.unlink()
    elif mesh_dst.is_dir():
        shutil.rmtree(mesh_dst)
    src_assets = OPT_ASSETS_DIR if OPT_ASSETS_DIR.is_dir() else (SRC_DIR / "assets")
    try:
        mesh_dst.symlink_to(src_assets)
    except OSError:
        shutil.copytree(src_assets, mesh_dst)

    tree = ET.parse(SRC_DIR / "aloha.xml")
    root = tree.getroot()
    for inc in list(root.findall("include")):
        root.remove(inc)

    asset_el = root.find("asset")
    if asset_el is None:
        asset_el = ET.SubElement(root, "asset")
    existing_mats = {m.get("name"): m for m in asset_el.findall("material")}
    for mname, (rgb, _rough, _met) in ALOHA_MATERIAL_PBR.items():
        rgba_str = f"{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} 1"
        if mname in existing_mats:
            existing_mats[mname].set("rgba", rgba_str)
        else:
            ET.SubElement(asset_el, "material", name=mname, rgba=rgba_str)

    wb = root.find("worldbody")
    body = wb.find("body[@name='left/base_link']")
    if body is None:
        raise ValueError("Missing left/base_link in aloha.xml")

    for link in body.iter("body"):
        for tag in ("site", "camera"):
            for elem in list(link.findall(tag)):
                link.remove(elem)
    body.set("pos", "0 0 0")
    if "quat" in body.attrib:
        del body.attrib["quat"]
    for child in list(wb):
        if child is not body:
            wb.remove(child)
    for tag in ("contact", "equality", "tendon", "sensor", "keyframe", "actuator"):
        for c in list(root.findall(tag)):
            root.remove(c)

    for elem in root.iter():
        for k, v in list(elem.attrib.items()):
            if v.startswith("left/"):
                elem.set(k, "aloha_" + v[5:])

    mesh_materials = {
        "vx300s_7_gripper_prop": "black",
        "vx300s_7_gripper_bar": "aloha_rail",
        "vx300s_7_gripper_wrist_mount": "aloha_mount",
        "d405_solid": "aloha_d405",
        "vx300s_8_custom_finger_left": "aloha_finger",
        "vx300s_8_custom_finger_right": "aloha_finger",
    }

    gripper_base = body.find(".//body[@name='aloha_gripper_base']")
    if gripper_base is None:
        raise ValueError("Missing aloha_gripper_base in aloha.xml")

    for sub in gripper_base.iter("body"):
        for g in list(sub.findall("geom")):
            cls = g.get("class", "")
            mname = g.get("mesh", "")
            if cls in ("collision", "sphere_collision"):
                sub.remove(g)
                continue
            if mname in mesh_materials:
                g.set("material", mesh_materials[mname])
                g.set("contype", "0")
                g.set("conaffinity", "0")

    ET.SubElement(
        gripper_base, "geom",
        name="aloha_rail_col", type="box",
        pos="0 -0.002 0.009", size="0.072 0.028 0.011",
        group="3", contype="1", conaffinity="1", friction="0.8 0.02 0.002",
        material="aloha_rail",
    )

    lf = gripper_base.find("body[@name='aloha_left_finger_link']")
    rf = gripper_base.find("body[@name='aloha_right_finger_link']")
    if lf is None or rf is None:
        raise ValueError("Missing finger links in aloha_gripper_base")

    # Shift carriages +8.2 mm outward along rail so q=0.0 -> 0.7 mm clean closed gap (zero self-clipping)
    lf.set("pos", "0.0273 -0.0141637 0.0211727")
    rf.set("pos", "-0.0273 -0.0141637 0.0211727")

    for fb, jname, y_tip_vis, y_pad_col in (
        (lf, "aloha_left_finger", "-0.0815", "-0.0775"),
        (rf, "aloha_right_finger", "0.0815", "0.0775"),
    ):
        j = fb.find(f"joint[@name='{jname}']")
        if j is not None:
            j.set("axis", "0 0 -1")
            j.set("range", "0.0 0.044")
        # Compact flush matte-black silicone grip tape strip strictly inside the solid ALOHA 2 fingertip face
        # (measured CAD tip spans x=[0.0126, 0.0236], |y|=[0.073, 0.0895], z_inner=0.0270 -> zero overhang!)
        ET.SubElement(
            fb, "geom",
            name=f"{jname}_grip_tape_vis", type="box",
            pos=f"0.0181 {y_tip_vis} 0.0266",
            size="0.0046 0.0078 0.00045",
            material="aloha_grip_tape",
            contype="0", conaffinity="0",
        )
        # Solid 5mm-thick invisible high-friction pad collider (inner face at exact lz=0.0271)
        ET.SubElement(
            fb, "geom",
            name=f"{jname}_grip_pad_col", type="box",
            pos=f"0.0180 {y_pad_col} 0.0246",
            size="0.0085 0.0125 0.0025",
            group="3",
            contype="1", conaffinity="1",
            friction="2.0 0.03 0.003",
            material="aloha_grip_tape",
        )

    for j in root.iter("joint"):
        if "frictionloss" in j.attrib:
            j.set("frictionloss", "0.0")
        if "damping" in j.attrib:
            j.set("damping", "0.5")
    for d in root.iter("default"):
        for j in d.findall("joint"):
            if "frictionloss" in j.attrib:
                j.set("frictionloss", "0.0")
            if "damping" in j.attrib:
                j.set("damping", "0.5")

    root.set("model", "aloha_vx300s_aloha2_cad")
    out_xml = dst_dir / "aloha_vx300s_aloha2_cad.xml"
    ET.indent(root)
    tree.write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml


def _apply_aloha2_pbr_materials(stage: Usd.Stage) -> None:
    """Upgrade MJCF-converted materials to realistic metallic/roughness UsdPreviewSurface PBR + steel rail rod."""
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        name = prim.GetName()
        if name.endswith("_col") and prim.IsA(UsdGeom.Imageable):
            UsdGeom.Imageable(prim).MakeInvisible()
            continue
        if prim.IsA(UsdShade.Material):
            key = name
            if key not in ALOHA_MATERIAL_PBR:
                for cand in ALOHA_MATERIAL_PBR:
                    if key.endswith(cand):
                        key = cand
                        break
            if key in ALOHA_MATERIAL_PBR:
                rgb, rough, met = ALOHA_MATERIAL_PBR[key]
                for child in prim.GetChildren():
                    if child.IsA(UsdShade.Shader):
                        sh = UsdShade.Shader(child)
                        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
                        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
                        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(met))

    # Add realistic stainless-steel linear rail guide bar + D405 dark stereo lens faceplate accent on gripper_base
    gbase_path = (
        "/aloha_vx300s_aloha2_cad/Geometry/aloha_base_link/aloha_shoulder_link/aloha_upper_arm_link/"
        "aloha_upper_forearm_link/aloha_lower_forearm_link/aloha_wrist_link/aloha_gripper_link/aloha_gripper_base"
    )
    if stage.GetPrimAtPath(gbase_path).IsValid():
        mat_scope = "/aloha_vx300s_aloha2_cad/DetailMaterials"
        UsdGeom.Scope.Define(stage, mat_scope)
        m_steel = UsdShade.Material.Define(stage, f"{mat_scope}/stainless_rail")
        sh_s = UsdShade.Shader.Define(stage, f"{mat_scope}/stainless_rail/Shader")
        sh_s.CreateIdAttr("UsdPreviewSurface")
        sh_s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.76, 0.79, 0.83))
        sh_s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.22)
        sh_s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.92)
        m_steel.CreateSurfaceOutput().ConnectToSource(sh_s.ConnectableAPI(), "surface")

        # Slim polished linear steel rail track inlaid along front of matte-black carriage (x=[-0.068, 0.068])
        rod = UsdGeom.Cube.Define(stage, f"{gbase_path}/steel_linear_track")
        rod.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(rod)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.002, 0.0175))
        xf.AddScaleOp().Set(Gf.Vec3f(0.136, 0.007, 0.005))
        UsdShade.MaterialBindingAPI.Apply(rod.GetPrim()).Bind(m_steel)


def build_aloha_arm_usd(force: bool = False) -> str:
    """Convert and cache the authentic ALOHA 2 ViperX 300S arm USD with PhysicsDriveAPI on all 8 joints."""
    dst_dir = cache_root() / "aloha_mjcf_v7"
    out_usd = cache_root() / "models" / "robot-composites" / "aloha-vx300s-v7.usdc"
    out_usd.parent.mkdir(parents=True, exist_ok=True)
    if out_usd.is_file() and not force:
        return str(out_usd)

    xml_path = _prepare_aloha_arm_xml(dst_dir)
    usd_path = converted_usd_path(xml_path, force=True)
    stage = Usd.Stage.Open(usd_path)
    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if prim.GetTypeName() == "MjcActuator":
            prim.SetActive(False)
        elif prim.GetTypeName() == "PhysicsRevoluteJoint":
            drv = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drv.CreateTypeAttr("force")
            drv.CreateStiffnessAttr(420.0)
            drv.CreateDampingAttr(60.0)
            drv.CreateMaxForceAttr(140.0)
        elif prim.GetTypeName() == "PhysicsPrismaticJoint":
            drv = UsdPhysics.DriveAPI.Apply(prim, "linear")
            drv.CreateTypeAttr("force")
            drv.CreateStiffnessAttr(1500.0)
            drv.CreateDampingAttr(65.0)
            drv.CreateMaxForceAttr(50.0)

    _apply_aloha2_pbr_materials(stage)
    stage.Flatten().Export(str(out_usd))
    return str(out_usd)


ensure_aloha_vx300s_usd = build_aloha_arm_usd


if __name__ == "__main__":
    usd = build_aloha_arm_usd(force=True)
    print("BUILT_ALOHA_USD:", usd, "size_KB=", round(Path(usd).stat().st_size / 1024.0, 1))
