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
    "aloha_finger": ((0.095, 0.100, 0.110), 0.44, 0.28),   # Sleek matte-black non-tactile parallel fingers
    "aloha_grip_tape": ((0.07, 0.08, 0.09), 0.88, 0.0),    # Matte-black high-friction silicone grip tape pads
}


def _add_gripper_hulls(assets, link, visual, mesh_dir, hull_dir):
    """Clip the installed CAD in link coordinates and convexify each structural section."""
    import numpy as np
    import trimesh
    from scipy.spatial.transform import Rotation

    name = visual.get("mesh")
    mesh = trimesh.load_mesh(mesh_dir / (name + ".stl"))
    quat = np.fromstring(visual.get("quat"), sep=" ")
    pos = np.fromstring(visual.get("pos"), sep=" ")
    mesh.vertices = Rotation.from_quat(np.roll(quat, -1)).apply(mesh.vertices) + pos

    def clip(part, axis, value, sign):
        normal = np.eye(3)[axis]
        return part.slice_plane(normal * value, normal * sign)

    if name == "d405_solid":
        # Shift invisible physics hull +14 mm in +Y_gbase and +19 mm in +Z_gbase to match compact PiperD435Rig!
        mesh.vertices = mesh.vertices + np.array([0.0, 0.014, 0.019])
        sections = [mesh]
    elif name.endswith("wrist_mount"):
        mesh.vertices = mesh.vertices + np.array([0.0, 0.012, 0.012])
        # The tapered stem and two sides of the camera cradle are distinct.
        sections = [clip(mesh, 1, -0.065, 1)]
        cup = clip(mesh, 1, -0.065, -1)
        sections.extend([clip(cup, 0, -0.020, -1), clip(cup, 0, 0.020, 1),
                         clip(clip(cup, 0, -0.020, 1), 0, 0.020, -1)])
    else:
        forward = -1 if name.endswith("left") else 1
        shoulder = forward * 0.020
        fork = clip(mesh, 1, shoulder, forward)
        # The arm forks into two struts. Preserve the gap and leave the last
        # 25 mm of the inner pinch surface to the calibrated silicone pad.
        mid = clip(fork, 1, forward * 0.065, -forward)
        tip = clip(fork, 1, forward * 0.065, forward)
        sections = [clip(mesh, 1, shoulder, -forward), clip(mid, 0, 0.015, -1),
                    clip(mid, 0, 0.015, 1), clip(tip, 2, 0.0265, -1)]
    for index, section in enumerate(sections):
        hull = section.convex_hull
        label = f"{name}_{index}_col"
        hull_dir.mkdir(exist_ok=True)
        filename = hull_dir / (label + ".stl")
        hull.export(filename)
        ET.SubElement(assets, "mesh", name=label, file=str(filename.resolve()))
        ET.SubElement(link, "geom", name=label, type="mesh", mesh=label, group="3",
                      mass="0", contype="1", conaffinity="1", friction="0.8 0.02 0.002")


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
                if mname in ("vx300s_7_gripper_wrist_mount", "d405_solid",
                             "vx300s_8_custom_finger_left", "vx300s_8_custom_finger_right"):
                    _add_gripper_hulls(asset_el, sub, g, src_assets, dst_dir / "hulls")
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

        # AgileX PiPER two-tone arm styling: machined gunmetal-silver structural upper arm & forearm links
        m_piper_silver = UsdShade.Material.Define(stage, f"{mat_scope}/piper_gunmetal_silver")
        sh_ps = UsdShade.Shader.Define(stage, f"{mat_scope}/piper_gunmetal_silver/Shader")
        sh_ps.CreateIdAttr("UsdPreviewSurface")
        sh_ps.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.46, 0.48, 0.51))
        sh_ps.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.32)
        sh_ps.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.76)
        m_piper_silver.CreateSurfaceOutput().ConnectToSource(sh_ps.ConnectableAPI(), "surface")

        for prim in Usd.PrimRange(stage.GetPseudoRoot()):
            nm = prim.GetName()
            if prim.IsA(UsdGeom.Mesh) and not nm.endswith("_col"):
                if nm.startswith("vx300s_3_upper_arm") or nm.startswith("vx300s_4_upper_forearm"):
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(m_piper_silver)

        # Hide old enclosed black shroud + plain block `d405_solid` visuals (keeping `_col` physics hulls intact!)
        for old_vis in ("vx300s_7_gripper_wrist_mount", "d405_solid"):
            op = stage.GetPrimAtPath(f"{gbase_path}/{old_vis}")
            if op.IsValid() and op.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(op).MakeInvisible()

        # Build authentic Lab Off-White 3D-Printed Wrist Saddle + Right-Wrap Hood + Brushed-Silver RealSense D435
        import math
        import numpy as np
        import trimesh

        def _def_mat(mname: str, rgb: tuple[float, float, float], rough: float, metal: float, coat: float = 0.0):
            mm = UsdShade.Material.Define(stage, f"{mat_scope}/{mname}")
            ss = UsdShade.Shader.Define(stage, f"{mat_scope}/{mname}/Shader")
            ss.CreateIdAttr("UsdPreviewSurface")
            ss.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            ss.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
            ss.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metal))
            if coat > 0.0:
                ss.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(coat))
                ss.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.06)
            mm.CreateSurfaceOutput().ConnectToSource(ss.ConnectableAPI(), "surface")
            return mm

        m_white_brk = _def_mat("white_3dp_bracket", (0.54, 0.55, 0.57), 0.66, 0.02)
        m_d435_silv = _def_mat("d435_anodized_silver", (0.64, 0.67, 0.71), 0.26, 0.84)
        m_d435_glas = _def_mat("d435_front_glass", (0.015, 0.017, 0.022), 0.06, 0.12, coat=0.95)
        m_d435_barl = _def_mat("d435_lens_barrel", (0.040, 0.044, 0.052), 0.38, 0.45)
        m_d435_lens = _def_mat("d435_ar_optics", (0.030, 0.105, 0.225), 0.04, 0.35, coat=1.0)

        rig_root = f"{gbase_path}/PiperD435Rig"
        UsdGeom.Xform.Define(stage, rig_root)

        # Compact occlusion-free wrist eye=(0, -0.078, +0.011) -> lookat=(0, -0.006, +0.118):
        # Note: -Y_gbase (+Z_link) is TRUE DORSAL TOP away from wrist! Set +y_cam = outward dorsal top,
        # and +x_cam = cross(y_cam, z_cam) = (-1, 0, 0)_gbase (+Y_link = left side of wrist; det(R_cam)=+1).
        z_cam = np.array([0.0, 0.072, 0.107], dtype=np.float64)
        z_cam /= np.linalg.norm(z_cam)
        y_cam = np.array([0.0, -z_cam[2], z_cam[1]], dtype=np.float64)
        x_cam = np.cross(y_cam, z_cam)  # [-1, 0, 0] in gbase (+x_cam = left exposed silver end, -x_cam = right white-hood end)
        R_cam = np.column_stack([x_cam, y_cam, z_cam])
        p_glass = np.array([0.0, -0.078, 0.011], dtype=np.float64) - 0.0028 * z_cam

        def _stadium_ring(w: float, h: float, n_semi: int = 16) -> list[tuple[float, float]]:
            r = h * 0.5
            cx = max(0.0, w * 0.5 - r)
            pts = []
            for a in np.linspace(-math.pi * 0.5, math.pi * 0.5, n_semi, endpoint=False):
                pts.append((cx + r * math.cos(a), r * math.sin(a)))
            for a in np.linspace(math.pi * 0.5, math.pi * 1.5, n_semi, endpoint=False):
                pts.append((-cx + r * math.cos(a), r * math.sin(a)))
            return pts

        def _stadium_prism(w: float, h: float, z0: float, z1: float, n_semi: int = 16) -> trimesh.Trimesh:
            ring = _stadium_ring(w, h, n_semi)
            m = len(ring)
            verts = [[x, y, z0] for x, y in ring] + [[x, y, z1] for x, y in ring] + [[0.0, 0.0, z0], [0.0, 0.0, z1]]
            c0, c1 = 2 * m, 2 * m + 1
            faces = []
            for i in range(m):
                j = (i + 1) % m
                faces.append([c0, j, i])
                faces.append([c1, m + i, m + j])
                faces.append([i, j, m + j])
                faces.append([i, m + j, m + i])
            return trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int32), process=False)

        def _stadium_bezel_rim(w_out: float, h_out: float, w_in: float, h_in: float, z0: float, z1: float, n_semi: int = 16) -> trimesh.Trimesh:
            ro = _stadium_ring(w_out, h_out, n_semi)
            ri = _stadium_ring(w_in, h_in, n_semi)
            m = len(ro)
            verts = (
                [[x, y, z0] for x, y in ro]
                + [[x, y, z1] for x, y in ro]
                + [[x, y, z0] for x, y in ri]
                + [[x, y, z1] for x, y in ri]
            )
            faces = []
            for i in range(m):
                j = (i + 1) % m
                # outer wall
                faces.append([i, j, m + j])
                faces.append([i, m + j, m + i])
                # inner wall (inward facing)
                faces.append([2 * m + j, 2 * m + i, 3 * m + j])
                faces.append([2 * m + i, 3 * m + i, 3 * m + j])
                # front z1 annular face
                faces.append([m + i, m + j, 3 * m + j])
                faces.append([m + i, 3 * m + j, 3 * m + i])
                # back z0 annular face
                faces.append([j, i, 2 * m + j])
                faces.append([i, 2 * m + i, 2 * m + j])
            return trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int32), process=False)

        def _creased_mesh_data(tm: trimesh.Trimesh, crease_deg: float = 38.0):
            v = np.asarray(tm.vertices, dtype=np.float64)
            f = np.asarray(tm.faces, dtype=np.int32)
            tri_v = v[f]  # (F, 3, 3)
            e1 = tri_v[:, 1] - tri_v[:, 0]
            e2 = tri_v[:, 2] - tri_v[:, 0]
            fn = np.cross(e1, e2)
            fn_len = np.linalg.norm(fn, axis=-1, keepdims=True)
            fn = fn / np.maximum(fn_len, 1e-12)
            flat_v = tri_v.reshape(-1, 3)
            flat_fn = np.repeat(fn, 3, axis=0)
            cos_thr = math.cos(math.radians(crease_deg))
            key = np.round(flat_v * 20000.0).astype(np.int64)
            _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
            out_n = flat_fn.copy()
            buckets: dict[int, list[int]] = {}
            for idx, g in enumerate(inv.tolist()):
                buckets.setdefault(g, []).append(idx)
            for idxs in buckets.values():
                if len(idxs) > 1:
                    sub_fn = flat_fn[idxs]
                    dots = sub_fn @ sub_fn.T
                    avg = (dots >= cos_thr).astype(np.float64) @ sub_fn
                    avg /= np.maximum(np.linalg.norm(avg, axis=-1, keepdims=True), 1e-12)
                    out_n[idxs] = avg
            out_f = np.arange(len(flat_v), dtype=np.int32).reshape(-1, 3)
            return flat_v, out_f, out_n

        def _emit_tm(name: str, tm: trimesh.Trimesh, mat_bind, in_cam_frame: bool = True):
            v, f, n = _creased_mesh_data(tm)
            if in_cam_frame:
                v = v @ R_cam.T + p_glass[None, :]
                n = n @ R_cam.T
            ug = UsdGeom.Mesh.Define(stage, f"{rig_root}/{name}")
            ug.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in v])
            ug.CreateFaceVertexCountsAttr([3] * len(f))
            ug.CreateFaceVertexIndicesAttr(f.reshape(-1).tolist())
            ug.CreateNormalsAttr([Gf.Vec3f(float(nv[0]), float(nv[1]), float(nv[2])) for nv in n])
            ug.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            ug.CreateSubdivisionSchemeAttr("none")
            UsdShade.MaterialBindingAPI.Apply(ug.GetPrim()).Bind(mat_bind)

        # 1. Brushed-Silver D435 stadium body (88 x 25 x 24 mm) + raised front silver perimeter bezel rim
        body_core = _stadium_prism(0.088, 0.025, -0.0242, -0.0012)
        body_rim = _stadium_bezel_rim(0.088, 0.025, 0.0832, 0.0202, -0.0013, 0.0000)
        _emit_tm("D435SilverBody", trimesh.util.concatenate([body_core, body_rim]), m_d435_silv, in_cam_frame=True)

        # 2. Recessed glossy black front optical glass window (sits 1.1 mm inside raised silver bezel)
        front_glass = _stadium_prism(0.0834, 0.0204, -0.0014, -0.0010)
        _emit_tm("D435FrontGlass", front_glass, m_d435_glas, in_cam_frame=True)

        # 3. Four optical stereo/IR/RGB circular lens barrels & AR lenses + TOP cooling vent louvers on exposed silver side (+x_cam)
        barrels, optics = [], []
        for lx, lr in ((-0.030, 0.0039), (-0.015, 0.0045), (0.012, 0.0035), (0.029, 0.0045)):
            ring_b = trimesh.creation.annulus(r_min=lr * 0.72, r_max=lr, height=0.0006, sections=24)
            ring_b.apply_translation([lx, 0.0, -0.0009])
            barrels.append(ring_b)
            disc_l = trimesh.creation.cylinder(radius=lr * 0.72, height=0.0005, sections=24)
            disc_l.apply_translation([lx, 0.0, -0.00095])
            optics.append(disc_l)
        for vx in np.linspace(-0.011, 0.034, 13):
            slot = trimesh.creation.box(extents=[0.0016, 0.0011, 0.013])
            slot.apply_translation([float(vx), 0.0123, -0.0128])
            barrels.append(slot)
        _emit_tm("D435BarrelsAndVents", trimesh.util.concatenate(barrels), m_d435_barl, in_cam_frame=True)
        _emit_tm("D435CoatedOptics", trimesh.util.concatenate(optics), m_d435_lens, in_cam_frame=True)

        # 4. Authentic Lab Off-White 3D-Printed Bracket (IMG_20261209_141438.jpg & 141447.jpg):
        #    - Right-end wraparound stadium cuff (+X_gbase = -x_cam side, x_cam in [-0.0458, -0.014]) hugging ONLY the right third of D435
        #    - Slim mounting lug behind right hood ONLY (leaving exposed left/center D435 rear cleanly brushed silver!)
        r_out, r_in = 0.0141, 0.0123
        cx_l = -(0.088 * 0.5 - 0.0125)  # -0.0315 in cam frame (+0.0315 in gbase = right side of wrist)
        x_cut = -0.014
        ang_s = np.linspace(math.pi * 0.5, math.pi * 1.5, 18)  # CCW from top (-0.014, +r) around left semicircle to bottom (-0.014, -r)
        ro_cuff = [(x_cut, r_out)] + [(cx_l + r_out * math.cos(a), r_out * math.sin(a)) for a in ang_s] + [(x_cut, -r_out)]
        ri_cuff = [(x_cut, r_in)] + [(cx_l + r_in * math.cos(a), r_in * math.sin(a)) for a in ang_s] + [(x_cut, -r_in)]
        mc = len(ro_cuff)
        z_b, z_f = -0.0258, -0.0016
        vc = (
            [[x, y, z_b] for x, y in ro_cuff]
            + [[x, y, z_f] for x, y in ro_cuff]
            + [[x, y, z_b] for x, y in ri_cuff]
            + [[x, y, z_f] for x, y in ri_cuff]
        )
        fc = []
        for i in range(mc - 1):
            j = i + 1
            fc.extend([[i, j, mc + j], [i, mc + j, mc + i]])
            fc.extend([[2 * mc + j, 2 * mc + i, 3 * mc + j], [2 * mc + i, 3 * mc + i, 3 * mc + j]])
            fc.extend([[mc + i, mc + j, 3 * mc + j], [mc + i, 3 * mc + j, 3 * mc + i]])
            fc.extend([[j, i, 2 * mc + j], [i, 2 * mc + i, 2 * mc + j]])
        fc.extend([[0, 2 * mc, 3 * mc], [0, 3 * mc, mc]])
        k = mc - 1
        fc.extend([[k, mc + k, 3 * mc + k], [k, 3 * mc + k, 2 * mc + k]])
        right_hood = trimesh.Trimesh(vertices=np.asarray(vc, dtype=np.float64), faces=np.asarray(fc, dtype=np.int32), process=False)

        # Slim mounting lug ONLY behind the right hood (x_cam in [-0.033, -0.007], leaving >65% of silver D435 back exposed!)
        back_plate = trimesh.creation.box(extents=[0.024, 0.019, 0.0034])
        back_plate.apply_translation([-0.019, -0.002, -0.0256])

        for part_cam in (right_hood, back_plate):
            part_cam.vertices = part_cam.vertices @ R_cam.T + p_glass[None, :]

        # Curved cylindrical saddle arch hugging upper wrist housing (gripper_base frame: y_center=-0.015, z in [-0.033, -0.004])
        ang_arch = np.linspace(math.radians(200.0), math.radians(340.0), 22)
        ra_out, ra_in = 0.0305, 0.0240
        yc_a = -0.015
        za_0, za_1 = -0.033, -0.004
        ro_a = [(ra_out * math.cos(a), yc_a + ra_out * math.sin(a)) for a in ang_arch]
        ri_a = [(ra_in * math.cos(a), yc_a + ra_in * math.sin(a)) for a in ang_arch]
        ma = len(ro_a)
        va = (
            [[x, y, za_0] for x, y in ro_a]
            + [[x, y, za_1] for x, y in ro_a]
            + [[x, y, za_0] for x, y in ri_a]
            + [[x, y, za_1] for x, y in ri_a]
        )
        fa = []
        for i in range(ma - 1):
            j = i + 1
            fa.extend([[i, j, ma + j], [i, ma + j, ma + i]])
            fa.extend([[2 * ma + j, 2 * ma + i, 3 * ma + j], [2 * ma + i, 3 * ma + i, 3 * ma + j]])
            fa.extend([[ma + i, ma + j, 3 * ma + j], [ma + i, 3 * ma + j, 3 * ma + i]])
            fa.extend([[j, i, 2 * ma + j], [i, 2 * ma + i, 2 * ma + j]])
        fa.extend([[0, 2 * ma, 3 * ma], [0, 3 * ma, ma]])
        ka = ma - 1
        fa.extend([[ka, ma + ka, 3 * ma + ka], [ka, 3 * ma + ka, 2 * ma + ka]])
        wrist_saddle = trimesh.Trimesh(vertices=np.asarray(va, dtype=np.float64), faces=np.asarray(fa, dtype=np.int32), process=False)

        # Single clean right-side swept riser neck (matching IMG_20261209_141438.jpg & 141447.jpg!) connecting wrist saddle to right hood
        riser_legs = []
        for lx_leg, lw_leg in ((0.0185, 0.017),):
            leg = trimesh.creation.box(extents=[lw_leg, 0.028, 0.013])
            leg.apply_transform(trimesh.transformations.rotation_matrix(-0.32, [1.0, 0.0, 0.0]))
            leg.apply_translation([lx_leg, -0.052, -0.0155])
            riser_legs.append(leg)

        _emit_tm("WhiteWristBracket", trimesh.util.concatenate([right_hood, back_plate, wrist_saddle, *riser_legs]), m_white_brk, in_cam_frame=False)


def build_aloha_arm_usd(force: bool = False) -> str:
    """Convert and cache the authentic ALOHA 2 ViperX 300S arm USD with PhysicsDriveAPI on all 8 joints."""
    dst_dir = cache_root() / "aloha_mjcf_v9"
    out_usd = cache_root() / "models" / "robot-composites" / "aloha-vx300s-v9.usdc"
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

    # The bracket bolts around the wrist bearing. Its split collar and the
    # convex wrist shell share this interface at all wrist-rotate angles.
    colliders = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)}
    collar = colliders["vx300s_7_gripper_wrist_mount_0_col"]
    bearing = colliders["vx300s_6_wrist_1"]
    UsdPhysics.FilteredPairsAPI.Apply(collar).CreateFilteredPairsRel().AddTarget(bearing.GetPath())
    _apply_aloha2_pbr_materials(stage)
    stage.Flatten().Export(str(out_usd))
    return str(out_usd)


ensure_aloha_vx300s_usd = build_aloha_arm_usd


if __name__ == "__main__":
    usd = build_aloha_arm_usd(force=True)
    print("BUILT_ALOHA_USD:", usd, "size_KB=", round(Path(usd).stat().st_size / 1024.0, 1))
