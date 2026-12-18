"""Build authentic GelSight Mini optical tactile sensor gripper assemblies for Franka+Robotiq 2F-85 and ALOHA 2 ViperX 300S.

Design principles (Sim2Real mechanical & visual fidelity):
  - Uses the REAL CNC-machined GelSight Mini CAD meshes (`Case.usd` 54k-vert housing + `Gelpad_high_res.usd` curved
    elastomer pad) staged under `assets/tactile/gelsight_mini/meshes/`, embedded directly as self-contained USD Mesh
    prims (zero broken external references, zero cartoon neon emissive blocks).
  - Franka + Robotiq 2F-85: mounts dual GelSight Mini modules flush onto `left_pad` & `right_pad` with the curved
    coated-silicone gelpad surface aligned to the EXACT inner pinch plane (`y_local = -0.0066 m`), preserving
    millimeter-identical IK, grasp width, collision hulls, and BVH tactile raycasting.
  - ALOHA 2 ViperX 300S: replaces the stock slender white TPU V-fingers with SLS matte-black rigid rail-mounted
    parallel finger adapters carrying the same real GelSight Mini CAD modules aligned to the exact pinch plane
    (`z_local = +0.0270 m`, `|y_local| = 0.076 m`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sensetwin.assets.cache import cache_root
from sensetwin.assets.robot_composites import robotiq_robot_usd
from sensetwin.robots.aloha_usd import build_aloha_arm_usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt


def _repo_root() -> Path:
    from sensetwin.paths import REPO_ROOT
    return REPO_ROOT


def _gelsight_mesh_dir() -> Path:
    d = _repo_root() / "assets" / "tactile" / "gelsight_mini" / "meshes"
    if not (d / "Case.usd").is_file():
        raise FileNotFoundError(
            f"Missing real GelSight Mini CAD meshes at {d}; expected Case.usd and Gelpad_high_res.usd"
        )
    return d


def _xense_mesh_dir() -> Path:
    d = _repo_root() / "assets" / "tactile" / "xense_ws" / "meshes"
    if not (d / "XSense_2.usd").is_file():
        raise FileNotFoundError(
            f"Missing real OpenViTac XenseWS CAD meshes at {d}; expected XSense_2.usd and FrankaAdapter.usd"
        )
    return d


def _define_pbr(
    stage: Usd.Stage,
    path: str,
    rgb: tuple[float, float, float],
    roughness: float,
    metallic: float,
    emissive: tuple[float, float, float] | None = None,
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if emissive is not None:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _add_vis_box(
    stage: Usd.Stage,
    path: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    mat: UsdShade.Material,
    rot_xyz_deg: tuple[float, float, float] | None = None,
) -> None:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    if rot_xyz_deg is not None:
        xf.AddRotateXYZOp().Set(Gf.Vec3f(*rot_xyz_deg))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)


def _add_collision_box(
    stage: Usd.Stage,
    path: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    *,
    filter_parent_prim: Usd.Prim | None = None,
    filter_targets: tuple[str, ...] = (),
) -> None:
    """Add a simplified guide-purpose physics collision box (invisible to RGB/BVH visual depth)."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
    xf = UsdGeom.Xformable(cube)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    prim = cube.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    # Match Robotiq collision group & negligible proxy mass so linkage inertia is unchanged
    prim.CreateAttribute("mjc:group", Sdf.ValueTypeNames.Int).Set(3)
    mass_api = UsdPhysics.MassAPI.Apply(prim)
    mass_api.CreateMassAttr().Set(1e-4)
    if filter_parent_prim is not None and filter_targets:
        fp = UsdPhysics.FilteredPairsAPI.Apply(filter_parent_prim)
        rel = fp.CreateFilteredPairsRel()
        existing = list(rel.GetTargets())
        for t in filter_targets:
            tp = Sdf.Path(t)
            if stage.GetPrimAtPath(tp).IsValid() and tp not in existing:
                existing.append(tp)
        rel.SetTargets(existing)


def _load_mesh_arrays(usd_path: Path, prim_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Read raw `(points, face_counts, face_indices, normals)` directly from a CAD USD mesh."""
    src = Usd.Stage.Open(str(usd_path))
    prim = src.GetPrimAtPath(prim_path)
    if not prim.IsValid() or not prim.IsA(UsdGeom.Mesh):
        raise RuntimeError(f"Expected UsdGeom.Mesh at {prim_path} in {usd_path}")
    m = UsdGeom.Mesh(prim)
    pts = np.asarray(m.GetPointsAttr().Get(), dtype=np.float32)
    fvc = np.asarray(m.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
    fvi = np.asarray(m.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    nrm_raw = m.GetNormalsAttr().Get()
    nrm = np.asarray(nrm_raw, dtype=np.float32) if nrm_raw is not None and len(nrm_raw) > 0 else None
    return pts, fvc, fvi, nrm


def _define_mesh_prim(
    stage: Usd.Stage,
    path: str,
    pts: np.ndarray,
    fvc: np.ndarray,
    fvi: np.ndarray,
    nrm: np.ndarray | None,
    mat: UsdShade.Material,
    translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateSubdivisionSchemeAttr().Set("none")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(fvc.astype(np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(fvi.astype(np.int32)))
    if nrm is not None and len(nrm) > 0:
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(nrm.astype(np.float32)))
        if len(nrm) == len(fvi):
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        elif len(nrm) == len(pts):
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mn = pts.min(axis=0).tolist()
    mx = pts.max(axis=0).tolist()
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*mn), Gf.Vec3f(*mx)]))
    if any(abs(v) > 1e-9 for v in translate):
        xf = UsdGeom.Xformable(mesh)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*translate))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


def _rot_mat_to_quatf(R: np.ndarray) -> Gf.Quatf:
    """Convert a right-handed 3x3 column-vector rotation matrix `v_parent = R @ v_local` to `Gf.Quatf`.

    NOTE: Avoids `Gf.Matrix4d[r][c] = val` (which silently mutates a temporary Vec4d copy in pxr Python!).
    Uses exact analytical Shepperd's method and self-verifies against `Gf.Rotation.TransformDir`.
    """
    R = np.asarray(R, dtype=np.float64)
    assert R.shape == (3, 3) and abs(float(np.linalg.det(R)) - 1.0) < 1e-4, f"Not SO(3): det={np.linalg.det(R)}"
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    nrm = float(np.sqrt(w * w + x * x + y * y + z * z))
    w, x, y, z = w / nrm, x / nrm, y / nrm, z / nrm
    # Verify exact USD Gf.Rotation action matches column-vector multiplication `R @ v`!
    rot = Gf.Rotation(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
    for i, e in enumerate((Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1))):
        got = np.array(list(rot.TransformDir(e)), dtype=np.float64)
        if np.linalg.norm(got - R[:, i]) > 1e-4:
            # USD row-vector convention uses conjugate if reversed
            x, y, z = -x, -y, -z
            rot2 = Gf.Rotation(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
            got2 = np.array(list(rot2.TransformDir(e)), dtype=np.float64)
            assert np.linalg.norm(got2 - R[:, i]) < 1e-4, f"Quat mismatch: got={got}, got2={got2}, want={R[:, i]}"
            break
    return Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z)))


def _mount_real_gelsight_module(
    stage: Usd.Stage,
    parent_xform_path: str,
    *,
    translate: tuple[float, float, float],
    rot_mat: np.ndarray,
    case_arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None],
    gel_arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None],
    m_case: UsdShade.Material,
    m_plate: UsdShade.Material,
    m_gel: UsdShade.Material,
) -> None:
    """Place a complete real GelSight Mini CAD assembly (CNC housing + acrylic plate + curved gelpad) under an Xform.

    In the GelSight Mini CAD local frame:
      - X in [-0.0160, +0.0160] (32.0 mm length; -X is USB/mounting end)
      - Y in [-0.0144, +0.0144] (28.9 mm width)
      - Z in [0.0000, +0.02425] (housing depth; Z=0 back wall, Z=0.02425 front bezel opening)
      - Gelpad placed at Z_offset = +0.0222 m -> curved elastomer outer face sits at Z = +0.0262 m.
    """
    xf_prim = UsdGeom.Xform.Define(stage, parent_xform_path)
    xf = UsdGeom.Xformable(xf_prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*translate))
    xf.AddOrientOp().Set(_rot_mat_to_quatf(rot_mat))

    # 1. Authentic CNC anodized GelSight Mini camera housing (54,540 verts)
    _define_mesh_prim(stage, f"{parent_xform_path}/case_mesh", *case_arrays, mat=m_case)
    # 2. Internal dark smoked optical acrylic light-guide backing plate recessed behind gelpad
    _add_vis_box(
        stage,
        f"{parent_xform_path}/acrylic_plate",
        center=(0.0, 0.0, 0.0200),
        size=(0.0252, 0.0212, 0.0042),
        mat=m_plate,
    )
    # 3. Authentic curved GelSight Mini coated silicone elastomer pad (984 verts, protruding 1.95 mm past bezel)
    _define_mesh_prim(
        stage,
        f"{parent_xform_path}/gelpad_mesh",
        *gel_arrays,
        mat=m_gel,
        translate=(0.0, 0.0, 0.0222),
    )


def build_franka_robotiq_gelsight_usd(force: bool = False) -> str:
    """Mount dual authentic GelSight Mini CAD modules onto official FR3 + Robotiq 2F-85 left_pad & right_pad."""
    out_usd = cache_root() / "models" / "robot-composites" / "fr3-robotiq-gelsight-v1.usdc"
    out_usd.parent.mkdir(parents=True, exist_ok=True)
    if out_usd.is_file() and not force:
        return str(out_usd)

    mesh_dir = _gelsight_mesh_dir()
    case_arrays = _load_mesh_arrays(mesh_dir / "Case.usd", "/GelsightMiniCase/case/mesh")
    gel_arrays = _load_mesh_arrays(mesh_dir / "Gelpad_high_res.usd", "/Gelpad_high_res/mesh")

    base_usd = robotiq_robot_usd("franka")
    stage = Usd.Stage.Open(base_usd)

    mat_root = "/Robot/GelSightMaterials"
    UsdGeom.Scope.Define(stage, mat_root)
    # Realistic satin-black anodized CNC housing, dark smoked acrylic plate, matte-black coated silicone elastomer
    m_case = _define_pbr(stage, f"{mat_root}/gs_case_anodized", (0.065, 0.070, 0.078), roughness=0.34, metallic=0.38)
    m_bracket = _define_pbr(stage, f"{mat_root}/gs_mount_bracket", (0.10, 0.11, 0.125), roughness=0.40, metallic=0.50)
    m_plate = _define_pbr(stage, f"{mat_root}/gs_acrylic_plate", (0.05, 0.055, 0.065), roughness=0.16, metallic=0.08)
    m_gel = _define_pbr(stage, f"{mat_root}/gs_gel_elastomer", (0.042, 0.045, 0.050), roughness=0.56, metallic=0.06)

    # Rotation R mapping GelSight local -> Robotiq left_pad/right_pad local:
    #   +X_gs (32.0 mm length, -X_gs USB side toward wrist) -> +Z_pad (along 37.5 mm finger)
    #   +Y_gs (28.9 mm width)                               -> -X_pad (across 22.0 mm jaw width)
    #   +Z_gs (gelpad front normal)                         -> -Y_pad (inward pinching direction)
    R_gs_to_pad = np.array(
        [
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert abs(np.linalg.det(R_gs_to_pad) - 1.0) < 1e-6

    # Gelpad outer surface is at Z_gs = 0.0222 + 0.0040 = 0.0262 m -> maps to Y_pad = ty - 0.0262.
    # Setting ty = +0.0196 puts the elastomer pinch face at EXACT Y_pad = -0.00660 m (matching Robotiq silicone_pad!).
    for side in ("left", "right"):
        pad_path = f"/Robot/gripper/Geometry/base_mount/base/{side}_spring_link/{side}_follower/{side}_pad"
        pad_prim = stage.GetPrimAtPath(pad_path)
        if not pad_prim.IsValid():
            raise RuntimeError(f"Missing {pad_path} in {base_usd}")

        # Hide stock Robotiq visual pad & rubber meshes (pure visual, zero collision schemas) so the real
        # GelSight Mini CNC bezel & curved elastomer pad are completely unobstructed from every angle.
        for hide_sub in ("pad", f"{side}_silicone_pad"):
            hp = stage.GetPrimAtPath(f"{pad_path}/{hide_sub}")
            if hp.IsValid() and hp.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(hp).MakeInvisible()

        gs_root = f"{pad_path}/GelSightMini"
        _mount_real_gelsight_module(
            stage,
            gs_root,
            translate=(0.0, 0.0196, 0.0205),
            rot_mat=R_gs_to_pad,
            case_arrays=case_arrays,
            gel_arrays=gel_arrays,
            m_case=m_case,
            m_plate=m_plate,
            m_gel=m_gel,
        )
        # Compact matte-black CNC finger adapter plate bridging Robotiq follower knuckle to GelSight Mini base
        _add_vis_box(
            stage,
            f"{pad_path}/GelSightAdapterBracket",
            center=(0.0, 0.0080, 0.0025),
            size=(0.022, 0.0150, 0.0065),
            mat=m_bracket,
        )
        # Simplified physics collision envelope covering the GelSight Mini CNC housing overhang
        # (x in [-0.0144, +0.0144], y in [-0.0045, +0.0196], z in [+0.0045, +0.0365]):
        # recessed 2.1 mm behind the inner elastomer pinch plane y=-0.0066 m so grasp width & tactile
        # contact remain exact while narrow-slot / obstacle approaches collide with the real housing.
        # Disable legacy rigid Robotiq pad1/pad2 colliders (y in [-0.00660, +0.00140]) so the true
        # 4.0 mm Newton VBD soft elastomer pad (y in [-0.00660, -0.00260]) is the sole physical gripping surface.
        for rigid_sub in (f"{side}_pad1", f"{side}_pad2"):
            rp = stage.GetPrimAtPath(f"{pad_path}/{rigid_sub}")
            if rp.IsValid() and rp.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(rp).GetCollisionEnabledAttr().Set(False)

        # Rigid acrylic backing window + CNC housing collider at y in [-0.00440, +0.01960] (2.20 mm behind outer coat
        # y=-0.00660 m, 0.60 mm clearance behind 1.60 mm VBD stick face y=-0.00500 m): physically prevents over-penetration.
        _add_collision_box(
            stage,
            f"{pad_path}/GelSightHousingCollider",
            center=(0.0, 0.00880, 0.0205),
            size=(0.0288, 0.0216, 0.0320),
            filter_parent_prim=pad_prim,
            filter_targets=(
                f"/Robot/gripper/Geometry/base_mount/base/{side}_spring_link/{side}_follower",
                f"/Robot/gripper/Geometry/base_mount/base/{side}_spring_link",
                f"/Robot/gripper/Geometry/base_mount/base/{side}_driver/{side}_coupler",
                f"/Robot/gripper/Geometry/base_mount/base/{side}_driver",
            ),
        )

    stage.Flatten().Export(str(out_usd))
    return str(out_usd)


def _tactile_finger_collisions(stage, finger_path, assembly):
    """Replace the stock finger hulls with the installed outer carriage and case."""
    finger = stage.GetPrimAtPath(finger_path)
    for child in list(finger.GetChildren()):
        if child.GetName().startswith("vx300s_8_custom_finger_") and child.GetName().endswith("_col"):
            child.SetActive(False)
    for prim in Usd.PrimRange(stage.GetPrimAtPath(assembly)):
        if prim.IsA(UsdGeom.Cube) or prim.GetName() in ("case_mesh", "body_mesh"):
            UsdPhysics.CollisionAPI.Apply(prim)
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")


def build_aloha_gelsight_usd(force: bool = False) -> str:
    """Replace stock ALOHA 2 TPU fingers with authentic rail-mounted rigid GelSight Mini CAD assemblies."""
    out_usd = cache_root() / "models" / "robot-composites" / "aloha-vx300s-gelsight-v3.usdc"
    out_usd.parent.mkdir(parents=True, exist_ok=True)
    if out_usd.is_file() and not force:
        return str(out_usd)

    mesh_dir = _gelsight_mesh_dir()
    case_arrays = _load_mesh_arrays(mesh_dir / "Case.usd", "/GelsightMiniCase/case/mesh")
    gel_arrays = _load_mesh_arrays(mesh_dir / "Gelpad_high_res.usd", "/Gelpad_high_res/mesh")

    base_usd = build_aloha_arm_usd(force=force)
    stage = Usd.Stage.Open(base_usd)

    mat_root = "/aloha_vx300s_aloha2_cad/GelSightMaterials"
    UsdGeom.Scope.Define(stage, mat_root)
    m_nylon = _define_pbr(stage, f"{mat_root}/sls_finger_arm", (0.12, 0.13, 0.15), roughness=0.60, metallic=0.10)
    m_alum = _define_pbr(stage, f"{mat_root}/cnc_carriage", (0.20, 0.22, 0.26), roughness=0.34, metallic=0.72)
    m_case = _define_pbr(stage, f"{mat_root}/gs_case_anodized", (0.075, 0.080, 0.090), roughness=0.40, metallic=0.32)
    m_plate = _define_pbr(stage, f"{mat_root}/gs_acrylic_plate", (0.05, 0.055, 0.065), roughness=0.16, metallic=0.08)
    m_gel = _define_pbr(stage, f"{mat_root}/gs_gel_elastomer", (0.042, 0.045, 0.050), roughness=0.56, metallic=0.06)

    base_path = (
        "/aloha_vx300s_aloha2_cad/Geometry/aloha_base_link/aloha_shoulder_link/aloha_upper_arm_link/"
        "aloha_upper_forearm_link/aloha_lower_forearm_link/aloha_wrist_link/aloha_gripper_link/aloha_gripper_base"
    )
    # In `aloha_{side}_finger_link` local frame:
    #   x_local: vertical height (pinch center +0.0180)
    #   y_local: forward reach along finger (`sgn=-1` left, `sgn=+1` right; head at sgn*0.0765)
    #   z_local: inward toward pinch plane (`z=+0.0270` EXACT inner pinching face)
    for side, sgn in (("left", -1.0), ("right", 1.0)):
        fp = f"{base_path}/aloha_{side}_finger_link"
        prim = stage.GetPrimAtPath(fp)
        if not prim.IsValid():
            raise RuntimeError(f"Missing {fp} in {base_usd}")

        for hide_name in (f"vx300s_8_custom_finger_{side}", f"aloha_{side}_finger_grip_tape_vis"):
            hp = stage.GetPrimAtPath(f"{fp}/{hide_name}")
            if hp.IsValid() and hp.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(hp).MakeInvisible()

        gs = f"{fp}/GelSightMiniAssembly"
        UsdGeom.Xform.Define(stage, gs)
        # Sleek low-profile TacEx-style CNC rail carriage & tapered SLS nylon L-arm (eliminates boxy hammerhead look)
        _add_vis_box(stage, f"{gs}/rail_carriage", (0.0165, sgn * 0.0020, 0.0105), (0.028, 0.018, 0.0150), m_alum)
        _add_vis_box(stage, f"{gs}/finger_arm_base", (0.0180, sgn * 0.0245, 0.0085), (0.019, 0.029, 0.0080), m_nylon)
        _add_vis_box(stage, f"{gs}/finger_arm_neck", (0.0180, sgn * 0.0495, 0.0075), (0.017, 0.024, 0.0068), m_nylon)

        # Map GelSight local -> ALOHA finger local:
        #   +X_gs (32.0 mm length) -> sgn * Y_aloha (along finger forward reach)
        #   +Y_gs (28.9 mm width)  -> -sgn * X_aloha (vertical)
        #   +Z_gs (gelpad normal)  -> +Z_aloha (inward pinch face at z = +0.0270)
        R_gs_to_aloha = np.array(
            [
                [0.0, -sgn, 0.0],
                [sgn, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        assert abs(np.linalg.det(R_gs_to_aloha) - 1.0) < 1e-6
        # Z_gs = +0.0262 -> z_aloha = tz + 0.0262 = +0.0270 => tz = +0.0008 m
        _mount_real_gelsight_module(
            stage,
            f"{gs}/GelSightMini",
            translate=(0.0180, sgn * 0.0765, 0.0008),
            rot_mat=R_gs_to_aloha,
            case_arrays=case_arrays,
            gel_arrays=gel_arrays,
            m_case=m_case,
            m_plate=m_plate,
            m_gel=m_gel,
        )
        _tactile_finger_collisions(stage, fp, gs)
        # `aloha_{side}_finger_grip_pad_col` in `aloha_usd.py` already provides the MJCF-compliant (`solref/solimp`)
        # high-friction collider at the exact `z_local = +0.0271 m` inner elastomer pinch plane.

    stage.Flatten().Export(str(out_usd))
    return str(out_usd)


def build_aloha_xense_usd(force: bool = False) -> str:
    """Mount dual authentic OpenViTac XenseWS wedge tactile modules (`XSense_2.usd` + 4 mm gelpad)
    onto official ALOHA 2 ViperX 300S `aloha_left_finger_link` & `aloha_right_finger_link` with the flat
    silicone gelpad face aligned to the exact inner pinch plane `z_local = +0.0270 m`.
    """
    out_usd = cache_root() / "models" / "robot-composites" / "aloha-vx300s-xense-v3.usdc"
    out_usd.parent.mkdir(parents=True, exist_ok=True)
    if out_usd.is_file() and not force:
        return str(out_usd)

    mesh_dir = _xense_mesh_dir()
    body_pts, body_fvc, body_fvi, body_nrm = _load_mesh_arrays(mesh_dir / "XSense_2.usd", "/XSense_2/body_mesh")
    pad_pts, pad_fvc, pad_fvi, pad_nrm = _load_mesh_arrays(
        mesh_dir / "xensews_pad_tensor_34p312x20p75x4mm_meshonly.usd",
        "/xensews_pad_tensor_34p312x20p75x4mm/xensews_pad_tensor_34p312x20p75x4mm_m",
    )

    # Center XSense_2 (cm -> m) at outer flat gelpad face (0, 0, 0):
    #   X_xs' in [-0.0349, +0.0179] m (base -> tapered wedge fingertip)
    #   Y_xs' in [-0.02375, 0.0000] m (+Y_xs' = flat front gelpad normal; Y_xs'=0 is exact pinch surface!)
    #   Z_xs' in [-0.0135, +0.0135] m (27.0 mm width across jaw)
    pivot_m = np.array([0.0320, 0.0242, 0.02828], dtype=np.float32)
    body_m = body_pts * 0.01 - pivot_m[None, :]
    pad_m = np.stack([pad_pts[:, 0], -pad_pts[:, 2] - 0.0020, pad_pts[:, 1]], axis=-1).astype(np.float32)
    pad_nrm_r = (
        np.stack([pad_nrm[:, 0], -pad_nrm[:, 2], pad_nrm[:, 1]], axis=-1).astype(np.float32)
        if pad_nrm is not None
        else None
    )

    base_usd = build_aloha_arm_usd(force=force)
    stage = Usd.Stage.Open(base_usd)

    mat_root = "/aloha_vx300s_aloha2_cad/XenseWSMaterials"
    UsdGeom.Scope.Define(stage, mat_root)
    m_alum = _define_pbr(stage, f"{mat_root}/cnc_carriage", (0.20, 0.22, 0.26), roughness=0.34, metallic=0.72)
    m_nylon = _define_pbr(stage, f"{mat_root}/sls_finger_arm", (0.11, 0.12, 0.14), roughness=0.56, metallic=0.12)
    m_body = _define_pbr(stage, f"{mat_root}/xense_body", (0.075, 0.080, 0.088), roughness=0.32, metallic=0.35)
    m_gel = _define_pbr(stage, f"{mat_root}/xense_gel_elastomer", (0.028, 0.030, 0.034), roughness=0.62, metallic=0.04)

    base_path = (
        "/aloha_vx300s_aloha2_cad/Geometry/aloha_base_link/aloha_shoulder_link/aloha_upper_arm_link/"
        "aloha_upper_forearm_link/aloha_lower_forearm_link/aloha_wrist_link/aloha_gripper_link/aloha_gripper_base"
    )
    for side, sgn in (("left", -1.0), ("right", 1.0)):
        fp = f"{base_path}/aloha_{side}_finger_link"
        prim = stage.GetPrimAtPath(fp)
        if not prim.IsValid():
            raise RuntimeError(f"Missing {fp} in {base_usd}")

        for hide_name in (f"vx300s_8_custom_finger_{side}", f"aloha_{side}_finger_grip_tape_vis"):
            hp = stage.GetPrimAtPath(f"{fp}/{hide_name}")
            if hp.IsValid() and hp.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(hp).MakeInvisible()

        xs_asm = f"{fp}/XenseWSAssembly"
        UsdGeom.Xform.Define(stage, xs_asm)
        # Sleek low-profile CNC rail carriage + slim SLS neck seamlessly meeting the XenseWS wedge root at y=sgn*0.042
        _add_vis_box(stage, f"{xs_asm}/rail_carriage", (0.0165, sgn * 0.0020, 0.0115), (0.027, 0.018, 0.0155), m_alum)
        _add_vis_box(stage, f"{xs_asm}/finger_arm_stem", (0.0180, sgn * 0.0255, 0.0145), (0.021, 0.034, 0.0115), m_nylon)

        # Right-handed rotation mapping XenseWS centered frame -> ALOHA finger local frame (det = sgn^2 = +1.0):
        #   +X_xs' (base -> wedge tip)   -> sgn * Y_aloha (forward along finger)
        #   +Y_xs' (front gelpad normal) -> +Z_aloha (inward toward pinch plane z=+0.0270)
        #   +Z_xs' (27 mm jaw width)     -> sgn * X_aloha (vertical across jaw)
        R_xs_to_aloha = np.array(
            [
                [0.0, 0.0, sgn],
                [sgn, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        assert abs(np.linalg.det(R_xs_to_aloha) - 1.0) < 1e-6

        xs_root = f"{xs_asm}/XenseWS"
        xf_prim = UsdGeom.Xform.Define(stage, xs_root)
        xf = UsdGeom.Xformable(xf_prim)
        xf.ClearXformOpOrder()
        # Y_xs'=0 -> z_aloha = +0.0270 m EXACT!
        xf.AddTranslateOp().Set(Gf.Vec3d(0.0180, sgn * 0.0765, 0.0270))
        xf.AddOrientOp().Set(_rot_mat_to_quatf(R_xs_to_aloha))

        _define_mesh_prim(stage, f"{xs_root}/body_mesh", body_m, body_fvc, body_fvi, body_nrm, mat=m_body)
        _define_mesh_prim(stage, f"{xs_root}/gelpad_mesh", pad_m, pad_fvc, pad_fvi, pad_nrm_r, mat=m_gel)

        _tactile_finger_collisions(stage, fp, xs_asm)
        # `aloha_{side}_finger_grip_pad_col` in `aloha_usd.py` already provides the MJCF-compliant (`solref/solimp`)
        # high-friction collider at the exact `z_local = +0.0271 m` inner elastomer pinch plane.

    stage.Flatten().Export(str(out_usd))
    return str(out_usd)


def build_franka_robotiq_xense_usd(force: bool = False) -> str:
    """Mount dual authentic OpenViTac XenseWS CAD modules (`XSense_2.usd` + `FrankaAdapter.usd` + 4 mm gelpad)
    onto official FR3 + Robotiq 2F-85 `left_pad` & `right_pad` with the flat silicone gelpad face aligned to `Y_pad = -0.00660 m`.
    """
    out_usd = cache_root() / "models" / "robot-composites" / "fr3-robotiq-xense-v1.usdc"
    out_usd.parent.mkdir(parents=True, exist_ok=True)
    if out_usd.is_file() and not force:
        return str(out_usd)

    mesh_dir = _xense_mesh_dir()
    body_pts, body_fvc, body_fvi, body_nrm = _load_mesh_arrays(mesh_dir / "XSense_2.usd", "/XSense_2/body_mesh")
    adap_pts, adap_fvc, adap_fvi, adap_nrm = _load_mesh_arrays(mesh_dir / "FrankaAdapter.usd", "/FrankaXenseAdapter/mesh")
    pad_pts, pad_fvc, pad_fvi, pad_nrm = _load_mesh_arrays(
        mesh_dir / "xensews_pad_tensor_34p312x20p75x4mm_meshonly.usd",
        "/xensews_pad_tensor_34p312x20p75x4mm/xensews_pad_tensor_34p312x20p75x4mm_m",
    )

    # XSense_2.usd & FrankaAdapter.usd are authored in centimeters (scale 0.01 -> meters):
    #   X_xs in [-0.00294, +0.04986] m (52.8 mm length, base -> finger tip; sensing tip in [0.015, 0.0498])
    #   Y_xs in [+0.00045, +0.02247] m (22.0 mm wedge thickness; +Y_xs = flat front gelpad face!)
    #   Z_xs in [+0.01478, +0.04178] m (27.0 mm width, centered at Z_c = +0.02828 m)
    # Shift into a clean meter-scaled local frame where (0, 0, 0) is the center of the outer gelpad face!
    pivot_m = np.array([0.0320, 0.0242, 0.02828], dtype=np.float32)
    body_m = body_pts * 0.01 - pivot_m[None, :]
    adap_m = adap_pts * 0.01 - pivot_m[None, :]

    # Pad tensor mesh is in meters: X=34.31 mm (length), Y=20.75 mm (width), Z=4.00 mm (thickness).
    # Rotate +90 deg around X so (x, y, z) -> (x, -z, y): X along X_xs, thickness along Y_xs, width along Z_xs!
    # Shift along Y_xs by -0.0020 m so pad outer face sits at EXACT Y_xs' = 0.0 (protruding 1.73 mm proud of bezel).
    pad_m = np.stack([pad_pts[:, 0], -pad_pts[:, 2] - 0.0020, pad_pts[:, 1]], axis=-1).astype(np.float32)
    pad_nrm_r = (
        np.stack([pad_nrm[:, 0], -pad_nrm[:, 2], pad_nrm[:, 1]], axis=-1).astype(np.float32)
        if pad_nrm is not None
        else None
    )

    # Right-handed rotation mapping XenseWS centered frame -> Robotiq pad local frame (det = +1.0):
    #   +X_xs (base -> tip)         -> +Z_pad (along finger length)
    #   +Y_xs (front gelpad normal) -> -Y_pad (inward toward pinch plane)
    #   +Z_xs (across jaw width)    -> +X_pad (across jaw width)
    R_xs_to_pad = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert abs(np.linalg.det(R_xs_to_pad) - 1.0) < 1e-6

    base_usd = robotiq_robot_usd("franka")
    stage = Usd.Stage.Open(base_usd)

    mat_root = "/Robot/XenseWSMaterials"
    UsdGeom.Scope.Define(stage, mat_root)
    # Authentic matte-black anodized XenseWS wedge body, dark machined adapter, matte-black silicone elastomer gelpad
    m_body = _define_pbr(stage, f"{mat_root}/xense_body", (0.075, 0.080, 0.088), roughness=0.32, metallic=0.35)
    m_adap = _define_pbr(stage, f"{mat_root}/xense_adapter", (0.11, 0.12, 0.135), roughness=0.40, metallic=0.55)
    m_gel = _define_pbr(stage, f"{mat_root}/xense_gel_elastomer", (0.028, 0.030, 0.034), roughness=0.62, metallic=0.04)

    for side in ("left", "right"):
        pad_path = f"/Robot/gripper/Geometry/base_mount/base/{side}_spring_link/{side}_follower/{side}_pad"
        pad_prim = stage.GetPrimAtPath(pad_path)
        if not pad_prim.IsValid():
            raise RuntimeError(f"Missing {pad_path} in {base_usd}")

        # Hide stock Robotiq visual pad & rubber meshes (pure visual, zero collision schemas)
        for hide_sub in ("pad", f"{side}_silicone_pad"):
            hp = stage.GetPrimAtPath(f"{pad_path}/{hide_sub}")
            if hp.IsValid() and hp.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(hp).MakeInvisible()

        xs_root = f"{pad_path}/XenseWS"
        xf_prim = UsdGeom.Xform.Define(stage, xs_root)
        xf = UsdGeom.Xformable(xf_prim)
        xf.ClearXformOpOrder()
        # Outer gelpad face is at Y_xs'=0 -> Y_pad = -0.00660 m EXACT; gelpad center at Z_pad = +0.0215 m!
        xf.AddTranslateOp().Set(Gf.Vec3d(0.0, -0.00660, 0.0215))
        xf.AddOrientOp().Set(_rot_mat_to_quatf(R_xs_to_pad))

        _define_mesh_prim(stage, f"{xs_root}/body_mesh", body_m, body_fvc, body_fvi, body_nrm, mat=m_body)
        _define_mesh_prim(stage, f"{xs_root}/gelpad_mesh", pad_m, pad_fvc, pad_fvi, pad_nrm_r, mat=m_gel)
        # Compact matte-dark Robotiq mounting saddle bridging {side}_follower knuckle cleanly to XSense_2 base
        _add_vis_box(
            stage,
            f"{pad_path}/XenseRobotiqBracket",
            center=(0.0, 0.0055, -0.0015),
            size=(0.024, 0.0155, 0.0120),
            mat=m_adap,
        )
        # Simplified physics collision envelope covering the XenseWS housing & base overhang
        # (x in [-0.0135, +0.0135], y in [-0.0048, +0.0171], z in [-0.0125, +0.0394]):
        # recessed 1.8 mm behind the inner elastomer pinch plane y=-0.0066 m so grasp width & tactile
        # contact remain exact while obstacles collide with the real back & lower housing envelope.
        # Disable legacy rigid Robotiq pad1/pad2 colliders (y in [-0.00660, +0.00140]) so the true
        # 4.0 mm Newton VBD soft elastomer pad (y in [-0.00660, -0.00260]) is the sole physical gripping surface.
        for rigid_sub in (f"{side}_pad1", f"{side}_pad2"):
            rp = stage.GetPrimAtPath(f"{pad_path}/{rigid_sub}")
            if rp.IsValid() and rp.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(rp).GetCollisionEnabledAttr().Set(False)

        # Rigid acrylic backing window + CNC housing collider at y in [-0.00440, +0.01710] (2.20 mm behind outer coat
        # y=-0.00660 m, 0.60 mm clearance behind 1.60 mm VBD stick face y=-0.00500 m): physically prevents over-penetration.
        _add_collision_box(
            stage,
            f"{pad_path}/XenseHousingCollider",
            center=(0.0, 0.00755, 0.01345),
            size=(0.0270, 0.0191, 0.0519),
            filter_parent_prim=pad_prim,
            filter_targets=(
                f"/Robot/gripper/Geometry/base_mount/base/{side}_spring_link/{side}_follower",
                f"/Robot/gripper/Geometry/base_mount/base/{side}_spring_link",
                f"/Robot/gripper/Geometry/base_mount/base/{side}_driver/{side}_coupler",
                f"/Robot/gripper/Geometry/base_mount/base/{side}_driver",
            ),
        )

    stage.Flatten().Export(str(out_usd))
    return str(out_usd)


# Backward-compatible aliases referenced by `assets/robot_composites.py`
ensure_franka_gelsight_usd = build_franka_robotiq_gelsight_usd
ensure_franka_xense_usd = build_franka_robotiq_xense_usd
ensure_aloha_gelsight_usd = build_aloha_gelsight_usd
ensure_aloha_xense_usd = build_aloha_xense_usd


if __name__ == "__main__":
    f_usd = build_franka_robotiq_gelsight_usd(force=True)
    x_usd = build_franka_robotiq_xense_usd(force=True)
    ag_usd = build_aloha_gelsight_usd(force=True)
    ax_usd = build_aloha_xense_usd(force=True)
    print("BUILT_FRANKA_GELSIGHT:", f_usd, round(Path(f_usd).stat().st_size / 1024.0, 1), "KB")
    print("BUILT_FRANKA_XENSE   :", x_usd, round(Path(x_usd).stat().st_size / 1024.0, 1), "KB")
    print("BUILT_ALOHA_GELSIGHT :", ag_usd, round(Path(ag_usd).stat().st_size / 1024.0, 1), "KB")
    print("BUILT_ALOHA_XENSE    :", ax_usd, round(Path(ax_usd).stat().st_size / 1024.0, 1), "KB")
