"""Calibrated Franka wrist rig geometry and collision meshes."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from sensetwin.assets.cache import cache_root
from sensetwin.paths import REPO_ROOT


def _franka_with_d405_usd(src_usd_path: str) -> str:
    """Attach authentic laboratory Franka Robotiq wrist camera mount CAD + Intel RealSense D405 CAD with physics collision."""
    import trimesh
    from scipy.spatial.transform import Rotation as Rot
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    src = Path(src_usd_path)
    out_usd = cache_root() / "models" / "robot-composites" / f"{src.stem}-d405-v6.usdc"
    cad_dir = REPO_ROOT / "assets" / "franka_fr3" / "real_d405_cad"
    mount_vis_path = cad_dir / "wristcam_mount_D405_robotiq.dae"
    mount_col_path = cad_dir / "wristcam_mount_D405_robotiq.stl"
    d405_cad_path = cad_dir / "d405.stl"
    latest_mtime = max(
        src.stat().st_mtime,
        mount_col_path.stat().st_mtime,
        mount_vis_path.stat().st_mtime if mount_vis_path.is_file() else 0.0,
        d405_cad_path.stat().st_mtime if d405_cad_path.is_file() else 0.0,
    )
    if out_usd.is_file() and out_usd.stat().st_mtime >= latest_mtime:
        return str(out_usd)

    out_usd.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.Open(str(src))
    base_prim = stage.GetPrimAtPath("/Robot/gripper/Geometry/base_mount/base")
    if not base_prim.IsValid():
        return str(src)

    mat_root = "/Robot/WristD405Materials"
    UsdGeom.Scope.Define(stage, mat_root)

    def _mat(
        name: str,
        rgb: tuple[float, float, float],
        rough: float,
        metal: float,
        clearcoat: float = 0.0,
    ) -> UsdShade.Material:
        mp = f"{mat_root}/{name}"
        m = UsdShade.Material.Define(stage, mp)
        sh = UsdShade.Shader.Define(stage, f"{mp}/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metal))
        if clearcoat > 0.0:
            sh.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
            sh.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.06)
        m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return m

    m_casing = _mat("RobotiqD405Casing", (0.055, 0.060, 0.068), 0.50, 0.16)
    m_bolt = _mat("StainlessBolt", (0.64, 0.67, 0.72), 0.24, 0.92)
    m_d405_body = _mat("D405SatinSilver", (0.80, 0.82, 0.85), 0.28, 0.72)
    m_d405_glass = _mat("D405OpticalGlass", (0.018, 0.020, 0.026), 0.06, 0.08, clearcoat=0.95)
    m_barrel = _mat("D405LensBarrel", (0.045, 0.050, 0.058), 0.38, 0.45)
    m_lens_ar = _mat("D405CoatedLens", (0.04, 0.12, 0.25), 0.04, 0.35, clearcoat=1.0)
    m_ir_win = _mat("D405IrFilter", (0.12, 0.04, 0.07), 0.06, 0.20, clearcoat=0.9)

    mount_root = "/Robot/gripper/Geometry/base_mount/base/WristD405Rig"
    UsdGeom.Xform.Define(stage, mount_root)

    def _add_trimesh(
        name: str,
        tm: trimesh.Trimesh,
        mat: UsdShade.Material | None = None,
        *,
        collide: bool = False,
        visible: bool = True,
    ):
        up = f"{mount_root}/{name}"
        ug = UsdGeom.Mesh.Define(stage, up)
        verts = np.asarray(tm.vertices, dtype=np.float64)
        faces = np.asarray(tm.faces, dtype=np.int32)
        ug.CreatePointsAttr([Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in verts])
        ug.CreateFaceVertexCountsAttr([3] * len(faces))
        ug.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
        ug.CreateSubdivisionSchemeAttr("none")
        if mat is not None:
            UsdShade.MaterialBindingAPI.Apply(ug.GetPrim()).Bind(mat)
        if not visible:
            UsdGeom.Imageable(ug.GetPrim()).MakeInvisible()
        if collide:
            UsdPhysics.CollisionAPI.Apply(ug.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(ug.GetPrim()).CreateApproximationAttr("convexHull")

    def _rounded_plate(w: float, h: float, r: float, z0: float, z1: float, n_arc: int = 7) -> trimesh.Trimesh:
        ring_xy = []
        for idx, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            for t in np.linspace(idx * math.pi * 0.5, (idx + 1) * math.pi * 0.5, n_arc, endpoint=False):
                ring_xy.append((sx * (w * 0.5 - r) + r * math.cos(t), sy * (h * 0.5 - r) + r * math.sin(t)))
        m = len(ring_xy)
        verts = [[x, y, z0] for x, y in ring_xy] + [[x, y, z1] for x, y in ring_xy] + [[0.0, 0.0, z0], [0.0, 0.0, z1]]
        c0, c1 = 2 * m, 2 * m + 1
        faces = []
        for i in range(m):
            j = (i + 1) % m
            faces.append([c0, j, i])
            faces.append([c1, m + i, m + j])
            faces.append([i, j, m + j])
            faces.append([i, m + j, m + i])
        return trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int32), process=False)

    # Exact official Franka Vision & Manipulation Kit URDF chain mapped from ROS `robotiq_85_base_link` (+Y dorsal)
    # to SenseTwin USD `/Robot/gripper/Geometry/base_mount/base` (+X dorsal via Rz(-90 deg)):
    Rz_m90 = Rot.from_euler("z", -90.0, degrees=True).as_matrix()
    t_casing = np.array([0.027, 0.0, 0.0363], dtype=np.float64)
    R_screw_in_casing = Rot.from_euler("xyz", [0.0, -70.0, -90.0], degrees=True).as_matrix()
    t_screw_in_casing = np.array([0.0, 0.0186, 0.008], dtype=np.float64)

    # 1. Official Robotiq D405 wrist mount casing (.dae visual + .stl convexHull physics collider)
    mount_vis = trimesh.load(str(mount_vis_path), force="mesh")
    mount_vis.vertices = np.asarray(mount_vis.vertices, dtype=np.float64) @ Rz_m90.T + t_casing
    _add_trimesh("WristMountCasing", mount_vis, m_casing, collide=False, visible=True)

    mount_col = trimesh.load(str(mount_col_path), force="mesh")
    mount_col.vertices = np.asarray(mount_col.vertices, dtype=np.float64) @ Rz_m90.T + t_casing
    _add_trimesh("WristMountCollider", mount_col, None, collide=True, visible=False)

    # 2. Official Intel RealSense D405 CAD housing (`d405.stl`) seated inside the shroud pocket + physics collider
    z_pocket_center = 0.0231

    def _stl_to_base(tm: trimesh.Trimesh) -> trimesh.Trimesh:
        out = tm.copy()
        v = np.asarray(out.vertices, dtype=np.float64)
        # STL local (+X=right, +Y=up, +Z=fwd with glass at z=0) -> screw (+X=fwd, +Y=left, +Z=up)
        v_screw = np.column_stack([v[:, 2] + 0.023, -v[:, 0], v[:, 1] + z_pocket_center])
        v_casing = v_screw @ R_screw_in_casing.T + t_screw_in_casing
        out.vertices = v_casing @ Rz_m90.T + t_casing
        return out

    d405_body = trimesh.load(str(d405_cad_path), force="mesh")
    _add_trimesh("D405Housing", _stl_to_base(d405_body), m_d405_body, collide=False, visible=True)

    d405_col_box = trimesh.creation.box(extents=[0.042, 0.042, 0.023])
    d405_col_box.apply_translation([0.0, 0.0, -0.0115])
    _add_trimesh("D405HousingCollider", _stl_to_base(d405_col_box), None, collide=True, visible=False)

    # 3. Recessed glossy black front optical glass + 18 mm-baseline dual stereo lenses + IR projector + flange bolts
    cover_glass = _rounded_plate(0.0366, 0.0366, 0.0052, 0.00010, 0.00048, n_arc=8)
    _add_trimesh("D405OpticalGlass", _stl_to_base(cover_glass), m_d405_glass, collide=False, visible=True)

    silver_trim_parts = []
    dark_barrel_parts = []
    coated_lens_parts = []
    for lx in (-0.0090, 0.0090):
        ly = 0.0035
        ring_o = trimesh.creation.annulus(r_min=0.0030, r_max=0.0043, height=0.00045, sections=28)
        ring_o.apply_translation([lx, ly, 0.00055])
        silver_trim_parts.append(ring_o)

        ring_i = trimesh.creation.annulus(r_min=0.0020, r_max=0.0030, height=0.00042, sections=24)
        ring_i.apply_translation([lx, ly, 0.00054])
        dark_barrel_parts.append(ring_i)

        lens = trimesh.creation.cylinder(radius=0.00205, height=0.00035, sections=24)
        lens.apply_translation([lx, ly, 0.00058])
        coated_lens_parts.append(lens)

    ir_rim = _rounded_plate(0.0096, 0.0044, 0.0018, 0.00038, 0.00066, n_arc=5)
    ir_rim.apply_translation([0.0, -0.0072, 0.0])
    silver_trim_parts.append(ir_rim)

    ir_glass = _rounded_plate(0.0080, 0.0030, 0.0012, 0.00042, 0.00070, n_arc=5)
    ir_glass.apply_translation([0.0, -0.0072, 0.0])

    _add_trimesh("D405LensTrim", _stl_to_base(trimesh.util.concatenate(silver_trim_parts)), m_d405_body)
    _add_trimesh("D405LensBarrels", _stl_to_base(trimesh.util.concatenate(dark_barrel_parts)), m_barrel)
    _add_trimesh("D405StereoOptics", _stl_to_base(trimesh.util.concatenate(coated_lens_parts)), m_lens_ar)
    _add_trimesh("D405IrProjector", _stl_to_base(ir_glass), m_ir_win)

    flange_bolts = []
    for sy in (-0.0155, 0.0155):
        b = trimesh.creation.cylinder(radius=0.0024, height=0.0025, sections=16)
        b.apply_transform(trimesh.transformations.rotation_matrix(math.pi * 0.5, [0.0, 1.0, 0.0]))
        b.apply_translation([0.0135, sy, 0.0415])
        flange_bolts.append(b)
    _add_trimesh("WristMountBolts", trimesh.util.concatenate(flange_bolts), m_bolt)

    stage.Flatten().Export(str(out_usd))
    return str(out_usd)
