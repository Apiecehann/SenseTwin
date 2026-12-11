"""Unified Sim2Real benchmark harness: Newton 1.6 + Official ALOHA 2 / Lab-Real2Sim Studio + 3D PointCloud + GPU-Taxim Dual Tactile (`XenseWS` & `GelSight Mini`) + WorldSonus."""
from __future__ import annotations
import os as _os
_os.environ.setdefault("SENSETWIN_OVRTX_RTXAA", "1")

import json
import math
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from .inter_arm import InterArmGate

import numpy as np
import torch
from PIL import Image

from isaaclab.sim import SimulationContext
from isaaclab.sim.utils import get_current_stage
from isaaclab_experimental.envs.interactive_scene_warp import InteractiveSceneWarp

from sensetwin.assets.cache import cache_root
from sensetwin.paths import REPO_ROOT
from sensetwin.envs.cfg_manipulation import ManipulationTaskCfg
from sensetwin.envs.kit import table_cfg
from sensetwin.envs.sim2real_bench.aloha_workcell import (
    ALOHA2_CAMERA_EYE,
    ALOHA2_CAMERA_FOV,
    ALOHA2_CAMERA_LOOKAT,
    ALOHA2_LEFT_BASE_POS,
    ALOHA2_LEFT_BASE_YAW,
    ALOHA2_RIGHT_BASE_POS,
    ALOHA2_RIGHT_BASE_YAW,
    ALOHA2_TABLE_POS,
    ALOHA2_TABLE_SIZE,
    install_aloha2_workcell,
)
from sensetwin.envs.sim2real_bench.mesh_kit import install_lab_studio
from sensetwin.envs.sim2real_bench.multimodal_sensors import MetricDepthPointCloudSensor, VisuoTactileSensor
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec
from sensetwin.envs.sim2real_bench.servos import AlohaBimanualServo, FrankaRobotiqServo
from sensetwin.robots.aloha_usd import ALOHA_READY_QPOS, ARM_JOINTS, GRIPPER_JOINTS, build_aloha_arm_usd
from sensetwin.robots.profiles import robot_profile
from sensetwin.robots.tactile_grippers import (
    build_aloha_gelsight_usd,
    build_aloha_xense_usd,
    build_franka_robotiq_gelsight_usd,
    build_franka_robotiq_xense_usd,
)
from sensetwin.sensors.kinds import SensorCfg
from sensetwin.sensors.presets import (
    LAB_REAL2SIM_SCENE_EYE,
    LAB_REAL2SIM_SCENE_LOOKAT,
    LAB_REAL2SIM_SCENE_UP,
    LAB_REAL2SIM_WRIST_EYE,
    LAB_REAL2SIM_WRIST_LOOKAT,
    LAB_REAL2SIM_WRIST_UP,
    REALSENSE_D405_FOV_DEG,
    REALSENSE_D435I_FOV_DEG,
    ROBOTIQ_BASE_BIND,
)
from sensetwin.sensors.vision.camera import camera_cfg, camera_mounts
from sensetwin.sim.deps import (
    ArticulationCfg,
    AssetBaseCfg,
    DomeLightCfg,
    ImplicitActuatorCfg,
    InteractiveSceneCfg,
    MujocoRigidBodyPropertiesCfg,
    UsdFileCfg,
    configclass,
)
from sensetwin.sim.deps.newton_pair_force import PairNormalForce

OUT_ROOT = REPO_ROOT / "outputs" / "sim2real_bench"


def make_aloha_cfg(
    prim_path: str,
    pos: tuple[float, float, float] = ALOHA2_LEFT_BASE_POS,
    yaw_rad: float = ALOHA2_LEFT_BASE_YAW,
    *,
    tactile: bool = False,
    tactile_type: str = "xense",
) -> ArticulationCfg:
    tt = str(tactile_type).lower().strip()
    if tactile:
        usd = build_aloha_xense_usd() if tt == "xense" else build_aloha_gelsight_usd()
    else:
        usd = build_aloha_arm_usd()
    q_w = math.cos(yaw_rad * 0.5)
    q_z = math.sin(yaw_rad * 0.5)
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=UsdFileCfg(
            usd_path=usd,
            rigid_props=MujocoRigidBodyPropertiesCfg(gravcomp=1.0),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=pos,
            rot=(0.0, 0.0, q_z, q_w),
            joint_pos=dict(ALOHA_READY_QPOS),
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=list(ARM_JOINTS),
                stiffness=420.0,
                damping=60.0,
                effort_limit_sim=140.0,
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=list(GRIPPER_JOINTS),
                stiffness=900.0,
                damping=45.0,
                effort_limit_sim=50.0,
            ),
        },
    )


def _franka_tactile_rigid_usd(tactile_type: str = "xense") -> str:
    """Cache FR3 + Robotiq + (XenseWS or GelSight Mini) USD with rigid `pad1/pad2` colliders enabled at `y = -0.00660 m`.

    `build_franka_robotiq_{xense,gelsight}_usd()` disables rigid `pad1/pad2` for a separate VBD soft-elastomer solver.
    Pure MuJoCo-Warp tasks re-enable rigid `pad1/pad2` so the physical pinch plane matches the visual elastomer face.
    """
    from pxr import Usd, UsdPhysics

    tt = str(tactile_type).lower().strip()
    if tt == "xense":
        out_usd = cache_root() / "models" / "robot-composites" / "fr3-robotiq-xense-rigid-v1.usdc"
        src_usd = Path(build_franka_robotiq_xense_usd())
    else:
        out_usd = cache_root() / "models" / "robot-composites" / "fr3-robotiq-gelsight-rigid-v1.usdc"
        src_usd = Path(build_franka_robotiq_gelsight_usd())

    if out_usd.is_file() and out_usd.stat().st_mtime >= src_usd.stat().st_mtime:
        return str(out_usd)
    out_usd.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.Open(str(src_usd))
    for side in ("left", "right"):
        pad_path = f"/Robot/gripper/Geometry/base_mount/base/{side}_spring_link/{side}_follower/{side}_pad"
        for rigid_sub in (f"{side}_pad1", f"{side}_pad2"):
            rp = stage.GetPrimAtPath(f"{pad_path}/{rigid_sub}")
            if rp.IsValid() and rp.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(rp).GetCollisionEnabledAttr().Set(True)
    stage.Flatten().Export(str(out_usd))
    return str(out_usd)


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

def make_franka_robotiq_cfg(
    prim_path: str = "{ENV_REGEX_NS}/Robot",
    *,
    tactile: bool = False,
    tactile_type: str = "xense",
) -> ArticulationCfg:
    prof = robot_profile("franka_robotiq")
    cfg = prof.articulation(
        prim_path,
        scripted=True,
        gravity_compensated=True,
        joint_pos=prof.ready_pose("top"),
    )
    if tactile:
        cfg.spawn.usd_path = _franka_tactile_rigid_usd(tactile_type)
    cfg.spawn.usd_path = _franka_with_d405_usd(cfg.spawn.usd_path)
    cfg.init_state.pos = (0.0, 0.0, 0.004)
    return cfg


def build_per_pad_force_monitors(
    physics_manager: Any,
    robot_mode: str,
    entities: dict[str, Any],
    device: str = "cuda:0",
) -> dict[str, PairNormalForce]:
    """Create exact per-pad `PairNormalForce` monitors against task objects (zero inter-arm / inter-jaw crosstalk)."""
    obj_names = tuple(
        str(cfg.prim_path).rsplit("/", 1)[-1]
        for cfg in entities.values()
        if hasattr(cfg, "prim_path")
    )
    if not obj_names:
        return {}
    lbls = list(physics_manager.get_model().shape_label)
    monitors: dict[str, PairNormalForce] = {}
    if robot_mode == "franka_robotiq":
        specs = {
            "left": tuple(l for l in lbls if "/left_pad/" in l),
            "right": tuple(l for l in lbls if "/right_pad/" in l),
        }
    else:
        specs = {
            "robot_left_left": tuple(l for l in lbls if "/RobotLeft/" in l and "/aloha_left_finger_link/" in l),
            "robot_left_right": tuple(l for l in lbls if "/RobotLeft/" in l and "/aloha_right_finger_link/" in l),
            "robot_right_left": tuple(l for l in lbls if "/RobotRight/" in l and "/aloha_left_finger_link/" in l),
            "robot_right_right": tuple(l for l in lbls if "/RobotRight/" in l and "/aloha_right_finger_link/" in l),
        }
    for key, pad_lbls in specs.items():
        if pad_lbls:
            try:
                monitors[key] = PairNormalForce(physics_manager, pad_lbls, obj_names, 1, device)
            except Exception:
                pass
    return monitors


def make_ovrtx_camera(
    eye: tuple[float, float, float] = (1.28, -0.20, 0.70),
    lookat: tuple[float, float, float] = (0.38, 0.0, 0.14),
    fov_deg: float = 50.0,
    width: int = 1280,
    height: int = 960,
    dt: float = 1.0 / 30.0,
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
):
    entry = SensorCfg(
        name="scene",
        kind="camera",
        role="record",
        bind="world",
        eye=eye,
        lookat=lookat,
        up=up,
        projection="perspective",
        fov_deg=fov_deg,
        width=width,
        height=height,
        clipping_range=(0.005, 1000.0),
        update_period=dt,
    )
    mount = camera_mounts((entry,))[0]
    return camera_cfg(mount, update_period=dt, renderer="ovrtx")


def make_wrist_ovrtx_camera(
    name: str,
    robot_mode: str,
    side: str = "single",
    width: int = 640,
    height: int = 640,
    dt: float = 1.0 / 30.0,
):
    """Hand-eye calibrated eye-in-hand Intel RealSense D405 wrist camera (FR3 Robotiq or ALOHA 2 ViperX 300S)."""
    if robot_mode == "franka_robotiq":
        entry = SensorCfg(
            name=name,
            kind="camera",
            role="record",
            bind=ROBOTIQ_BASE_BIND,
            frame="relative",
            eye=LAB_REAL2SIM_WRIST_EYE,
            lookat=LAB_REAL2SIM_WRIST_LOOKAT,
            up=LAB_REAL2SIM_WRIST_UP,
            projection="perspective",
            fov_deg=REALSENSE_D405_FOV_DEG,
            width=width,
            height=height,
            clipping_range=(0.026, 50.0),
            update_period=dt,
        )
    else:
        arm_root = "RobotLeft" if side == "left" else "RobotRight"
        bind = (
            f"{arm_root}/Geometry/aloha_base_link/aloha_shoulder_link/aloha_upper_arm_link/"
            f"aloha_upper_forearm_link/aloha_lower_forearm_link/aloha_wrist_link/aloha_gripper_link/aloha_gripper_base"
        )
        # Official Google DeepMind ALOHA 2 `wrist_cam` pose in `aloha_gripper_base` frame (1.5 mm ahead of D405 glass)
        entry = SensorCfg(
            name=name,
            kind="camera",
            role="record",
            bind=bind,
            frame="relative",
            eye=(0.0, -0.078, 0.011),
            lookat=(0.0, -0.006, 0.118),
            up=(0.0, -0.8295, 0.5585),
            projection="perspective",
            fov_deg=REALSENSE_D405_FOV_DEG,
            width=width,
            height=height,
            clipping_range=(0.010, 50.0),
            update_period=dt,
        )
    mount = camera_mounts((entry,))[0]
    return camera_cfg(mount, update_period=dt, renderer="ovrtx")


def hide_sensor_guides(model, state):
    """Hide Newton non-physical reference sites from OVRTX rays while keeping every collision flag intact."""
    try:
        from newton import ShapeFlags
        flags = model.shape_flags.numpy()
        guides = (flags & int(ShapeFlags.SITE)) != 0
        if guides.any():
            flags[guides] &= ~int(ShapeFlags.VISIBLE)
            model.shape_flags.assign(flags)
            model.bvh_build_shapes(state)
    except Exception:
        pass


@dataclass
class TaskAudioMeta:
    """Metadata mapping this task's physical trace into WorldSonus Video+Text+Physics."""
    material: str = "ceramic_2"
    mechanism: str = "impact"  # impact | scrape | roll | fluid | crumple | granular
    prompt: str = "A robotic arm manipulates an object on a matte laboratory workbench."
    mass_kg: float = 0.15
    damping_scale: float = 1.0
    texture_cutoff_hz: float = 12000.0
    shaker_preset: int = 11
    cavity_pitch_hz: tuple[float, float] | None = None


@dataclass
class BenchTaskDef:
    task_id: str
    modality: str          # 3d | tactile | audio | omni
    robot_mode: str        # franka_robotiq | aloha_bimanual
    title_en: str
    title_zh: str
    duration_s: float
    build_entities: Callable[[], dict[str, Any]]
    controller_factory: Callable[[Any], Any]
    check_success: Callable[[Any], tuple[bool, dict[str, Any]]]
    audio_meta: TaskAudioMeta
    contact_pairs: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = field(default_factory=list)
    camera_eye: tuple[float, float, float] | None = None
    camera_lookat: tuple[float, float, float] | None = None
    camera_up: tuple[float, float, float] | None = None
    camera_fov: float = 50.0
    physics_substeps: int = 4
    post_scene_hook: Callable[[Any], None] | None = None
    video_width: int = 1280
    video_height: int = 960
    num_variants: int = 1
    build_entities_variant: Callable[[int], dict[str, Any]] | None = None
    sample_episode: Callable[[np.random.Generator, int, int], EpisodeSpec] | None = None
    pc_capture_step: int | None = None
    default_episode_seed: int | None = None
    tactile_gripper: bool = False
    use_task_camera_for_aloha: bool = False


class Mp4PipeWriter:
    """Stream raw uint8 RGB frames directly into high-bitrate studio H.264 MP4 via ffmpeg."""

    def __init__(self, path: Path, width: int, height: int, fps: int = 30):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.frames = 0

    def write(self, rgb_u8: np.ndarray):
        assert self.proc.stdin is not None
        self.proc.stdin.write(np.ascontiguousarray(rgb_u8, dtype=np.uint8).tobytes())
        self.frames += 1

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        ret = self.proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.path} (code {ret})")


def resolve_task_camera_with_up(
    task: BenchTaskDef,
    camera_profile: str = "auto",
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], float]:
    """Return `(eye, lookat, up, fov_deg)`.

    When `camera_profile == "lab_real2sim"` (or env `SENSETWIN_CAMERA_PROFILE=lab_real2sim`) on Franka tasks,
    returns the exact hand-eye calibrated lab RealSense D435i pose & FOV (`assets/franka_fr3/handeye/`).
    """
    prof = str(camera_profile or "auto").lower().strip()
    if prof == "auto":
        prof = os.environ.get("SENSETWIN_CAMERA_PROFILE", "lab_real2sim").lower().strip()
    if task.robot_mode == "aloha_bimanual":
        if task.use_task_camera_for_aloha:
            return task.camera_eye, task.camera_lookat, task.camera_up or (0.0, 0.0, 1.0), float(task.camera_fov)
        eye = ALOHA2_CAMERA_EYE
        lookat = ALOHA2_CAMERA_LOOKAT
        if task.camera_lookat is not None:
            lookat = (0.38, task.camera_lookat[1], max(0.15, task.camera_lookat[2] + 0.04))
        fov = max(float(task.camera_fov), ALOHA2_CAMERA_FOV)
        return eye, lookat, (0.0, 0.0, 1.0), fov
    if prof in ("lab_real2sim", "real", "handeye"):
        return (
            tuple(float(v) for v in LAB_REAL2SIM_SCENE_EYE),
            tuple(float(v) for v in LAB_REAL2SIM_SCENE_LOOKAT),
            tuple(float(v) for v in LAB_REAL2SIM_SCENE_UP),
            float(REALSENSE_D435I_FOV_DEG),
        )
    eye = task.camera_eye or (1.28, -0.20, 0.70)
    lookat = task.camera_lookat or (0.38, 0.0, 0.14)
    up = task.camera_up or (0.0, 0.0, 1.0)
    return eye, lookat, up, float(task.camera_fov)


def resolve_task_camera(task: BenchTaskDef) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Return studio camera `(eye, lookat, fov_deg)` (backward-compatible wrapper)."""
    eye, lookat, _, fov = resolve_task_camera_with_up(task, camera_profile="auto")
    return eye, lookat, fov


def _apply_episode_appearance(stage, spec):
    """Author render overrides (lighting, tabletop texture, or solid tone) after studio install."""
    from pxr import Gf, Sdf, UsdLux, UsdShade

    color = spec.params.get("light_color_rgb")
    if color is not None or spec.light_scale != 1.0:
        dome = UsdLux.DomeLight.Get(stage, "/World/Light")
        if dome:
            intensity = dome.GetIntensityAttr()
            intensity.Set(float(intensity.Get()) * spec.light_scale)
            if color is not None:
                dome.GetColorAttr().Set(Gf.Vec3f(*color))

    tex_path = spec.params.get("table_texture_path")
    tone = spec.params.get("table_rgb")
    if tex_path is None and tone is None:
        return
    for path in ("/World/envs/env_0/LabStudio/FeltTop", "/World/envs/env_0/Table"):
        prim = stage.GetPrimAtPath(path)
        if not prim:
            continue
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not mat:
            continue
        shader, _, _ = mat.ComputeSurfaceSource()
        diffuse = shader.GetInput("diffuseColor") if shader else None
        if not diffuse:
            continue
        if tex_path and Path(str(tex_path)).is_file():
            mat_path = str(mat.GetPath())
            st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/EpStReader")
            st_reader.CreateIdAttr("UsdPrimvarReader_float2")
            st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            uv_tex = UsdShade.Shader.Define(stage, f"{mat_path}/EpTableTex")
            uv_tex.CreateIdAttr("UsdUVTexture")
            uv_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex_path)))
            uv_tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            uv_tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            uv_tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            if tone is not None:
                uv_tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                    Gf.Vec4f(float(tone[0]), float(tone[1]), float(tone[2]), 1.0)
                )
            else:
                uv_tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(1.0, 1.0, 1.0, 1.0))
            uv_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
            uv_tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            diffuse.ConnectToSource(uv_tex.ConnectableAPI(), "rgb")
            if "table_roughness" in spec.params:
                rough_in = shader.GetInput("roughness")
                if rough_in:
                    rough_in.DisconnectSource()
                    rough_in.Set(float(spec.params["table_roughness"]))
        elif tone is not None:
            diffuse.DisconnectSource()
            diffuse.Set(Gf.Vec3f(*tone))


class _Kinematics:
    """Sample measured arm joints and calibrated world TCPs at the control rate."""

    def __init__(self, servo, mode, dt):
        self.dt = dt
        self.arms = [servo] if mode == "franka_robotiq" else [servo.left, servo.right]
        self.limits = np.concatenate([
            a.robot.data.joint_pos_limits.torch[0, a.arm_ids].cpu().numpy() for a in self.arms
        ])
        self.q, self.tcp, self.phases = [], [], []

    def sample(self, phase):
        self.tcp.append(np.stack([a.tool_pos()[0].detach().cpu().numpy() for a in self.arms]))
        self.q.append(np.concatenate([
            a.robot.data.joint_pos.torch[0, a.arm_ids].detach().cpu().numpy() for a in self.arms
        ]))
        self.phases.append(phase)

    def metrics(self):
        q = np.asarray(self.q, dtype=np.float64)
        tcp = np.asarray(self.tcp, dtype=np.float64)
        path = np.linalg.norm(np.diff(tcp, axis=0), axis=2).sum(axis=0)
        dq = np.diff(q, axis=0)
        v = np.abs(dq) / self.dt
        margin = np.minimum(q - self.limits[:, 0], self.limits[:, 1] - q)
        mi, mj = np.unravel_index(np.argmin(margin), margin.shape)
        vi, vj = np.unravel_index(np.argmax(v), v.shape) if v.size else (0, 0)
        return {
            "max_tcp_z_m": float(tcp[:, :, 2].max()),
            "min_tcp_z_m": float(tcp[:, :, 2].min()),
            "tcp_path_length_m": float(path.max()),
            "max_joint_span_deg": float(np.rad2deg(np.ptp(q, axis=0).max())),
            "joint_path_l2_rad": float(np.linalg.norm(dq, axis=1).sum()),
            "peak_joint_vel_rad_s": float(v.max(initial=0)),
            "p98_joint_vel_rad_s": float(np.percentile(v, 98)) if v.size else 0.0,
            **({"min_wrist_rotate_margin_deg": float(np.rad2deg(margin[:, [5, 11]].min()))}
               if len(self.arms) == 2 else {}),
            "min_joint_limit_margin_deg": float(np.rad2deg(margin[mi, mj])),
            "start_tcp_m": tcp[0].tolist(),
            "start_q_rad": q[0].tolist(),
            "peak_velocity_step_phase_joint": [int(vi), self.phases[min(vi + 1, len(q) - 1)], int(vj)],
            "min_margin_step_phase_joint": [int(mi) - 1, self.phases[mi], int(mj)],
        }


def _ready_contacts(sim, entities):
    """Count actual robot/prop contacts at the settled initial state."""
    solver = sim.physics_manager._solver
    model, data = solver.mj_model, solver.mjw_data
    names = [model.geom(i).name or "" for i in range(model.ngeom)]
    props = tuple("/" + cfg.prim_path.rsplit("/", 1)[-1] + "/" for cfg in entities.values())
    robot = {i for i, n in enumerate(names) if any(p in n for p in ("/Robot/", "/RobotLeft/", "/RobotRight/"))}
    objects = {i for i, n in enumerate(names) if any(p in n for p in props)}
    if not robot or not objects:
        raise ValueError("Missing ready-pose robot or prop collision geometry")
    count = int(data.nacon.numpy()[0])
    pairs = data.contact.geom.numpy()[:count]
    touching = data.contact.dist.numpy()[:count] <= 0.0
    return sum(1 for i, j in pairs[touching]
               if (i in robot and j in objects) or (j in robot and i in objects))


def _camera_rgb(scene, key: str = "camera_scene"):
    rgb = scene[key].data.output["rgb"][0].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb[..., :3])


def run_benchmark_task(
    task: BenchTaskDef,
    *,
    out_root: Path = OUT_ROOT,
    out_dir: Path | None = None,
    headless: bool = False,
    variant_id: int = 0,
    seed: int | None = None,
    tactile_type: str = "xense",
    camera_profile: str = "auto",
) -> dict[str, Any]:
    """Build studio scene, simulate with Newton 1.6 (+ OVRTX, 3D RGB-D PointCloud, GPU-Taxim Tactile), record metrics."""
    t_start = time.monotonic()
    tactile_type = str(tactile_type).lower().strip()
    out_dir = out_dir if out_dir is not None else (out_root / task.task_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    sim_dt = 1.0 / 240.0
    control_hz = 30
    decimation = int(round((1.0 / control_hz) / sim_dt))  # 8 physics steps per 30 Hz frame

    sim_cfg = ManipulationTaskCfg().sim
    sim_cfg.dt = sim_dt
    sim_cfg.render_interval = decimation
    sim_cfg.device = "cuda:0"
    sim_cfg.physics.num_substeps = task.physics_substeps
    solver = sim_cfg.physics.solver_cfg
    solver.impratio = 10.0
    solver.iterations = 80
    solver.nconmax = 2048
    solver.njmax = 8192
    sim_cfg.physics.collision_cfg.rigid_contact_max = 4096

    entities = task.build_entities_variant(variant_id) if task.build_entities_variant is not None else task.build_entities()
    if seed is None:
        seed = task.default_episode_seed
    if seed is not None and task.sample_episode is not None:
        ep_spec = task.sample_episode(np.random.default_rng(seed), variant_id, seed)
    else:
        ep_spec = EpisodeSpec(seed=int(seed or 0), variant_id=int(variant_id))

    eye, lookat, cam_up, cam_fov = resolve_task_camera_with_up(task, camera_profile=camera_profile)

    if not headless:
        eye = tuple(np.add(eye, ep_spec.cam_eye_jitter))
        lookat = tuple(np.add(lookat, ep_spec.cam_lookat_jitter))

    tbl = table_cfg()
    if task.robot_mode == "aloha_bimanual":
        tbl.spawn.size = ALOHA2_TABLE_SIZE
        tbl.init_state.pos = ALOHA2_TABLE_POS
    else:
        tbl.spawn.size = (0.96, 1.44, 0.05)
        tbl.init_state.pos = (0.34, 0.0, -0.025)

    use_tactile_hw = (tactile_type != "none") and (task.modality in ("tactile", "omni"))

    attrs: dict[str, Any] = {
        "table": tbl,
        "light": AssetBaseCfg(
            prim_path="/World/Light",
            spawn=DomeLightCfg(color=(0.92, 0.94, 0.98), intensity=550.0),
        ),
    }
    if not headless:
        attrs["camera_scene"] = make_ovrtx_camera(
            eye=eye, lookat=lookat, fov_deg=cam_fov,
            width=task.video_width, height=task.video_height, dt=1.0 / control_hz, up=cam_up,
        )
        if task.robot_mode == "franka_robotiq":
            attrs["camera_wrist"] = make_wrist_ovrtx_camera(
                "wrist", task.robot_mode, "single",
                width=task.video_width, height=task.video_height, dt=1.0 / control_hz,
            )
        else:
            attrs["camera_wrist_left"] = make_wrist_ovrtx_camera(
                "wrist_left", task.robot_mode, "left",
                width=task.video_width, height=task.video_height, dt=1.0 / control_hz,
            )
            attrs["camera_wrist_right"] = make_wrist_ovrtx_camera(
                "wrist_right", task.robot_mode, "right",
                width=task.video_width, height=task.video_height, dt=1.0 / control_hz,
            )

    if task.robot_mode == "franka_robotiq":
        attrs["robot"] = make_franka_robotiq_cfg(
            "{ENV_REGEX_NS}/Robot", tactile=use_tactile_hw, tactile_type=tactile_type
        )
    elif task.robot_mode == "aloha_bimanual":
        attrs["robot_left"] = make_aloha_cfg(
            "{ENV_REGEX_NS}/RobotLeft",
            ALOHA2_LEFT_BASE_POS,
            ALOHA2_LEFT_BASE_YAW,
            tactile=use_tactile_hw,
            tactile_type=tactile_type,
        )
        attrs["robot_right"] = make_aloha_cfg(
            "{ENV_REGEX_NS}/RobotRight",
            ALOHA2_RIGHT_BASE_POS,
            ALOHA2_RIGHT_BASE_YAW,
            tactile=use_tactile_hw,
            tactile_type=tactile_type,
        )
    else:
        raise ValueError(f"Unsupported robot_mode: {task.robot_mode}")

    attrs.update(entities)
    annotations = {k: Any for k in attrs}
    SceneCls = configclass(type(f"Scene_{task.task_id}", (InteractiveSceneCfg,), {"__annotations__": annotations, **attrs}))

    sim = SimulationContext(sim_cfg)
    scene_cfg = SceneCls(num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False)
    scene = InteractiveSceneWarp(scene_cfg)

    from isaaclab_newton.physics import NewtonManager
    NewtonManager.request_extended_contact_attribute("force")
    NewtonManager._report_contacts = True

    sim.reset()
    scene.reset()
    for rname in ("robot", "robot_left", "robot_right"):
        if rname in scene.articulations:
            art = scene.articulations[rname]
            art.write_joint_state_to_sim(art.data.default_joint_pos, art.data.default_joint_vel)
            art.set_joint_position_target(art.data.default_joint_pos)
    scene.write_data_to_sim()
    sim.forward()
    scene.update(0.0)
    NewtonManager._report_contacts = True
    if sim.physics_manager.get_contacts().force is None:
        sim.physics_manager._initialize_contacts()

    hide_sensor_guides(sim.physics_manager.get_model(), sim.physics_manager.get_state_0())

    if not headless:
        stage = get_current_stage()
        if task.robot_mode == "aloha_bimanual":
            install_aloha2_workcell(stage, scene.env_origins[0].tolist())
        else:
            install_lab_studio(stage, scene.env_origins[0].tolist(), robot_mode=task.robot_mode)
        if task.post_scene_hook is not None:
            task.post_scene_hook(stage)
        _apply_episode_appearance(stage, ep_spec)
        for cam_key in ("camera_scene", "camera_wrist", "camera_wrist_left", "camera_wrist_right"):
            if cam_key in scene.sensors:
                renderer = sim.render_context.get_renderer(scene[cam_key].cfg.renderer_cfg)
                if getattr(renderer, "invalidate_stage", None) is not None:
                    renderer.invalidate_stage()
        sim.render_context.reset_transform_cadence()
        try:
            _scratch_warm = np.ones((6 * 1024, 1024 * 1024), dtype=np.uint8)
            del _scratch_warm
        except Exception:
            pass

    if task.robot_mode == "franka_robotiq":
        servo = FrankaRobotiqServo(scene["robot"], dt=1.0 / control_hz)
    else:
        servo = AlohaBimanualServo(scene["robot_left"], scene["robot_right"], dt=1.0 / control_hz)

    pair_monitors: dict[str, PairNormalForce] = {}
    for pname, body_a, body_b in task.contact_pairs:
        try:
            pair_monitors[pname] = PairNormalForce(sim.physics_manager, body_a, body_b, 1, "cuda:0")
        except Exception as exc:
            print(f"[{task.task_id}] warn: PairNormalForce {pname} skipped: {exc}", flush=True)

    pad_monitors = (
        build_per_pad_force_monitors(sim.physics_manager, task.robot_mode, entities, "cuda:0")
        if use_tactile_hw
        else {}
    )

    pc_sensor = (
        MetricDepthPointCloudSensor(eye=eye, lookat=lookat, fov_deg=cam_fov, up=cam_up)
        if (not headless and task.modality in ("3d", "omni"))
        else None
    )
    vt_sensor = (
        VisuoTactileSensor(robot_mode=task.robot_mode, tactile_type=tactile_type)
        if (not headless and use_tactile_hw)
        else None
    )

    if seed is not None and (ep_spec.entity_poses or ep_spec.robot_joint_noise):
        from sensetwin.envs.sim2real_bench.collector import _hot_reset_episode
        default_entity_poses = {
            ename: scene[ename].data.root_link_pose_w.torch[0:1, :7].clone()
            for ename in entities
            if hasattr(scene[ename], "data") and hasattr(scene[ename].data, "root_link_pose_w")
        }
        _hot_reset_episode(sim, scene, servo, entities, default_entity_poses, ep_spec, task.robot_mode, sim_dt, headless)

    ctx = SimpleNamespace(
        task=task,
        sim=sim,
        scene=scene,
        servo=servo,
        pair_monitors=pair_monitors,
        pair_forces={k: 0.0 for k in pair_monitors},
        pad_forces={k: 0.0 for k in pad_monitors},
        max_finger_force=0.0,
        on_post_physics=None,
        dt=1.0 / control_hz,
        step_idx=0,
        time_s=0.0,
        device="cuda:0",
        custom_events=[],
        custom_activity=0.0,
        custom_speed=0.0,
        fill_fraction=0.0,
        phase="init",
        ep_spec=ep_spec,
    )
    ctx.emit = lambda energy_j, kind="event": ctx.custom_events.append((float(ctx.time_s), float(energy_j), str(kind)))

    controller = task.controller_factory(ctx)
    contact_substep = getattr(ctx, "on_contact_substep", None)
    total_steps = int(round(task.duration_s * control_hz))

    writer = None
    wrist_writers: dict[str, Mp4PipeWriter] = {}
    multi_writer = None
    if not headless:
        writer = Mp4PipeWriter(out_dir / "third_view_640x640.mp4", task.video_width, task.video_height, fps=control_hz)
        if task.robot_mode == "franka_robotiq":
            wrist_writers["camera_wrist"] = Mp4PipeWriter(out_dir / "wrist_640x640.mp4", task.video_width, task.video_height, fps=control_hz)
            multi_writer = Mp4PipeWriter(out_dir / "multiview_preview.mp4", task.video_width * 2, task.video_height, fps=control_hz)
        else:
            wrist_writers["camera_wrist_left"] = Mp4PipeWriter(out_dir / "wrist_left_640x640.mp4", task.video_width, task.video_height, fps=control_hz)
            wrist_writers["camera_wrist_right"] = Mp4PipeWriter(out_dir / "wrist_right_640x640.mp4", task.video_width, task.video_height, fps=control_hz)
            multi_writer = Mp4PipeWriter(out_dir / "multiview_preview.mp4", task.video_width * 3, task.video_height, fps=control_hz)

    def _write_all_views(save_start: bool = False):
        rgb_third = _camera_rgb(scene, "camera_scene")
        writer.write(rgb_third)
        w_imgs = {}
        for wk, ww in wrist_writers.items():
            w_rgb = _camera_rgb(scene, wk)
            ww.write(w_rgb)
            w_imgs[wk] = w_rgb
        if multi_writer is not None:
            if task.robot_mode == "franka_robotiq":
                panel = np.concatenate([rgb_third, w_imgs["camera_wrist"]], axis=1)
            else:
                panel = np.concatenate([w_imgs["camera_wrist_left"], rgb_third, w_imgs["camera_wrist_right"]], axis=1)
            multi_writer.write(panel)
            if save_start:
                Image.fromarray(panel).save(out_dir / "keyframe_multiview_start.png")
        if save_start:
            Image.fromarray(rgb_third).save(out_dir / "keyframe_start.png")
            if "camera_wrist" in w_imgs:
                Image.fromarray(w_imgs["camera_wrist"]).save(out_dir / "keyframe_wrist_start.png")
        return rgb_third

    times, forces, speeds, activities, fills = [], [], [], [], []
    tactile_forces, tactile_indents, tactile_areas = [], [], []
    best_tactile_snap = None
    best_tactile_score = -1.0
    pc_mid_cap = None
    prev_obj_pos: dict[str, np.ndarray] = {}

    ready = getattr(ctx, "tabletop_ready", False)
    for sub in range(8):
        sim.step(render=ready and not headless and sub == 7)
        scene.update(sim_dt)
    telemetry = _Kinematics(ctx.servo, task.robot_mode, ctx.dt)
    gate = InterArmGate(ctx) if task.robot_mode == "aloha_bimanual" else None
    if gate is not None:
        gate.sample(-1, "ready")
    telemetry.sample("ready")
    ready_contacts = _ready_contacts(sim, entities) if ready else None
    if ready and writer is not None:
        _write_all_views(save_start=True)
    for ename in entities:
        ent = scene[ename]
        if hasattr(ent, "data") and hasattr(ent.data, "root_link_pose_w"):
            prev_obj_pos[ename] = ent.data.root_link_pose_w.torch[0, :3].detach().cpu().numpy().copy()

    mid_step = total_steps // 2
    end_step = total_steps - 2

    sim_diverged = False
    for step in range(total_steps):
        ctx.step_idx = step
        ctx.time_s = step / float(control_hz)
        ctx.custom_activity = 0.0
        ctx.custom_speed = 0.0

        try:
            controller.step(ctx)
        except (torch._C._LinAlgError, ValueError, RuntimeError) as exc:
            if "not finite" in str(exc).lower() or "nan" in str(exc).lower():
                sim_diverged = True
                break
            raise
        scene.write_data_to_sim()

        max_force = 0.0
        pad_force_peaks = {k: 0.0 for k in pad_monitors}
        for pname in pair_monitors:
            ctx.pair_forces[pname] = 0.0
        for sub in range(decimation):
            do_render = (not headless) and (sub == decimation - 1)
            sim.step(render=do_render)
            scene.update(sim_dt)
            if gate is not None:
                gate.contacts(step)
            for pname, pm in pair_monitors.items():
                val = float(pm.read().max().item())
                if math.isfinite(val):
                    if val > ctx.pair_forces[pname]:
                        ctx.pair_forces[pname] = val
                    if val > max_force:
                        max_force = val
            if contact_substep is not None:
                contact_substep(ctx, ctx.time_s + (sub + 1)*sim_dt)
            for pk, pmon in pad_monitors.items():
                fval = float(pmon.read().max().item())
                if math.isfinite(fval) and fval > pad_force_peaks[pk]:
                    pad_force_peaks[pk] = fval

        if gate is not None:
            gate.sample(step, ctx.phase)
        telemetry.sample(ctx.phase)
        max_finger_force = max(pad_force_peaks.values(), default=0.0)
        ctx.pad_forces = dict(pad_force_peaks)
        ctx.max_finger_force = max_finger_force
        if getattr(ctx, 'on_post_physics', None) is not None:
            ctx.on_post_physics(ctx)

        if hasattr(ctx, "episode_end_step"):
            total_steps = min(total_steps, ctx.episode_end_step + 1)
            end_step = total_steps - 2
        max_obj_speed = ctx.custom_speed
        for ename in entities:
            ent = scene[ename]
            if hasattr(ent, "data") and hasattr(ent.data, "root_link_pose_w"):
                p = ent.data.root_link_pose_w.torch[0, :3].detach().cpu().numpy()
                if ename in prev_obj_pos:
                    sp = float(np.linalg.norm(p - prev_obj_pos[ename]) * control_hz)
                    if sp > max_obj_speed:
                        max_obj_speed = sp
                prev_obj_pos[ename] = p.copy()

        if not headless and writer is not None:
            if not ready or step < total_steps - 1:
                rgb_np = _write_all_views(save_start=False)
            else:
                rgb_np = _camera_rgb(scene, "camera_scene")

            pc_step = task.pc_capture_step if getattr(task, "pc_capture_step", None) is not None else mid_step
            if step == 4 and not ready:
                Image.fromarray(rgb_np).save(out_dir / "keyframe_start.png")
            if step == mid_step:
                Image.fromarray(rgb_np).save(out_dir / "keyframe_mid.png")
            if step == pc_step:
                if pc_sensor is not None:
                    try:
                        pc_mid_cap = pc_sensor.capture(
                            sim.physics_manager.get_model(),
                            sim.physics_manager.get_state_0(),
                            rgb_np,
                        )
                    except Exception as exc:
                        print(f"[{task.task_id}] warn: 3D pointcloud capture failed: {exc}", flush=True)
            elif step == end_step:
                Image.fromarray(rgb_np).save(out_dir / "keyframe_end.png")

            if vt_sensor is not None and (step % 3 == 0):
                try:
                    snap = vt_sensor.read(
                        sim.physics_manager.get_model(),
                        sim.physics_manager.get_state_0(),
                        scene,
                        force_n=max(max_finger_force, max_force),
                        pad_forces=pad_force_peaks if pad_force_peaks else None,
                    )
                    all_pads = list(snap["pads"].values())
                    pk_ind = max(p["peak_mm"] for p in all_pads)
                    tot_area = sum(p["area_mm2"] for p in all_pads)
                    tactile_forces.append(max(max_finger_force, max_force))
                    tactile_indents.append(pk_ind)
                    tactile_areas.append(tot_area)
                    # Prefer frames where multiple pads / both arms are actively gripping
                    active_pads = sum(1 for p in all_pads if p["peak_mm"] > 0.08)
                    score = pk_ind * 10.0 + 3.5 * active_pads + 0.02 * tot_area + 0.08 * max_finger_force
                    if score > best_tactile_score:
                        best_tactile_score = score
                        best_tactile_snap = snap
                except Exception as exc:
                    if step == 0:
                        print(f"[{task.task_id}] warn: VisuoTactile read failed: {exc}", flush=True)

        if ctx.custom_activity > 0.0:
            active_val = float(ctx.custom_activity)
        elif max_force > 0.25 and max_obj_speed > 0.025:
            active_val = float(min(1.0, max_obj_speed / 0.15))
        else:
            active_val = 0.0

        times.append(ctx.time_s)
        forces.append(max_force if (active_val > 0.0 or max_obj_speed > 0.015) else 0.0)
        speeds.append(max_obj_speed if max_obj_speed > 0.012 else 0.0)
        activities.append(active_val)
        fills.append(float(ctx.fill_fraction))
        if step + 1 == total_steps:
            break

    if writer is not None:
        writer.close()
        for ww in wrist_writers.values():
            ww.close()
        if multi_writer is not None:
            multi_writer.close()
        import shutil as _shutil
        _shutil.copy2(out_dir / "third_view_640x640.mp4", out_dir / "video_silent.mp4")

    if sim_diverged:
        ok, task_metrics = False, {"sim_diverged": True, "step": int(ctx.step_idx), "phase": str(ctx.phase)}
    else:
        ok, task_metrics = task.check_success(ctx)

    if "phase_frames" not in task_metrics:
        phase_frames = {}
        for frame, phase in enumerate(telemetry.phases[1:]):
            phase_frames.setdefault(phase, frame)
        task_metrics["phase_frames"] = phase_frames
    task_metrics["kinematics"] = telemetry.metrics()
    if gate is not None:
        ok = gate.apply(ok, task_metrics)
    if ready:
        task_metrics["ready_robot_prop_contacts"] = ready_contacts

    pc_count = 0
    if pc_mid_cap is not None and pc_sensor is not None:
        pc_count = int(len(pc_mid_cap["points_xyz"]))
        np.savez_compressed(
            out_dir / "pointcloud_3d.npz",
            depth_m=pc_mid_cap["depth_m"],
            valid_mask=pc_mid_cap["valid_mask"],
            points_xyz=pc_mid_cap["points_xyz"],
            points_rgb=pc_mid_cap["points_rgb"],
            K=pc_mid_cap["K"],
            eye=pc_mid_cap["eye"],
            R_c2w=pc_mid_cap["R_c2w"],
        )
        pc_sensor.render_diagnostic_panel(pc_mid_cap, out_dir / "keyframe_3d_pc.png", title=task.task_id)

    tactile_peak_mm = 0.0
    tactile_peak_area_mm2 = 0.0
    if best_tactile_snap is not None and vt_sensor is not None:
        tactile_peak_mm = float(max(tactile_indents) if tactile_indents else 0.0)
        tactile_peak_area_mm2 = float(max(tactile_areas) if tactile_areas else 0.0)
        npz_payload: dict[str, Any] = dict(
            tactile_type=np.asarray([tactile_type]),
            force_n=np.asarray(tactile_forces, dtype=np.float32),
            peak_indent_mm=np.asarray(tactile_indents, dtype=np.float32),
            contact_area_mm2=np.asarray(tactile_areas, dtype=np.float32),
            left_rgb=best_tactile_snap["left"]["rgb_native"],
            left_indent_mm=best_tactile_snap["left"]["indent_native_mm"],
            right_rgb=best_tactile_snap["right"]["rgb_native"],
            right_indent_mm=best_tactile_snap["right"]["indent_native_mm"],
        )
        for p_k, p_v in best_tactile_snap["pads"].items():
            npz_payload[f"{p_k}_rgb"] = p_v["rgb_native"]
            npz_payload[f"{p_k}_indent_mm"] = p_v["indent_native_mm"]
        np.savez_compressed(out_dir / "tactile_stream.npz", **npz_payload)
        vt_sensor.render_tactile_panel(best_tactile_snap, out_dir / "keyframe_tactile.png", title=task.task_id)

    forces_arr = np.asarray(forces, dtype=np.float64)
    speeds_arr = np.asarray(speeds, dtype=np.float64)
    times_arr = np.asarray(times, dtype=np.float64)
    act_arr = np.asarray(activities, dtype=np.float64)
    fill_arr = np.asarray(fills, dtype=np.float64)

    impulses = list(ctx.custom_events)
    df = np.diff(forces_arr, prepend=0.0)
    last_auto_t = -1.0
    for idx in range(4, len(df)):
        if df[idx] > 2.0 and (speeds_arr[idx] > 0.025 or forces_arr[idx - 1] < 0.25):
            if times_arr[idx] - last_auto_t >= 0.12:
                e_j = float(min(0.08, max(0.002, 0.0018 * df[idx] * (0.15 + speeds_arr[idx]))))
                impulses.append((float(times_arr[idx]), e_j, "contact_impact"))
                last_auto_t = float(times_arr[idx])
    impulses.sort(key=lambda x: x[0])

    if not headless:
        np.savez(
            out_dir / "contact_driver.npz",
            times=times_arr,
            force_n=forces_arr,
            speed_m_s=speeds_arr,
            activity=act_arr,
            fill_fraction=fill_arr,
            impulse_times=np.asarray([e[0] for e in impulses], dtype=np.float64),
            impulse_energy_j=np.asarray([e[1] for e in impulses], dtype=np.float64),
            duration_s=np.asarray([total_steps / control_hz], dtype=np.float64),
        )

    hw_name = ("OpenViTac XenseWS" if tactile_type == "xense" else "GelSight Mini") if use_tactile_hw else "Stock"
    report = {
        "task_id": task.task_id,
        "modality": task.modality,
        "robot_mode": task.robot_mode,
        "tactile_hardware": hw_name,
        "tactile_type": tactile_type if use_tactile_hw else "none",
        "title_en": task.title_en,
        "title_zh": task.title_zh,
        "success": bool(ok),
        "metrics": task_metrics,
        "duration_s": total_steps / control_hz,
        "frames": writer.frames if writer is not None else total_steps,
        "peak_force_n": float(forces_arr.max(initial=0.0)),
        "impulse_count": len(impulses),
        "pointcloud_3d_pts": pc_count,
        "tactile_peak_indent_mm": round(tactile_peak_mm, 3),
        "tactile_peak_area_mm2": round(tactile_peak_area_mm2, 1),
        "audio_meta": {
            "material": task.audio_meta.material,
            "mechanism": task.audio_meta.mechanism,
            "prompt": task.audio_meta.prompt,
            "mass_kg": task.audio_meta.mass_kg,
            "damping_scale": task.audio_meta.damping_scale,
            "texture_cutoff_hz": task.audio_meta.texture_cutoff_hz,
            "shaker_preset": task.audio_meta.shaker_preset,
            "cavity_pitch_hz": list(task.audio_meta.cavity_pitch_hz) if task.audio_meta.cavity_pitch_hz else None,
        },
        "elapsed_s": round(time.monotonic() - t_start, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    sim.clear_instance()
    mode_tag = "HEADLESS" if headless else f"DONE({tactile_type})"
    print(
        f"[{task.task_id}] {mode_tag} success={ok} pc={pc_count} tac={tactile_peak_mm:.2f}mm/{tactile_peak_area_mm2:.0f}mm2 "
        f"peakF={report['peak_force_n']:.2f}N impulses={len(impulses)} elapsed={report['elapsed_s']}s metrics={task_metrics}",
        flush=True,
    )
    return report
