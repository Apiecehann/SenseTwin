"""Robot, sensor and task definitions shared by Bench entry points."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from pathlib import Path
from typing import Any, Callable

from sensetwin.assets.cache import cache_root
from sensetwin.paths import REPO_ROOT
from sensetwin.envs.sim2real_bench.aloha_workcell import (
    ALOHA2_LEFT_BASE_POS,
    ALOHA2_LEFT_BASE_YAW,
    ALOHA2_RIGHT_BASE_POS,
    ALOHA2_RIGHT_BASE_YAW,
)
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec
from sensetwin.robots.aloha_usd import (
    ALOHA_READY_QPOS,
    ARM_JOINTS,
    GRIPPER_JOINTS,
    build_aloha_arm_usd,
)
from sensetwin.robots.profiles import robot_profile
from sensetwin.robots.tactile_grippers import (
    build_aloha_gelsight_usd,
    build_aloha_xense_usd,
    build_franka_robotiq_gelsight_usd,
    build_franka_robotiq_xense_usd,
)
from sensetwin.sensors.kinds import SensorCfg
from sensetwin.sensors.presets import realsense_d405_wrist
from sensetwin.sensors.vision.camera import camera_cfg, camera_mounts
from sensetwin.sim.backends import (
    ArticulationCfg,
    ImplicitActuatorCfg,
    MujocoRigidBodyPropertiesCfg,
    UsdFileCfg,
)

OUT_ROOT = REPO_ROOT / "outputs" / "sim2real_bench"
TACTILE_TYPES: tuple[str, ...] = ("xense", "gelsight", "none")


def normalize_tactile_type(tactile_type: str | None) -> str:
    """Validates and normalizes a tactile sensor selection."""
    kind = str("none" if tactile_type is None else tactile_type).lower().strip()
    if kind not in TACTILE_TYPES:
        raise ValueError(
            f"Unsupported tactile_type={tactile_type!r}; "
            f"expected one of {TACTILE_TYPES}"
        )
    return kind


def make_aloha_cfg(
    prim_path: str,
    pos: tuple[float, float, float] = ALOHA2_LEFT_BASE_POS,
    yaw_rad: float = ALOHA2_LEFT_BASE_YAW,
    *,
    tactile: bool = False,
    tactile_type: str = "xense",
) -> ArticulationCfg:
    """Builds one ALOHA ViperX arm, optionally with tactile fingers."""
    kind = normalize_tactile_type(tactile_type)
    if tactile and kind != "none":
        usd = (
            build_aloha_xense_usd()
            if kind == "xense"
            else build_aloha_gelsight_usd()
        )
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


def _franka_tactile_rigid_usd(
    tactile_type: str = "xense",
) -> str:
    """Builds the Bench rigid tactile Robotiq asset."""
    from pxr import Usd, UsdPhysics

    out, src = _rigid_usd_paths(tactile_type)
    if out.is_file() and out.stat().st_mtime >= src.stat().st_mtime:
        return str(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.Open(str(src))
    _enable_rigid_pads(stage, UsdPhysics)
    stage.Flatten().Export(str(out))
    return str(out)


def _rigid_usd_paths(
    tactile_type: str,
) -> tuple[Path, Path]:
    kind = str(tactile_type).lower().strip()
    if kind == "xense":
        out = (
            cache_root()
            / "models"
            / "robot-composites"
            / "fr3-robotiq-xense-rigid-v1.usdc"
        )
        return out, Path(build_franka_robotiq_xense_usd())
    out = (
        cache_root()
        / "models"
        / "robot-composites"
        / "fr3-robotiq-gelsight-rigid-v1.usdc"
    )
    return out, Path(build_franka_robotiq_gelsight_usd())


def _enable_rigid_pads(stage: Any, physics_api: Any) -> None:
    for side in ("left", "right"):
        _enable_pad_side(stage, side, physics_api)


def _enable_pad_side(
    stage: Any,
    side: str,
    physics_api: Any,
) -> None:
    pad = (
        "/Robot/gripper/Geometry/base_mount/base/"
        f"{side}_spring_link/{side}_follower/{side}_pad"
    )
    for rigid in (f"{side}_pad1", f"{side}_pad2"):
        prim = stage.GetPrimAtPath(f"{pad}/{rigid}")
        if prim.IsValid() and prim.HasAPI(
            physics_api.CollisionAPI
        ):
            physics_api.CollisionAPI(
                prim
            ).GetCollisionEnabledAttr().Set(True)


def make_franka_robotiq_cfg(
    prim_path: str = "{ENV_REGEX_NS}/Robot",
    *,
    tactile: bool = False,
    tactile_type: str = "xense",
) -> ArticulationCfg:
    """Builds the Bench Franka plus Robotiq articulation."""
    kind = normalize_tactile_type(tactile_type)
    profile = robot_profile("franka_robotiq")
    cfg = profile.articulation(
        prim_path,
        scripted=True,
        gravity_compensated=True,
        joint_pos=profile.ready_pose("top"),
    )
    if tactile and kind != "none":
        cfg.spawn.usd_path = _franka_tactile_rigid_usd(kind)
    from .franka_wrist_cad import _franka_with_d405_usd

    cfg.spawn.usd_path = _franka_with_d405_usd(cfg.spawn.usd_path)
    cfg.init_state.pos = (0.0, 0.0, 0.004)
    return cfg


def make_ovrtx_camera(
    eye: tuple[float, float, float] = (1.28, -0.20, 0.70),
    lookat: tuple[float, float, float] = (0.38, 0.0, 0.14),
    fov_deg: float = 50.0,
    width: int = 1280,
    height: int = 960,
    dt: float = 1.0 / 30.0,
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
):
    """Builds one world-mounted OVRTX camera."""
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


def wrist_camera_entry(name, robot_mode, side, renderer, width, height, *, role="observe", dt=0.0):
    """Resolve the calibrated wrist camera onto the requested arm in the workcell."""
    wrist = realsense_d405_wrist(
        name=name, robot=robot_mode, role=role, renderer=renderer,
        width=width, height=height, update_period=dt,
    )
    if robot_mode == "franka_robotiq":
        return replace(wrist, frame="relative")
    chain = ("Geometry/aloha_base_link/aloha_shoulder_link/aloha_upper_arm_link/"
             "aloha_upper_forearm_link/aloha_lower_forearm_link/aloha_wrist_link/"
             "aloha_gripper_link/aloha_gripper_base")
    arm = "RobotLeft" if side == "left" else "RobotRight"
    return replace(wrist, frame="relative", bind=f"{arm}/{chain}")


def make_wrist_ovrtx_camera(name, robot_mode, side="single", width=640, height=640, dt=1.0 / 30.0):
    entry = wrist_camera_entry(name, robot_mode, side, "ovrtx", width, height, role="record", dt=dt)
    return camera_cfg(camera_mounts((entry,))[0], update_period=dt, renderer="ovrtx")


def hide_sensor_guides(model: Any, state: Any) -> None:
    """Hides non-physical sensor guide sites from OVRTX."""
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
    """Metadata mapping a task trace into WorldSonus synthesis."""

    material: str = "ceramic_2"
    mechanism: str = "impact"
    prompt: str = "A robotic arm manipulates an object."
    mass_kg: float = 0.15
    damping_scale: float = 1.0
    texture_cutoff_hz: float = 12000.0
    shaker_preset: int = 11
    cavity_pitch_hz: tuple[float, float] | None = None


@dataclass
class BenchTaskDef:
    """Task-specific inputs consumed by the native Bench environment."""

    task_id: str
    modality: str
    robot_mode: str
    title_en: str
    title_zh: str
    duration_s: float
    build_entities: Callable[[], dict[str, Any]]
    controller_factory: Callable[[Any], Any]
    check_success: Callable[[Any], tuple[bool, dict[str, Any]]]
    audio_meta: TaskAudioMeta
    contact_pairs: list[
        tuple[str, tuple[str, ...], tuple[str, ...]]
    ] = field(default_factory=list)
    camera_eye: tuple[float, float, float] | None = None
    camera_lookat: tuple[float, float, float] | None = None
    camera_fov: float = 50.0
    physics_substeps: int = 4
    post_scene_hook: Callable[[Any], None] | None = None
    num_variants: int = 1
    build_entities_variant: Callable[[int], dict[str, Any]] | None = None
    sample_episode: (
        Callable[[Any, int, int], EpisodeSpec] | None
    ) = None
    video_width: int = 1280
    video_height: int = 960
    camera_up: tuple[float, float, float] | None = None
    pc_capture_step: int | None = None
    default_episode_seed: int | None = None
    timed_waypoints: bool = False
    tactile_gripper: bool = False
    use_task_camera_for_aloha: bool = False
