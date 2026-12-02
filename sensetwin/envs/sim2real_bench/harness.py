"""Unified Sim2Real benchmark harness: Newton 1.6 + Official ALOHA 2 / Lab-Real2Sim Studio + 3D PointCloud + GPU-Taxim Dual Tactile (`XenseWS` & `GelSight Mini`) + WorldSonus."""
from __future__ import annotations

import json
import math
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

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
from sensetwin.sensors.vision.camera import camera_cfg, camera_mounts
from sensetwin.sim.backends import (
    ArticulationCfg,
    AssetBaseCfg,
    DomeLightCfg,
    ImplicitActuatorCfg,
    InteractiveSceneCfg,
    MujocoRigidBodyPropertiesCfg,
    UsdFileCfg,
    configclass,
)
from sensetwin.sim.backends.newton_pair_force import PairNormalForce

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
):
    entry = SensorCfg(
        name="scene",
        kind="camera",
        role="record",
        bind="world",
        eye=eye,
        lookat=lookat,
        up=(0.0, 0.0, 1.0),
        projection="perspective",
        fov_deg=fov_deg,
        width=width,
        height=height,
        clipping_range=(0.005, 1000.0),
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
    camera_fov: float = 50.0
    physics_substeps: int = 4
    post_scene_hook: Callable[[Any], None] | None = None
    video_width: int = 1280
    video_height: int = 960
    num_variants: int = 1
    build_entities_variant: Callable[[int], dict[str, Any]] | None = None
    sample_episode: Callable[[np.random.Generator, int, int], EpisodeSpec] | None = None


class Mp4PipeWriter:
    """Stream raw uint8 RGB frames directly into high-bitrate studio H.264 MP4 via ffmpeg."""

    def __init__(self, path: Path, width: int, height: int, fps: int = 30):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_bin = __import__("shutil").which("ffmpeg") or __import__("imageio_ffmpeg").get_ffmpeg_exe()
        cmd = [
            ffmpeg_bin, "-y", "-loglevel", "error",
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


def resolve_task_camera(task: BenchTaskDef) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Return studio camera `(eye, lookat, fov_deg)` adapted for forward-facing 54 cm ALOHA 2 workcell."""
    if task.robot_mode == "aloha_bimanual":
        eye = ALOHA2_CAMERA_EYE
        lookat = ALOHA2_CAMERA_LOOKAT
        if task.camera_lookat is not None:
            lookat = (0.38, task.camera_lookat[1], max(0.15, task.camera_lookat[2] + 0.04))
        fov = max(float(task.camera_fov), ALOHA2_CAMERA_FOV)
        return eye, lookat, fov
    eye = task.camera_eye or (1.28, -0.20, 0.70)
    lookat = task.camera_lookat or (0.38, 0.0, 0.14)
    return eye, lookat, float(task.camera_fov)


def run_benchmark_task(
    task: BenchTaskDef,
    *,
    out_root: Path = OUT_ROOT,
    out_dir: Path | None = None,
    headless: bool = False,
    variant_id: int = 0,
    seed: int | None = None,
    tactile_type: str = "xense",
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
    eye, lookat, cam_fov = resolve_task_camera(task)

    tbl = table_cfg()
    if task.robot_mode == "aloha_bimanual":
        tbl.spawn.size = ALOHA2_TABLE_SIZE
        tbl.init_state.pos = ALOHA2_TABLE_POS
    else:
        tbl.spawn.size = (0.96, 1.44, 0.05)
        tbl.init_state.pos = (0.34, 0.0, -0.025)

    use_tactile_hw = task.modality in ("tactile", "omni")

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
        cam_sensor = scene["camera_scene"]
        renderer = sim.render_context.get_renderer(cam_sensor.cfg.renderer_cfg)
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
        MetricDepthPointCloudSensor(eye=eye, lookat=lookat, fov_deg=cam_fov)
        if (not headless and task.modality in ("3d", "omni"))
        else None
    )
    vt_sensor = (
        VisuoTactileSensor(robot_mode=task.robot_mode, tactile_type=tactile_type)
        if (not headless and use_tactile_hw)
        else None
    )

    if seed is not None and task.sample_episode is not None:
        ep_spec = task.sample_episode(np.random.default_rng(seed), variant_id, seed)
    else:
        ep_spec = EpisodeSpec(seed=int(seed or 0), variant_id=int(variant_id))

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
    total_steps = int(round(task.duration_s * control_hz))

    writer = None if headless else Mp4PipeWriter(out_dir / "video_silent.mp4", task.video_width, task.video_height, fps=control_hz)

    times, forces, speeds, activities, fills = [], [], [], [], []
    tactile_forces, tactile_indents, tactile_areas = [], [], []
    best_tactile_snap = None
    best_tactile_score = -1.0
    pc_mid_cap = None
    prev_obj_pos: dict[str, np.ndarray] = {}

    for _ in range(8):
        sim.step(render=False)
        scene.update(sim_dt)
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
            for pname, pm in pair_monitors.items():
                val = float(pm.read().max().item())
                if math.isfinite(val):
                    if val > ctx.pair_forces[pname]:
                        ctx.pair_forces[pname] = val
                    if val > max_force:
                        max_force = val
            for pk, pmon in pad_monitors.items():
                fval = float(pmon.read().max().item())
                if math.isfinite(fval) and fval > pad_force_peaks[pk]:
                    pad_force_peaks[pk] = fval

        max_finger_force = max(pad_force_peaks.values(), default=0.0)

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
            rgb_t = scene["camera_scene"].data.output["rgb"][0]
            rgb_np = rgb_t.detach().cpu().numpy()
            if rgb_np.dtype != np.uint8:
                rgb_np = np.clip(rgb_np * 255.0, 0, 255).astype(np.uint8)
            if rgb_np.shape[-1] == 4:
                rgb_np = rgb_np[..., :3]
            writer.write(rgb_np)

            if step == mid_step:
                Image.fromarray(rgb_np).save(out_dir / "keyframe_mid.png")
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
                    pk_ind = max(
                        pad.diagnostics.metrics["peak_mm"]
                        for pad in all_pads
                    )
                    tot_area = sum(
                        pad.diagnostics.metrics["area_mm2"]
                        for pad in all_pads
                    )
                    tactile_forces.append(max(max_finger_force, max_force))
                    tactile_indents.append(pk_ind)
                    tactile_areas.append(tot_area)
                    # Prefer frames where multiple pads / both arms are actively gripping
                    active_pads = sum(
                        1
                        for pad in all_pads
                        if pad.diagnostics.metrics["peak_mm"] > 0.08
                    )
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

    if writer is not None:
        writer.close()

    if sim_diverged:
        ok, task_metrics = False, {"sim_diverged": True, "step": int(ctx.step_idx), "phase": str(ctx.phase)}
    else:
        ok, task_metrics = task.check_success(ctx)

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
            left_rgb=best_tactile_snap["left"].diagnostics.native_rgb,
            left_indent_mm=(
                best_tactile_snap["left"].diagnostics.native_depth_m
                * 1000.0
            ),
            right_rgb=best_tactile_snap["right"].diagnostics.native_rgb,
            right_indent_mm=(
                best_tactile_snap["right"].diagnostics.native_depth_m
                * 1000.0
            ),
        )
        for pad_name, pad in best_tactile_snap["pads"].items():
            npz_payload[f"{pad_name}_rgb"] = (
                pad.diagnostics.native_rgb
            )
            npz_payload[f"{pad_name}_indent_mm"] = (
                pad.diagnostics.native_depth_m * 1000.0
            )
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
            duration_s=np.asarray([task.duration_s], dtype=np.float64),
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
        "duration_s": task.duration_s,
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
    if not headless:
        (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    sim.clear_instance()
    mode_tag = "HEADLESS" if headless else f"DONE({tactile_type})"
    print(
        f"[{task.task_id}] {mode_tag} success={ok} pc={pc_count} tac={tactile_peak_mm:.2f}mm/{tactile_peak_area_mm2:.0f}mm2 "
        f"peakF={report['peak_force_n']:.2f}N impulses={len(impulses)} elapsed={report['elapsed_s']}s metrics={task_metrics}",
        flush=True,
    )
    return report
