"""Reusable RealSense D405 / D435i (D455 alias), GelSight / XenseWS, and Audio sensor presets for Lab-Real2Sim.

Uses the exact hand-eye calibrated Real2Sim camera extrinsics & FOVs measured from the
real laboratory Franka Research 3 (FR3) + Robotiq 2F-85 workbench:
  - Fixed third-person camera (`scene`): Intel RealSense D435i (S/N 348522071103, 50 mm baseline)
  - Bolted wrist camera (`wrist`):       Intel RealSense D405  (S/N 352122270991, 18 mm baseline)
"""
from __future__ import annotations

import argparse
import math

from sensetwin.sensors.kinds import SensorCfg
from sensetwin.sensors.vision.renderers import RENDERER_NEWTON_WARP, RENDERER_OVRTX

__all__ = [
    "DEPTH_PROFILE_CHOICES",
    "REALSENSE_D405_FOV_DEG",
    "REALSENSE_D435I_FOV_DEG",
    "REALSENSE_D455_FOV_DEG",
    "LAB_REAL2SIM_SCENE_EYE",
    "LAB_REAL2SIM_SCENE_LOOKAT",
    "LAB_REAL2SIM_SCENE_UP",
    "LAB_REAL2SIM_WRIST_EYE",
    "LAB_REAL2SIM_WRIST_LOOKAT",
    "LAB_REAL2SIM_WRIST_UP",
    "ROBOTIQ_BASE_BIND",
    "add_lab_sensor_args",
    "realsense_d405_wrist",
    "realsense_d435i_scene",
    "realsense_d455_scene",
    "lab_real2sim_entries",
]

DEPTH_PROFILE_CHOICES: tuple[str, ...] = (
    "clean",
    "realsense",
    "realsense_completed",
    "d435",
    "d435_completed",
    "d455",
    "d455_completed",
    "d405",
    "d405_completed",
)

# Calibrated Intel RealSense optical specs measured from real Lab-Real2Sim 640x480 RGB-D data
# (matches real factory intrinsics on franka: D405 fx=651.75@1280x720 -> 78.44 deg @ 4:3;
#  D435i fx=912.29@1280x720 -> 55.50 deg @ 4:3):
REALSENSE_D405_FOV_DEG: float = 78.44138513493579
REALSENSE_D435I_FOV_DEG: float = 55.50194183696938
REALSENSE_D455_FOV_DEG: float = REALSENSE_D435I_FOV_DEG  # backward-compatible alias

# Exact Robotiq 2F-85 base body prim path under Robot (aligned to -45 deg from FR3 link7 flange)
ROBOTIQ_BASE_BIND: str = "Robot/gripper/Geometry/base_mount/base"

# Calibrated third-person "相机勿动!!" RealSense D435i clamped at front-right corner looking up-left
LAB_REAL2SIM_SCENE_EYE: tuple[float, float, float] = (0.9203662924871667, 0.38560764287436067, 0.1840949784484737)
LAB_REAL2SIM_SCENE_LOOKAT: tuple[float, float, float] = (0.06916516866358258, -0.07487602936313204, -0.06772129267819746)
LAB_REAL2SIM_SCENE_UP: tuple[float, float, float] = (-0.2515042965244012, -0.0632387073744971, 0.9657879967774341)

# Calibrated wrist RealSense D405 bolted to Robotiq 2F-85 `base` frame (`ROBOTIQ_BASE_BIND`),
# where `left_pad` sits at y = -0.0493 m, `right_pad` at y = +0.0493 m, and `base` sits at
# rot_z(-45 deg) from FR3 `fr3_link7` (matching real `hand_eye_wrist.npy` optical axis to ~1.2 deg).
LAB_REAL2SIM_WRIST_EYE: tuple[float, float, float] = (0.07913750489704971, 0.0003883348554846733, 0.06914666302052748)
LAB_REAL2SIM_WRIST_LOOKAT: tuple[float, float, float] = (-0.018387519436196008, 0.008256515168493968, 0.24357992271067014)
LAB_REAL2SIM_WRIST_UP: tuple[float, float, float] = (0.8674422640029016, -0.09124373315811357, 0.489099684291606)


def add_lab_sensor_args(
    parser: argparse.ArgumentParser,
    *,
    default_width: int = 400,
    default_height: int = 300,
    include_toggles: bool = False,
) -> argparse.ArgumentParser:
    """Register shared Lab-Real2Sim camera/depth/tactile CLI options used by both collection & evaluation."""
    parser.add_argument("--renderer", type=str, default="ovrtx", choices=["ovrtx", "newton_warp"], help="Camera backend.")
    parser.add_argument("--width", type=int, default=int(default_width), help="Camera width [px].")
    parser.add_argument("--height", type=int, default=int(default_height), help="Camera height [px].")
    parser.add_argument("--no-wrist", action="store_true", help="Disable wrist RealSense D405 camera.")
    parser.add_argument("--no-second-scene", action="store_true", help="Disable secondary side tripod RealSense camera.")
    parser.add_argument(
        "--tactile-width",
        type=int,
        default=160,
        help="Tactile width [px] (default: 160 for GelSight Mini; auto 120x210 for XenseWS if left at 160x120).",
    )
    parser.add_argument(
        "--tactile-height",
        type=int,
        default=120,
        help="Tactile height [px] (default: 120 for GelSight Mini; auto 120x210 for XenseWS if left at 160x120).",
    )
    parser.add_argument(
        "--depth-profile",
        type=str,
        default="clean",
        choices=DEPTH_PROFILE_CHOICES,
        help="Depth physical profile: 'clean' (GT metric), 'realsense' (raw D435i+D405 stereo), or 'realsense_completed'.",
    )
    if include_toggles:
        parser.add_argument("--no-tactile", action="store_true", help="Disable dual optical tactile sensors.")
        parser.add_argument("--no-audio", action="store_true", help="Disable causal audio sensor & WorldSonus contact driver.")
    return parser


def realsense_d405_wrist(
    *,
    name: str = "wrist",
    robot: str = "franka_robotiq_gelsight",
    role: str = "observe",
    renderer: str = RENDERER_OVRTX,
    width: int = 640,
    height: int = 480,
    update_period: float = 0.0,
) -> SensorCfg:
    """Calibrated wrist-mounted Intel RealSense D405 RGB-D camera entry."""
    r = robot.lower()
    if "robotiq" in r:
        # Explicitly bind directly to the Robotiq 2F-85 `base` frame that `LAB_REAL2SIM_WRIST_*` is calibrated in.
        bind = ROBOTIQ_BASE_BIND
        eye = LAB_REAL2SIM_WRIST_EYE
        lookat = LAB_REAL2SIM_WRIST_LOOKAT
        up = LAB_REAL2SIM_WRIST_UP
        clip = (0.005, 3.0)
    elif "aloha" in r:
        # Official Google DeepMind ALOHA 2 calibrated RealSense D405 wrist mount in `aloha_gripper_base` frame.
        bind = "Robot/aloha_gripper_base"
        eye = (0.0, -0.0825, -0.0096)
        lookat = (0.0, 0.005, 0.115)
        up = (0.0, -1.0, 0.0)
        clip = (0.068, 2.5)
    else:
        # Franka Panda Hand measured mount (clears palm at 57.4 mm)
        bind = "Robot/panda_hand"
        eye = (0.052, 0.0, 0.012)
        lookat = (0.0, 0.0, 0.160)
        up = (-1.0, 0.0, 0.0)
        clip = (0.065, 2.5)

    return SensorCfg(
        name=name,
        kind="camera",
        role=role,
        renderer=renderer,
        bind=bind,
        eye=eye,
        lookat=lookat,
        up=up,
        projection="perspective",
        fov_deg=REALSENSE_D405_FOV_DEG,
        width=int(width),
        height=int(height),
        clipping_range=clip,
        update_period=float(update_period),
    )


def realsense_d435i_scene(
    *,
    name: str = "scene",
    role: str = "observe",
    renderer: str = RENDERER_OVRTX,
    eye: tuple[float, float, float] = LAB_REAL2SIM_SCENE_EYE,
    lookat: tuple[float, float, float] = LAB_REAL2SIM_SCENE_LOOKAT,
    up: tuple[float, float, float] = LAB_REAL2SIM_SCENE_UP,
    fov_deg: float = REALSENSE_D435I_FOV_DEG,
    width: int = 640,
    height: int = 480,
    update_period: float = 0.0,
) -> SensorCfg:
    """Calibrated real-lab third-person Intel RealSense D435i RGB-D camera (front-right corner looking up-left)."""
    return SensorCfg(
        name=name,
        kind="camera",
        role=role,
        renderer=renderer,
        bind="world",
        eye=eye,
        lookat=lookat,
        up=up,
        projection="perspective",
        fov_deg=float(fov_deg),
        width=int(width),
        height=int(height),
        clipping_range=(0.05, 5.0),
        update_period=float(update_period),
    )


# Backward-compatible alias (real lab fixed camera verified as D435i S/N 348522071103)
realsense_d455_scene = realsense_d435i_scene


def lab_real2sim_entries(
    *,
    robot: str = "franka_robotiq_gelsight",
    renderer: str = RENDERER_OVRTX,
    width: int = 640,
    height: int = 480,
    include_wrist: bool = True,
    include_second_scene: bool = False,
    include_tactile: bool = False,
    include_audio: bool = False,
    tactile_renderer: str = "vbts",
    tactile_cast_at: str = "shapes",
    tactile_gel_viscosity: float = 8.0,
    tactile_gel_young: float = 85_000.0,
    tactile_gel_contact_pressure: float = 2.9666e7,
    tactile_width: int = 160,
    tactile_height: int = 120,
    audio_material: str = "plastic_hard_2",
    audio_mechanism: str = "impact",
    audio_prompt: str = "A robotic arm manipulates objects on a matte laboratory workbench.",
    update_period: float = 0.0,
) -> tuple[SensorCfg, ...]:
    """Build a complete, calibrated Lab-Real2Sim multimodal sensor suite in one call."""
    r = robot.lower()
    if "robotiq" in r:
        # Canonical Franka body expressions so `tasks/robot_binding.py` expands nested Robotiq paths.
        finger_expr = "panda_.*finger"
        hand_expr = "panda_hand"
        left_pad_body, right_pad_body = "left_pad", "right_pad"
    elif "aloha" in r:
        finger_expr = "aloha_.*finger_link"
        hand_expr = "aloha_gripper_base"
        left_pad_body, right_pad_body = "aloha_left_finger_link", "aloha_right_finger_link"
    else:
        finger_expr = "panda_.*finger"
        hand_expr = "panda_hand"
        left_pad_body, right_pad_body = "panda_leftfinger", "panda_rightfinger"

    if "aloha" in r:
        scene_eye = (1.30, 0.0, 0.56)
        scene_lookat = (0.44, 0.0, 0.10)
        scene_up = (0.0, 0.0, 1.0)
        scene_fov = 50.0
    else:
        scene_eye = LAB_REAL2SIM_SCENE_EYE
        scene_lookat = LAB_REAL2SIM_SCENE_LOOKAT
        scene_up = LAB_REAL2SIM_SCENE_UP
        scene_fov = REALSENSE_D435I_FOV_DEG

    entries: list[SensorCfg] = [
        realsense_d435i_scene(
            name="scene",
            role="observe",
            renderer=renderer,
            eye=scene_eye,
            lookat=scene_lookat,
            up=scene_up,
            fov_deg=scene_fov,
            width=width,
            height=height,
            update_period=update_period,
        ),
    ]
    if include_second_scene:
        entries.append(
            realsense_d435i_scene(
                name="scene_side",
                role="record",
                renderer=renderer,
                eye=(1.18, -0.44, 0.56),
                lookat=(0.46, 0.0, 0.10),
                up=(0.0, 0.0, 1.0),
                fov_deg=46.0,
                width=width,
                height=height,
                update_period=update_period,
            )
        )
    if include_wrist:
        entries.append(
            realsense_d405_wrist(
                name="wrist",
                robot=robot,
                role="observe",
                renderer=renderer,
                width=width,
                height=height,
                update_period=update_period,
            )
        )

    entries.extend(
        [
            SensorCfg(name="contact", kind="contact", bodies=finger_expr, history_length=0, update_period=0.0),
            SensorCfg(name="hand_contact", kind="contact", bodies=hand_expr, history_length=0, update_period=0.0),
        ]
    )

    if include_tactile:
        is_xense = "xense" in r
        tw = int(tactile_width)
        th = int(tactile_height)
        if is_xense and tw == 160 and th == 120:
            # Default portrait 4:7 aspect matching real 400x700 XenseWS (16.164 x 28.287 mm)
            tw, th = 120, 210
        pad_asset = "xense_ws_pad_lattice" if is_xense else "gelsight_mini_pad_lattice"
        # Match calibrated physical Taxim optical FOV exactly across grid resolutions
        pixel_size = (0.016164 / max(tw, 1)) if is_xense else (0.01888 / max(tw, 1))
        s45 = math.sqrt(0.5)
        for pad_name, body_name in (("pad_left", left_pad_body), ("pad_right", right_pad_body)):
            is_left = "left" in pad_name
            if "robotiq" in r:
                # Both left_pad and right_pad are mirrored 180 deg around Z in Robotiq 2F-85 USD, so BOTH have
                # outer elastomer face at Y_body = -0.00660 m and glued backplate at Y_body = -0.00260 m (+Y into finger).
                if is_xense:
                    pos = (0.0, -0.00660, 0.0215)
                    # col0=-X_body, col1=+Z_body (base->tip = top->bottom), col2=+Y_body (into finger)
                    rot = (0.0, s45, s45, 0.0)
                else:
                    pos = (0.0, -0.00660, 0.0205)
                    # col0=+Z_body (landscape along finger), col1=+X_body, col2=+Y_body (into finger)
                    rot = (0.5, 0.5, 0.5, -0.5)
            elif "aloha" in r:
                sgn = -1.0 if is_left else 1.0
                pos = (0.0180, -0.0765 if is_left else 0.0765, 0.0270)
                if is_xense:
                    # Portrait 120x210 XenseWS: col0=-sgn*X_body, col1=sgn*Y_body (base->tip), col2=-Z_body (into finger)
                    rot = (1.0, 0.0, 0.0, 0.0) if is_left else (0.0, 1.0, 0.0, 0.0)
                else:
                    # Landscape 160x120 GelSight Mini: col0=sgn*Y_body (along finger), col1=sgn*X_body, col2=-Z_body (into finger)
                    rot = (s45, s45 * sgn, 0.0, 0.0)
            else:
                # Franka Panda Hand. The quarter turn lays a pad's face on a jaw; the extra half turn **about the
                # finger's long axis** is what the flat asset needs, because its finger frames are rolled half a turn
                # about that axis against the Legacy frames this mount was fitted on. Without it both pads faced
                # *outward* and the cube pressed their mounting faces — measured, the contact normal's dot with the
                # direction across the jaws was −0.998 on both, and the right jaw's press read 0.000 while the left
                # read 0.4 mm. With it, both read +0.998 and both jaws carry a load. `(0, ±s45, 0, −s45)` is that
                # product, (x, y, z, w).
                pos = (0.0, 0.0, 0.046)
                rot = (0.0, s45, 0.0, -s45) if is_left else (0.0, -s45, 0.0, -s45)

            serial = ("OG000846" if is_left else "OG001512") if is_xense else ""
            entries.append(
                SensorCfg(
                    name=pad_name,
                    kind="tactile",
                    role="observe",
                    renderer=tactile_renderer,
                    cast_at=tactile_cast_at,
                    bind=body_name,
                    pad=pad_asset,
                    pos=pos,
                    rot=rot,
                    gel_viscosity=float(tactile_gel_viscosity),
                    gel_young=float(tactile_gel_young),
                    gel_contact_pressure=float(tactile_gel_contact_pressure),
                    width=tw,
                    height=th,
                    pixel_size=float(pixel_size),
                    ray_start_level=0.008,
                    depth_clip=0.0035,
                    camera_level=0.028,
                    optical_backend="taxim",
                    xense_serial=serial,
                    use_clean_bg=(is_xense and is_left),
                    update_period=0.0,
                )
            )

    if include_audio:
        entries.append(
            SensorCfg(
                name="mic",
                kind="audio",
                role="observe",
                audio_material=audio_material,
                audio_mechanism=audio_mechanism,
                audio_prompt=audio_prompt,
                sample_rate=48000,
                update_period=update_period,
            )
        )

    return tuple(entries)
