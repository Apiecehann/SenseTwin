"""Data contracts bridging physical robot hardware and SenseTwin policies."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from sensetwin.sensors.tactile.tactile_frame import TactileFrame


@dataclass(frozen=True, slots=True)
class CameraCalibration:
    """Pinhole intrinsics `(3, 3)` and homogeneous extrinsics `(4, 4)` in meters.

    - `frame == "base"`: `cam_to_world` is `T_cam_to_base` (`[m]`, fixed eye-to-hand).
    - `frame == "flange"`: `cam_to_world` is `T_cam_to_flange` (`[m]`, eye-in-hand mounted on link8),
      composed each cycle with `RealObservationFrame.flange_to_base` (`O_T_EE @ inv(F_T_EE)`).
    - `frame == "ee"`: `cam_to_world` is `T_cam_to_ee` (`[m]`, relative to configured TCP `O_T_EE`),
      composed each cycle with `RealObservationFrame.ee_to_base`.
    """

    name: str
    intrinsics_k: np.ndarray          # (3, 3) float32 [px]
    cam_to_world: np.ndarray          # (4, 4) float32 [m] in `frame`
    frame: str = "base"               # "base" | "flange" | "ee"


@dataclass(slots=True)
class RealObservationFrame:
    """Single synchronized 30 Hz multisensory frame captured on the physical robot."""

    timestamp_s: float
    joint_pos: np.ndarray                                # (D_q,) float32 [rad]
    gripper_width: float                                 # scalar physical jaw opening [m]
    rgb: dict[str, np.ndarray] = field(default_factory=dict)       # view -> (H, W, 3) uint8 RGB
    depth_m: dict[str, np.ndarray] = field(default_factory=dict)   # view -> (H, W) float32 meters
    tactile: dict[str, TactileFrame] = field(default_factory=dict)
    jaw_wrench_6d: np.ndarray | None = None              # (6,) float32 benchmark jaw/pad feature vector
    audio_mel: np.ndarray | None = None                  # (64, F) float32 causal Log-Mel
    ee_to_base: np.ndarray | None = None                 # (4, 4) float32 [m] O_T_EE
    flange_to_base: np.ndarray | None = None             # (4, 4) float32 [m] O_T_F = O_T_EE @ inv(F_T_EE)
    ee_wrench_6d: np.ndarray | None = None               # (6,) float32 [N, N*m] external wrench O_F_ext_hat_K
    gripper_max_width_m: float = 0.085                   # physical full-open jaw span [m]


@dataclass(frozen=True, slots=True)
class RealActionCommand:
    """Target joint/Cartesian command emitted by a SenseTwin policy at control rate."""

    target_positions: np.ndarray      # (D_act,) float32 (arm joints/delta + gripper command)
    timestamp_s: float
