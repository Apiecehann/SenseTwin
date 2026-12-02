"""Data contracts bridging physical robot hardware and SenseTwin policies."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from sensetwin.sensors.tactile.tactile_frame import TactileFrame


@dataclass(frozen=True, slots=True)
class CameraCalibration:
    """Pinhole intrinsics `(3, 3)` and camera-to-base homogeneous transform `(4, 4)`."""
    name: str
    intrinsics_k: np.ndarray          # (3, 3) float32 [px]
    cam_to_world: np.ndarray          # (4, 4) float32 [m] in robot base frame


@dataclass(slots=True)
class RealObservationFrame:
    """Single synchronized 30 Hz multisensory frame captured on the physical robot."""
    timestamp_s: float
    joint_pos: np.ndarray                                # (D_q,) float32 [rad]
    gripper_width: float                                 # scalar [m] or normalized [0, 1]
    rgb: dict[str, np.ndarray] = field(default_factory=dict)       # view -> (H, W, 3) uint8 RGB
    depth_m: dict[str, np.ndarray] = field(default_factory=dict)   # view -> (H, W) float32 meters
    tactile: dict[str, TactileFrame] = field(default_factory=dict)
    jaw_wrench_6d: np.ndarray | None = None              # (6,) float32 [N, N*m]
    audio_mel: np.ndarray | None = None                  # (64, F) float32 causal Log-Mel


@dataclass(frozen=True, slots=True)
class RealActionCommand:
    """Target joint/Cartesian command emitted by a SenseTwin policy at control rate."""
    target_positions: np.ndarray      # (D_act,) float32 (arm joints + gripper command)
    timestamp_s: float
