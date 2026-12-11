"""Sim-to-Real observation aligner: maps physical sensor frames to SenseTwin policy inputs."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image

from real_world.specs import CameraCalibration, RealObservationFrame
from sensetwin.paths import ASSETS_DIR
from sensetwin.sensors.geometry.geometry_3d import DEFAULT_WORKSPACE_BOUNDS, farthest_point_sample


class SenseTwinObservationAligner:
    """Converts physical RGB-D, optical tactile, and proprioception into SenseTwin dataset/policy tensors.

    Unprojects OpenCV pinhole RGB-D frames (`+X` right, `+Y` down, `+Z` forward metric depth) into the
    robot base frame, applies SenseTwin's workspace AABB crop, and runs deterministic farthest-point
    sampling (`(N, 6)` float32 XYZ + RGB in `[0, 1]`) identical to `scripts/collect.py`.
    """

    def __init__(
        self,
        *,
        image_size_wh: tuple[int, int] = (160, 120),
        tactile_size_wh: tuple[int, int] = (160, 120),
        tactile_repr: str = "raw",
        tactile_diff_gain: float = 2.0,
        fps_points: int = 1024,
        workspace_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] = DEFAULT_WORKSPACE_BOUNDS,
        max_depth_m: float = 2.0,
    ) -> None:
        self.image_size_wh = image_size_wh
        self.tactile_size_wh = tactile_size_wh
        self.tactile_repr = str(tactile_repr).lower().strip()
        self.tactile_diff_gain = float(tactile_diff_gain)
        self.fps_points = fps_points
        self.workspace_bounds = workspace_bounds
        self.max_depth_m = max_depth_m
        self._tactile_baselines: dict[str, np.ndarray] = {}

    def reset_tactile_baseline(self) -> None:
        """Clear stored per-pad unloaded baseline frames (re-captured on next align_frame call)."""
        self._tactile_baselines.clear()

    def set_tactile_baseline(self, tactile_rgb: dict[str, np.ndarray]) -> None:
        """Register explicit unloaded baseline frames for Sim2Real baseline-subtracted tactile diff."""
        for pad_name, rgb in tactile_rgb.items():
            self._tactile_baselines[pad_name] = self._resize_rgb(rgb, self.tactile_size_wh)

    @classmethod
    def from_checkpoint_payload(
        cls,
        payload: dict[str, Any],
        *,
        tactile_repr: str | None = None,
        tactile_diff_gain: float | None = None,
    ) -> "SenseTwinObservationAligner":
        """Build an aligner whose RGB, tactile size/repr, and point-cloud count match a trained checkpoint."""
        contract = (
            payload.get("sim2real_contract")
            or payload.get("manifest", {}).get("sim2real_contract")
            or {}
        )
        img_wh = tuple(contract.get("image_size_wh", (160, 120)))
        tac_wh = tuple(contract.get("tactile_size_wh", (160, 120)))
        fps_pts = int(contract.get("pc_points", 1024))
        t_repr = str(tactile_repr or contract.get("tactile_repr", "raw")).lower().strip()
        t_gain = float(tactile_diff_gain if tactile_diff_gain is not None else contract.get("tactile_diff_gain", 2.0))
        return cls(
            image_size_wh=(int(img_wh[0]), int(img_wh[1])),
            tactile_size_wh=(int(tac_wh[0]), int(tac_wh[1])),
            tactile_repr=t_repr,
            tactile_diff_gain=t_gain,
            fps_points=fps_pts,
        )

    @staticmethod
    def load_franka_handeye_defaults(handeye_dir: Path | None = None) -> dict[str, np.ndarray]:
        """Load tracked Franka FR3 RealSense fixed & wrist hand-eye matrices from `assets/franka_fr3/handeye`."""
        base = handeye_dir or (ASSETS_DIR / "franka_fr3" / "handeye")
        out: dict[str, np.ndarray] = {}
        if (base / "hand_eye_fixed.npy").is_file():
            out["scene_T_base"] = np.load(base / "hand_eye_fixed.npy").astype(np.float32)
        if (base / "hand_eye_wrist.npy").is_file():
            out["wrist_T_ee"] = np.load(base / "hand_eye_wrist.npy").astype(np.float32)
        return out

    def _resize_rgb(self, img: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
        w, h = size_wh
        if img.shape[1] == w and img.shape[0] == h:
            return np.ascontiguousarray(img, dtype=np.uint8)
        return np.asarray(Image.fromarray(img).resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)

    def _unproject_opencv_rgbd(
        self, rgb: np.ndarray, depth_m: np.ndarray, cal: CameraCalibration
    ) -> tuple[np.ndarray, np.ndarray]:
        h, w = depth_m.shape
        valid = np.isfinite(depth_m) & (depth_m > 0.03) & (depth_m < self.max_depth_m)
        if not np.any(valid):
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
        vs, us = np.nonzero(valid)
        z = depth_m[vs, us].astype(np.float32)
        k = cal.intrinsics_k
        fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
        x = (us.astype(np.float32) - cx) * z / fx
        y = (vs.astype(np.float32) - cy) * z / fy
        pts_cam = np.stack([x, y, z], axis=-1)
        rot = cal.cam_to_world[:3, :3].astype(np.float32)
        trans = cal.cam_to_world[:3, 3].astype(np.float32)
        pts_w = pts_cam @ rot.T + trans
        cols = rgb[vs, us].astype(np.float32) / 255.0
        return pts_w, cols

    def align_frame(
        self,
        frame: RealObservationFrame,
        calibrations: dict[str, CameraCalibration] | None = None,
        *,
        fps_seed: int = 0,
    ) -> dict[str, Any]:
        """Transform a `RealObservationFrame` into SenseTwin's canonical observation dictionary."""
        state = np.concatenate(
            [np.asarray(frame.joint_pos, dtype=np.float32).ravel(), np.array([frame.gripper_width], dtype=np.float32)]
        )
        aligned: dict[str, Any] = {
            "observation.state": state,
            "images": {},
            "sensors": {},
        }
        for view, rgb in frame.rgb.items():
            aligned["images"][view] = self._resize_rgb(rgb, self.image_size_wh)

        for pad_name, tac_rgb in frame.tactile_rgb.items():
            raw_u8 = self._resize_rgb(tac_rgb, self.tactile_size_wh)
            if pad_name not in self._tactile_baselines:
                self._tactile_baselines[pad_name] = raw_u8.copy()
            base_u8 = self._tactile_baselines[pad_name]
            diff_f = (raw_u8.astype(np.float32) - base_u8.astype(np.float32)) * self.tactile_diff_gain + 128.0
            diff_u8 = np.clip(np.rint(diff_f), 0.0, 255.0).astype(np.uint8)
            aligned["sensors"][f"tactile_raw:{pad_name}"] = raw_u8
            aligned["sensors"][f"tactile_diff:{pad_name}"] = diff_u8
            aligned["sensors"][f"tactile:{pad_name}"] = diff_u8 if self.tactile_repr == "diff" else raw_u8

        if calibrations and frame.depth_m:
            xyz_list, rgb_list = [], []
            lo = np.asarray(self.workspace_bounds[0], dtype=np.float32)
            hi = np.asarray(self.workspace_bounds[1], dtype=np.float32)
            for view_name, cal in calibrations.items():
                if view_name in frame.rgb and view_name in frame.depth_m:
                    pts_w, cols = self._unproject_opencv_rgbd(frame.rgb[view_name], frame.depth_m[view_name], cal)
                    if len(pts_w) > 0:
                        in_box = np.all((pts_w >= lo) & (pts_w <= hi), axis=-1)
                        xyz_list.append(pts_w[in_box])
                        rgb_list.append(cols[in_box])
            if xyz_list:
                all_xyz = np.concatenate(xyz_list, axis=0)
                all_rgb = np.concatenate(rgb_list, axis=0)
                if len(all_xyz) > 0:
                    idx = farthest_point_sample(all_xyz, self.fps_points, seed=fps_seed)
                    xyzrgb = np.concatenate([all_xyz[idx], all_rgb[idx]], axis=-1)
                else:
                    xyzrgb = np.zeros((self.fps_points, 6), dtype=np.float32)
            else:
                xyzrgb = np.zeros((self.fps_points, 6), dtype=np.float32)
            aligned["sensors"]["pointcloud_fused:workspace"] = xyzrgb.astype(np.float32)

        if frame.jaw_wrench_6d is not None:
            aligned["sensors"]["force:jaw_6d"] = np.asarray(frame.jaw_wrench_6d, dtype=np.float32)
        if frame.audio_mel is not None:
            aligned["sensors"]["audio:mic"] = np.asarray(frame.audio_mel, dtype=np.float32)
        return aligned
