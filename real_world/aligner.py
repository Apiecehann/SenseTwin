"""Sim-to-Real observation aligner: maps physical sensor frames to SenseTwin policy inputs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np

from real_world.rotation import (
    adjust_intrinsics_rotate_180,
    encode_eef_state,
    rotate_optical_extrinsics_180,
)
from real_world.specs import CameraCalibration, RealObservationFrame
from sensetwin.paths import ASSETS_DIR
from sensetwin.sensors.geometry.geometry_3d import DEFAULT_WORKSPACE_BOUNDS, farthest_point_sample

_MM_THRESHOLD = 5.0


def normalize_handeye_transform(matrix: np.ndarray, *, unit: str = "auto") -> np.ndarray:
    """Return a `(4, 4)` float32 rigid transform with translation converted to meters.

    Prefer explicit `unit="m"` or `unit="mm"` (sourced from `handeye_report_*.json`'s `npy_unit`
    or `X_m`). Legacy `unit="auto"` converts translations with norm > 5.0 from millimeters to meters.
    """
    mat = np.asarray(matrix, dtype=np.float64).reshape(4, 4).copy()
    if not np.all(np.isfinite(mat)):
        raise ValueError("Hand-eye transform contains non-finite values")
    mode = unit.lower().strip()
    if mode not in ("auto", "m", "mm"):
        raise ValueError(f"unit must be 'auto', 'm', or 'mm'; got {unit!r}")
    trans_norm = float(np.linalg.norm(mat[:3, 3]))
    if mode == "mm" or (mode == "auto" and trans_norm > _MM_THRESHOLD):
        mat[:3, 3] /= 1000.0
    mat[3, :] = [0.0, 0.0, 0.0, 1.0]
    return mat.astype(np.float32)


def _load_single_handeye(
    base: Path,
    stem: str,
    *,
    unit: str,
    default_parent_frame: str,
) -> tuple[np.ndarray | None, str]:
    """Load one hand-eye transform in meters plus its parent frame (`'base'`, `'flange'`, or `'ee'`)."""
    npy_path = base / f"hand_eye_{stem}.npy"
    json_paths = [
        base / f"handeye_report_{stem}.json",
        base / "archive_20261112" / f"handeye_report_{stem}.json",
    ]
    report: dict[str, Any] | None = None
    for jp in json_paths:
        if jp.is_file():
            report = json.loads(jp.read_text(encoding="utf-8"))
            break

    parent_frame = default_parent_frame
    if report is not None:
        kind = str(report.get("kind", ""))
        if kind == "T_cam2flange":
            parent_frame = "flange"
        elif kind in ("T_cam2ee", "T_cam2tcp"):
            parent_frame = "ee"
        elif kind == "T_cam2base":
            parent_frame = "base"

    if npy_path.is_file():
        eff_unit = unit
        if eff_unit == "auto" and report is not None:
            if "npy_unit" in report:
                eff_unit = str(report["npy_unit"])
            elif "X_m" in report:
                # Compare npy translation magnitude against authoritative X_m
                raw_mat = np.load(npy_path)
                xm = np.asarray(report["X_m"], dtype=np.float64)
                if np.allclose(raw_mat[:3, 3] / 1000.0, xm[:3, 3], atol=1e-4):
                    eff_unit = "mm"
                elif np.allclose(raw_mat[:3, 3], xm[:3, 3], atol=1e-4):
                    eff_unit = "m"
        return normalize_handeye_transform(np.load(npy_path), unit=eff_unit), parent_frame

    if report is not None and "X_m" in report:
        return normalize_handeye_transform(np.asarray(report["X_m"]), unit="m"), parent_frame
    return None, parent_frame


class SenseTwinObservationAligner:
    """Converts physical RGB-D, optical tactile, and proprioception into SenseTwin dataset/policy tensors.

    Unprojects OpenCV pinhole RGB-D frames (`+X` right, `+Y` down, `+Z` forward metric depth) into the
    robot base frame (composing flange-mounted `T_cam2flange` with `flange_to_base = O_T_EE @ inv(F_T_EE)`
    or TCP-mounted `T_cam2ee` with `ee_to_base`), applies SenseTwin's workspace AABB crop, and runs
    deterministic farthest-point sampling (`(N, 6)` float32 XYZ + RGB in `[0, 1]`).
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
        min_raw_hw: tuple[int, int] | None = None,
    ) -> None:
        self.image_size_wh = image_size_wh
        self.tactile_size_wh = tactile_size_wh
        self.tactile_repr = str(tactile_repr).lower().strip()
        self.tactile_diff_gain = float(tactile_diff_gain)
        self.fps_points = fps_points
        self.workspace_bounds = workspace_bounds
        self.max_depth_m = max_depth_m
        self.min_raw_hw = (int(min_raw_hw[0]), int(min_raw_hw[1])) if min_raw_hw is not None else None
        self._tactile_baselines: dict[str, np.ndarray] = {}

    @classmethod
    def for_twin26(
        cls,
        *,
        image_size_wh: tuple[int, int] = (224, 224),
        tactile_size_wh: tuple[int, int] = (224, 224),
        tactile_repr: str = "diff",
        tactile_diff_gain: float = 2.0,
        fps_points: int = 1024,
    ) -> "SenseTwinObservationAligner":
        """Constructs a Twin26-compliant Sim2Real observation aligner strictly enforcing `>=224x224` grids."""
        if min(int(image_size_wh[0]), int(image_size_wh[1])) < 224:
            raise ValueError(f"Twin26 requires image_size_wh >= (224, 224); got {image_size_wh}")
        if min(int(tactile_size_wh[0]), int(tactile_size_wh[1])) < 224:
            raise ValueError(f"Twin26 requires tactile_size_wh >= (224, 224); got {tactile_size_wh}")
        return cls(
            image_size_wh=(int(image_size_wh[0]), int(image_size_wh[1])),
            tactile_size_wh=(int(tactile_size_wh[0]), int(tactile_size_wh[1])),
            tactile_repr=tactile_repr,
            tactile_diff_gain=tactile_diff_gain,
            fps_points=int(fps_points),
            min_raw_hw=(224, 224),
        )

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
        ds_man = payload.get("dataset_manifest") or {}
        contracts_meta = payload.get("contracts") or {}
        is_twin26 = (
            str(payload.get("schema_version", "")).startswith("twin26.")
            or int(contracts_meta.get("min_resolution_px", 0)) >= 224
            or "camera_resolutions_hw" in ds_man
        )
        if is_twin26:
            cam_hw_map = ds_man.get("camera_resolutions_hw") or {}
            tac_hw_map = ds_man.get("tactile_resolutions_hw") or {}
            first_cam_hw = next(iter(cam_hw_map.values()), (224, 224))
            first_tac_hw = next(iter(tac_hw_map.values()), (224, 224))
            img_wh = tuple(contract.get("image_size_wh", (int(first_cam_hw[1]), int(first_cam_hw[0]))))
            tac_wh = tuple(contract.get("tactile_size_wh", (int(first_tac_hw[1]), int(first_tac_hw[0]))))
            fps_pts = int(contract.get("pc_points", 1024))
            t_repr = str(tactile_repr or contract.get("tactile_repr", "diff")).lower().strip()
            t_gain = float(tactile_diff_gain if tactile_diff_gain is not None else contract.get("tactile_diff_gain", 2.0))
            return cls.for_twin26(
                image_size_wh=(int(img_wh[0]), int(img_wh[1])),
                tactile_size_wh=(int(tac_wh[0]), int(tac_wh[1])),
                tactile_repr=t_repr,
                tactile_diff_gain=t_gain,
                fps_points=fps_pts,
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
    def load_franka_handeye_defaults(
        handeye_dir: Path | None = None,
        *,
        unit: str = "auto",
    ) -> dict[str, Any]:
        """Load tracked Franka FR3 RealSense fixed & wrist hand-eye matrices in **meters** + parent frames."""
        base = Path(handeye_dir) if handeye_dir is not None else (ASSETS_DIR / "franka_fr3" / "handeye")
        out: dict[str, Any] = {}
        fixed_tf, fixed_frame = _load_single_handeye(base, "fixed", unit=unit, default_parent_frame="base")
        if fixed_tf is not None:
            out["scene_T_base"] = fixed_tf
            out["scene_frame"] = fixed_frame

        wrist_tf, wrist_frame = _load_single_handeye(base, "wrist", unit=unit, default_parent_frame="flange")
        if wrist_tf is not None:
            out["wrist_T_flange"] = wrist_tf
            out["wrist_T_ee"] = wrist_tf  # backward-compatible key; check `wrist_frame` for exact parent!
            out["wrist_frame"] = wrist_frame
        return out

    @classmethod
    def build_franka_calibrations(
        cls,
        handeye_dir: Path | None = None,
        *,
        scene_k: np.ndarray | None = None,
        wrist_k: np.ndarray | None = None,
        wrist_rotate_180: bool = False,
        wrist_calibrated_in_rotated_frame: bool = True,
        image_wh: tuple[int, int] = (640, 480),
        require_extrinsics: bool = True,
    ) -> dict[str, CameraCalibration]:
        """Construct metric `scene` and `wrist` `CameraCalibration`s with verified parent frames."""
        handeye = cls.load_franka_handeye_defaults(handeye_dir)
        if require_extrinsics and ("scene_T_base" not in handeye or "wrist_T_flange" not in handeye):
            missing = [k for k in ("scene_T_base", "wrist_T_flange") if k not in handeye]
            raise FileNotFoundError(
                f"Missing calibrated hand-eye transform(s) {missing} under "
                f"{handeye_dir or (ASSETS_DIR / 'franka_fr3' / 'handeye')}"
            )
        base = Path(handeye_dir) if handeye_dir is not None else (ASSETS_DIR / "franka_fr3" / "handeye")
        default_k = np.array(
            [
                [0.90625 * image_wh[0], 0.0, 0.5 * image_wh[0]],
                [0.0, 0.90625 * image_wh[0], 0.5 * image_wh[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        k_scene = _load_factory_k(base / "intrinsics_fixed_factory.npz") if scene_k is None else scene_k
        k_wrist = _load_factory_k(base / "intrinsics_wrist_factory.npz") if wrist_k is None else wrist_k
        k_scene_arr = np.asarray(k_scene if k_scene is not None else default_k, dtype=np.float32)
        k_wrist_arr = np.asarray(k_wrist if k_wrist is not None else default_k, dtype=np.float32)

        scene_tf = np.asarray(handeye.get("scene_T_base", np.eye(4, dtype=np.float32)), dtype=np.float32)
        wrist_tf = np.asarray(handeye.get("wrist_T_flange", np.eye(4, dtype=np.float32)), dtype=np.float32)
        wrist_frame = str(handeye.get("wrist_frame", "flange"))

        if wrist_rotate_180:
            k_wrist_arr = adjust_intrinsics_rotate_180(k_wrist_arr, image_wh[0], image_wh[1])
            if not wrist_calibrated_in_rotated_frame:
                wrist_tf = rotate_optical_extrinsics_180(wrist_tf)

        return {
            "scene": CameraCalibration("scene", k_scene_arr, scene_tf, frame="base"),
            "wrist": CameraCalibration("wrist", k_wrist_arr, wrist_tf, frame=wrist_frame),
        }

    def _resize_rgb(self, img: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
        if self.min_raw_hw is not None:
            if int(img.shape[0]) < self.min_raw_hw[0] or int(img.shape[1]) < self.min_raw_hw[1]:
                raise ValueError(
                    f"Twin26 raw sensor frame {img.shape[:2]} violates minimum raw resolution {self.min_raw_hw} "
                    "(refusing sub-224 upsampling)"
                )
        w, h = size_wh
        if img.shape[1] == w and img.shape[0] == h:
            return np.array(img, dtype=np.uint8, copy=True)
        try:
            from PIL import Image

            return np.asarray(Image.fromarray(img).resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
        except ImportError:
            ys = np.linspace(0, img.shape[0] - 1, h).round().astype(np.intp)
            xs = np.linspace(0, img.shape[1] - 1, w).round().astype(np.intp)
            return np.array(img[np.ix_(ys, xs)], dtype=np.uint8, copy=True)

    def _resolve_cam_to_base(
        self,
        cal: CameraCalibration,
        frame: RealObservationFrame,
    ) -> np.ndarray | None:
        tf = np.asarray(cal.cam_to_world, dtype=np.float32).reshape(4, 4)
        if cal.frame == "flange":
            parent = frame.flange_to_base if frame.flange_to_base is not None else frame.ee_to_base
            if parent is None:
                return None
            return (np.asarray(parent, dtype=np.float32).reshape(4, 4) @ tf).astype(np.float32)
        if cal.frame == "ee":
            if frame.ee_to_base is None:
                return None
            return (np.asarray(frame.ee_to_base, dtype=np.float32).reshape(4, 4) @ tf).astype(np.float32)
        return tf

    def _unproject_opencv_rgbd(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics_k: np.ndarray,
        cam_to_base: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        valid = np.isfinite(depth_m) & (depth_m > 0.03) & (depth_m < self.max_depth_m)
        if not np.any(valid):
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
        vs, us = np.nonzero(valid)
        z = depth_m[vs, us].astype(np.float32)
        k = intrinsics_k
        fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
        x = (us.astype(np.float32) - cx) * z / fx
        y = (vs.astype(np.float32) - cy) * z / fy
        pts_cam = np.stack([x, y, z], axis=-1)
        rot = cam_to_base[:3, :3].astype(np.float32)
        trans = cam_to_base[:3, 3].astype(np.float32)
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
            "gripper_max_width_m": float(frame.gripper_max_width_m),
            "images": {},
            "sensors": {},
        }
        if frame.ee_to_base is not None:
            aligned["observation.eef_quat_xyzw"] = encode_eef_state(frame.ee_to_base, frame.gripper_width, 8)
            aligned["observation.eef_rot6d"] = encode_eef_state(frame.ee_to_base, frame.gripper_width, 10)

        for view, rgb in frame.rgb.items():
            aligned["images"][view] = self._resize_rgb(rgb, self.image_size_wh)

        for pad_name, tactile_frame in frame.tactile.items():
            raw_u8 = self._resize_rgb(tactile_frame.rgb, self.tactile_size_wh)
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
                    cam_to_base = self._resolve_cam_to_base(cal, frame)
                    if cam_to_base is None:
                        continue
                    pts_w, cols = self._unproject_opencv_rgbd(
                        frame.rgb[view_name],
                        frame.depth_m[view_name],
                        cal.intrinsics_k,
                        cam_to_base,
                    )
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
        if frame.ee_wrench_6d is not None:
            aligned["sensors"]["force:ee_wrench_6d"] = np.asarray(frame.ee_wrench_6d, dtype=np.float32)
        if frame.audio_mel is not None:
            aligned["sensors"]["audio:mic"] = np.asarray(frame.audio_mel, dtype=np.float32)
        return aligned


def _load_factory_k(npz_path: Path) -> np.ndarray | None:
    if not npz_path.is_file():
        return None
    with np.load(npz_path) as archive:
        for key in ("K", "intrinsics", "camera_matrix"):
            if key in archive:
                arr = np.asarray(archive[key], dtype=np.float32)
                if arr.shape == (3, 3):
                    return arr
    return None
