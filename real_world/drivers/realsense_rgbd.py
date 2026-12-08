"""Hardware-aligned Intel RealSense D435i / D405 RGB-D capture driver (`RealRGBDCamera`)."""
from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any
import numpy as np

from real_world.config import RealSenseViewConfig
from real_world.drivers.time_buffer import TimeBuffer, TimedItem
from real_world.rotation import adjust_intrinsics_rotate_180, rotate_optical_extrinsics_180
from real_world.specs import CameraCalibration


@dataclass(frozen=True, slots=True)
class RGBDFrame:
    """Single color-aligned RGB-D sample in `SenseTwin` conventions (`RGB uint8`, `float32` meters)."""

    rgb: np.ndarray
    depth_m: np.ndarray
    device_timestamp_ms: float | None = None


class RealSenseRGBDCamera:
    """Background-threaded `pyrealsense2` RGB-D reader with `rotate_180` geometry & staleness guard."""

    def __init__(
        self,
        config: RealSenseViewConfig,
        *,
        max_age_s: float = 0.35,
        rs_module: Any = None,
    ) -> None:
        self.config = config
        self.max_age_s = float(max_age_s)
        self._rs = rs_module
        self.frames: TimeBuffer[RGBDFrame] = TimeBuffer(maxlen=max(90, int(config.fps) * 5))
        self._intrinsics_k: np.ndarray | None = None
        self._dist_coeffs: np.ndarray | None = None
        self._depth_scale_m: float = 0.001
        self._pipeline: Any = None
        self._align: Any = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.frame_count = 0
        self.last_error: str | None = None

    @property
    def intrinsics_k(self) -> np.ndarray | None:
        """Return `(3, 3)` pinhole intrinsics, already principal-point adjusted if `rotate_180=True`."""
        return None if self._intrinsics_k is None else self._intrinsics_k.copy()

    @property
    def dist_coeffs(self) -> np.ndarray | None:
        """Return `(5,)` factory distortion coefficients if available."""
        return None if self._dist_coeffs is None else self._dist_coeffs.copy()

    def build_calibration(
        self,
        extrinsics_4x4_m: np.ndarray,
        *,
        parent_frame: str | None = None,
    ) -> CameraCalibration:
        """Wrap live hardware intrinsics with `extrinsics_4x4_m`, applying `R_z(pi)` if needed."""
        if self._intrinsics_k is not None:
            k = self._intrinsics_k.copy()
        else:
            w, h = self.config.width, self.config.height
            k = np.array(
                [[0.90625 * w, 0.0, 0.5 * w], [0.0, 0.90625 * w, 0.5 * h], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
            if self.config.rotate_180:
                k = adjust_intrinsics_rotate_180(k, w, h)
        extr = np.asarray(extrinsics_4x4_m, dtype=np.float32).reshape(4, 4).copy()
        if self.config.rotate_180 and not self.config.calibrated_in_rotated_frame:
            extr = rotate_optical_extrinsics_180(extr)
        return CameraCalibration(
            name=self.config.name,
            intrinsics_k=k,
            cam_to_world=extr,
            frame=parent_frame or self.config.frame,
        )

    def start(self, *, startup_timeout_s: float = 6.0) -> None:
        if self._rs is None:
            try:
                import pyrealsense2 as rs
            except ImportError as exc:
                raise RuntimeError("pyrealsense2 is required for RealSenseRGBDCamera") from exc
            self._rs = rs

        self._stop.clear()
        self.frame_count = 0
        self.last_error = None

        for _ in range(1, 4):
            if self._open_pipeline():
                self._thread = threading.Thread(
                    target=self._capture_loop,
                    name=f"sensetwin-rs-{self.config.name}",
                    daemon=True,
                )
                self._thread.start()
                deadline = time.monotonic() + float(startup_timeout_s)
                while time.monotonic() < deadline and self.frame_count == 0 and not self._stop.is_set():
                    time.sleep(0.03)
                if self.frame_count > 0:
                    return
            self.stop()
            self._stop.clear()
            time.sleep(0.4)

        raise RuntimeError(
            f"RealSense {self.config.name} (serial={self.config.serial!r}) produced no frames: "
            f"{self.last_error}"
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._pipeline = None
        self._align = None

    def latest(self) -> TimedItem[RGBDFrame] | None:
        return self.frames.latest()

    def nearest(self, timestamp_s: float, *, max_dt_s: float | None = 0.08) -> TimedItem[RGBDFrame] | None:
        return self.frames.nearest(timestamp_s, max_dt_s=max_dt_s)

    def read_rgbd(
        self,
        *,
        max_age_s: float | None = None,
        now_mono_s: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return latest `(rgb_uint8_HxWx3, depth_float32_meters_HxW)` after verifying freshness."""
        item = self.frames.latest()
        if item is None:
            raise RuntimeError(
                f"RealSense {self.config.name} buffer is empty (last_error={self.last_error!r})"
            )
        limit = self.max_age_s if max_age_s is None else float(max_age_s)
        now = time.monotonic() if now_mono_s is None else float(now_mono_s)
        age = now - float(item.timestamp_s)
        if not (age <= limit):
            raise RuntimeError(
                f"RealSense {self.config.name} stream is stale ({age:.3f}s > {limit:.3f}s; "
                f"last_error={self.last_error!r})"
            )
        return item.value.rgb.copy(), item.value.depth_m.copy()

    def process_raw_pair(
        self,
        color_rgb: np.ndarray,
        depth_raw: np.ndarray | None,
        *,
        bgr_input: bool = False,
        device_timestamp_ms: float | None = None,
    ) -> RGBDFrame:
        """Convert raw SDK arrays into an owned `RGBDFrame` (never retaining SDK C++ buffers)."""
        rgb = np.asarray(color_rgb, dtype=np.uint8)
        if bgr_input:
            rgb = rgb[..., ::-1]
        if depth_raw is None:
            depth_m = np.zeros(rgb.shape[:2], dtype=np.float32)
        else:
            raw = np.asarray(depth_raw)
            if np.issubdtype(raw.dtype, np.floating):
                depth_m = raw.astype(np.float32)
            else:
                depth_m = raw.astype(np.float32) * float(self._depth_scale_m)
        if self.config.rotate_180:
            rgb = np.rot90(rgb, 2)
            depth_m = np.rot90(depth_m, 2)
        return RGBDFrame(
            rgb=np.array(np.ascontiguousarray(rgb, dtype=np.uint8), dtype=np.uint8, copy=True),
            depth_m=np.array(np.ascontiguousarray(depth_m, dtype=np.float32), dtype=np.float32, copy=True),
            device_timestamp_ms=device_timestamp_ms,
        )

    def _open_pipeline(self) -> bool:
        rs = self._rs
        pipeline = rs.pipeline()
        cfg = rs.config()
        if self.config.serial:
            cfg.enable_device(self.config.serial)
        cfg.enable_stream(
            rs.stream.color,
            self.config.width,
            self.config.height,
            rs.format.rgb8,
            self.config.fps,
        )
        if self.config.enable_depth:
            cfg.enable_stream(
                rs.stream.depth,
                self.config.width,
                self.config.height,
                rs.format.z16,
                self.config.fps,
            )
            self._align = rs.align(rs.stream.color)
        try:
            profile = pipeline.start(cfg)
            intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            raw_k = np.array(
                [
                    [float(intr.fx), 0.0, float(intr.ppx)],
                    [0.0, float(intr.fy), float(intr.ppy)],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
            if self.config.rotate_180:
                raw_k = adjust_intrinsics_rotate_180(raw_k, int(intr.width), int(intr.height))
            self._intrinsics_k = raw_k
            coeffs = getattr(intr, "coeffs", None)
            if coeffs is not None:
                self._dist_coeffs = np.asarray(coeffs, dtype=np.float32).copy()
            if self.config.enable_depth:
                self._depth_scale_m = float(
                    profile.get_device().first_depth_sensor().get_depth_scale()
                )
            self._pipeline = pipeline
            return True
        except Exception as exc:
            self.last_error = str(exc)
            try:
                pipeline.stop()
            except Exception:
                pass
            return False

    def _capture_loop(self) -> None:
        while not self._stop.is_set() and self._pipeline is not None:
            try:
                frames = self._pipeline.wait_for_frames(timeout_ms=1000)
                if self._align is not None:
                    frames = self._align.process(frames)
                c_frame = frames.get_color_frame()
                if not c_frame:
                    self.last_error = "missing color frame"
                    continue
                color = np.array(c_frame.get_data(), copy=True)
                depth = None
                if self.config.enable_depth:
                    d_frame = frames.get_depth_frame()
                    if d_frame:
                        depth = np.array(d_frame.get_data(), copy=True)
                sample = self.process_raw_pair(
                    color,
                    depth,
                    bgr_input=False,
                    device_timestamp_ms=float(c_frame.get_timestamp()),
                )
                self.frames.append(time.monotonic(), sample)
                self.frame_count += 1
                self.last_error = None
            except Exception as exc:
                self.last_error = str(exc)
                time.sleep(0.02)
