"""Unified optical tactile driver for OpenViTac XenseWS (`xensesdk`) and GelSight Mini (V4L2/OpenCV)."""
from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any
import numpy as np

from real_world.config import OpticalTactileConfig
from real_world.drivers.time_buffer import TimeBuffer, TimedItem


def resolve_v4l_device(serial_or_path: str) -> str | None:
    """Locate a Linux V4L2 camera device by serial substring under `/dev/v4l/by-id` or direct path."""
    if not serial_or_path:
        return None
    direct = Path(serial_or_path)
    if direct.exists():
        return str(direct)
    by_id = Path("/dev/v4l/by-id")
    if by_id.is_dir():
        candidates = sorted(by_id.glob(f"*{serial_or_path}*video-index0"))
        candidates.extend(sorted(by_id.glob(f"*{serial_or_path}*")))
        for link in candidates:
            try:
                target = link.resolve()
            except OSError:
                continue
            if target.exists():
                return str(target)
    return None


def _video_open_target(device: str) -> int | str:
    name = Path(device).name
    if name.startswith("video") and name[5:].isdigit():
        return int(name[5:])
    return device


class OpticalTactileSensor:
    """Background-threaded optical tactile image reader implementing `RealTactileSensor`."""

    def __init__(
        self,
        config: OpticalTactileConfig,
        *,
        max_age_s: float = 0.35,
        device_handle: Any = None,
        bgr_source: bool | None = None,
    ) -> None:
        self.config = config
        self.max_age_s = float(max_age_s)
        self.frames: TimeBuffer[np.ndarray] = TimeBuffer(maxlen=240)
        self._sensor = device_handle
        self._mode: str | None = None
        self._bgr_source = bgr_source
        self._output_enum: Any = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.frame_count = 0
        self.last_error: str | None = None

    def start(self, *, startup_timeout_s: float = 4.0) -> None:
        backend = self.config.backend.lower().strip()
        self.frame_count = 0
        self.last_error = None
        self._stop.clear()

        if backend == "xense":
            self._open_xense()
        elif backend in ("gelsight", "gelsight_opencv", "neoteai", "opencv"):
            self._open_opencv()
        else:
            raise ValueError(f"Unsupported tactile backend {self.config.backend!r}")

        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"sensetwin-tactile-{self.config.name}",
            daemon=True,
        )
        self._thread.start()
        deadline = time.monotonic() + float(startup_timeout_s)
        while time.monotonic() < deadline and self.frame_count == 0 and not self._stop.is_set():
            time.sleep(0.03)
        if self.frame_count == 0:
            err = self.last_error or "tactile device produced no frames"
            self.stop()
            raise RuntimeError(f"Tactile sensor {self.config.name} failed to start: {err}")

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._sensor is not None:
            release = getattr(self._sensor, "release", None)
            if callable(release):
                try:
                    release()
                except Exception:
                    pass
            self._sensor = None

    def latest(self) -> TimedItem[np.ndarray] | None:
        return self.frames.latest()

    def nearest(self, timestamp_s: float, *, max_dt_s: float | None = 0.08) -> TimedItem[np.ndarray] | None:
        return self.frames.nearest(timestamp_s, max_dt_s=max_dt_s)

    def read_tactile_rgb(
        self,
        *,
        max_age_s: float | None = None,
        now_mono_s: float | None = None,
    ) -> np.ndarray:
        """Return latest `(H, W, 3)` `uint8` RGB tactile frame after verifying freshness."""
        item = self.frames.latest()
        if item is None:
            raise RuntimeError(
                f"Tactile sensor {self.config.name} has no frame (last_error={self.last_error!r})"
            )
        limit = self.max_age_s if max_age_s is None else float(max_age_s)
        now = time.monotonic() if now_mono_s is None else float(now_mono_s)
        age = now - float(item.timestamp_s)
        if not (age <= limit):
            raise RuntimeError(
                f"Tactile sensor {self.config.name} stream is stale ({age:.3f}s > {limit:.3f}s; "
                f"last_error={self.last_error!r})"
            )
        return item.value.copy()

    def transform_raw_image(self, raw_image: np.ndarray, *, bgr_to_rgb: bool = True) -> np.ndarray:
        """Apply BGR->RGB, ROI crop, 90-degree rotation, and mirror flips into an owned array."""
        img = np.asarray(raw_image, dtype=np.uint8)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) tactile image; got {img.shape}")
        if bgr_to_rgb:
            img = img[..., ::-1]
        if self.config.crop_xywh is not None:
            x, y, w, h = self.config.crop_xywh
            x2 = min(x + w, img.shape[1])
            y2 = min(y + h, img.shape[0])
            if x < 0 or y < 0 or x >= img.shape[1] or y >= img.shape[0] or x2 <= x or y2 <= y:
                raise ValueError(
                    f"crop_xywh {self.config.crop_xywh} out of bounds for {img.shape[1]}x{img.shape[0]}"
                )
            img = img[y:y2, x:x2]
        turns = (int(self.config.rotate_degrees) // 90) % 4
        if turns:
            img = np.rot90(img, turns)
        if self.config.flip_horizontal:
            img = np.flip(img, axis=1)
        if self.config.flip_vertical:
            img = np.flip(img, axis=0)
        return np.array(np.ascontiguousarray(img, dtype=np.uint8), dtype=np.uint8, copy=True)

    def _open_xense(self) -> None:
        if self._sensor is None:
            try:
                from xensesdk import Sensor
            except ImportError as exc:
                raise RuntimeError("xensesdk is required for XenseWS tactile capture") from exc
            self._sensor = Sensor.create(self.config.serial)
            self._output_enum = getattr(Sensor.OutputType, self.config.output_type)
        self._mode = "xense"
        if self._bgr_source is None:
            self._bgr_source = True  # OpenCV-backed Xense Rectify returns BGR uint8

    def _open_opencv(self) -> None:
        if self._sensor is None:
            try:
                import cv2
            except ImportError as exc:
                raise RuntimeError("opencv-python is required for GelSight / V4L2 tactile capture") from exc
            dev = self.config.device_path or resolve_v4l_device(self.config.serial)
            if dev is None:
                raise RuntimeError(
                    f"Cannot find V4L2 device for tactile pad {self.config.name} "
                    f"(serial={self.config.serial!r})"
                )
            cap = cv2.VideoCapture(_video_open_target(dev), cv2.CAP_V4L2)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open tactile V4L2 device {dev!r}")
            fourcc = self.config.fourcc or ("MJPG" if "neoteai" in self.config.backend.lower() else None)
            if fourcc:
                if len(fourcc) != 4:
                    raise ValueError(f"fourcc must be 4 characters; got {fourcc!r}")
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            if self.config.width is not None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.config.width))
            if self.config.height is not None:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.config.height))
            if self.config.fps is not None:
                cap.set(cv2.CAP_PROP_FPS, int(self.config.fps))
            self._sensor = cap
        self._mode = "opencv"
        if self._bgr_source is None:
            self._bgr_source = True

    def _capture_loop(self) -> None:
        while not self._stop.is_set() and self._sensor is not None:
            try:
                if self._mode == "opencv":
                    ok, frame = self._sensor.read()
                    if not ok or frame is None:
                        self.last_error = "OpenCV tactile read returned empty frame"
                        time.sleep(0.01)
                        continue
                    raw = np.array(frame, copy=True)
                else:
                    out = self._sensor.selectSensorInfo(self._output_enum)
                    if isinstance(out, tuple):
                        out = out[0]
                    raw = np.array(out, copy=True)
                rgb = self.transform_raw_image(raw, bgr_to_rgb=bool(self._bgr_source))
                self.frames.append(time.monotonic(), rgb)
                self.frame_count += 1
                self.last_error = None
            except Exception as exc:
                self.last_error = str(exc)
                time.sleep(0.02)
