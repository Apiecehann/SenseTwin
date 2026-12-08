"""Managed lifecycle wrapper for a physical robot station (`DeoxysFrankaArm` + RGB-D + tactile)."""
from __future__ import annotations

from typing import Any, Callable
import numpy as np

from real_world.aligner import SenseTwinObservationAligner
from real_world.config import RealHardwareConfig
from real_world.drivers.franka_deoxys import DeoxysFrankaArm
from real_world.drivers.realsense_rgbd import RealSenseRGBDCamera
from real_world.drivers.spacemouse import SpaceMouseTeleop
from real_world.drivers.tactile_optical import OpticalTactileSensor
from real_world.specs import CameraCalibration


class RealHardwareStation:
    """Owns leak-safe startup and isolated teardown of physical arm, RGB-D, tactile, and SpaceMouse devices."""

    def __init__(
        self,
        config: RealHardwareConfig,
        *,
        enable_teleop: bool = False,
        require_depth_calibrations: bool = True,
        arm_factory: Callable[[Any], Any] = DeoxysFrankaArm,
        camera_factory: Callable[..., Any] = RealSenseRGBDCamera,
        tactile_factory: Callable[..., Any] = OpticalTactileSensor,
        teleop_factory: Callable[..., Any] = SpaceMouseTeleop,
    ) -> None:
        self.config = config
        self.enable_teleop = enable_teleop
        self.require_depth_calibrations = require_depth_calibrations
        self._arm_factory = arm_factory
        self._camera_factory = camera_factory
        self._tactile_factory = tactile_factory
        self._teleop_factory = teleop_factory
        self.aligner = SenseTwinObservationAligner(
            image_size_wh=config.image_size_wh,
            tactile_size_wh=config.tactile_size_wh,
            fps_points=config.fps_points,
            workspace_bounds=(config.franka.safety.workspace_low_m, config.franka.safety.workspace_high_m),
        )
        self.arm: Any = None
        self.cameras: dict[str, Any] = {}
        self.tactile_pads: dict[str, Any] = {}
        self.teleop: Any = None
        self.calibrations: dict[str, CameraCalibration] = {}

    def __enter__(self) -> "RealHardwareStation":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def open(self) -> None:
        if self.config.embodiment.lower() != "franka":
            raise NotImplementedError(
                f"Live RealHardwareStation currently supports 'franka'; got {self.config.embodiment!r}"
            )
        stale_limit = float(self.config.franka.safety.sensor_stale_after_s)
        try:
            handeye = self.aligner.load_franka_handeye_defaults(self.config.handeye_dir)
            for cam_cfg in self.config.cameras:
                if cam_cfg.enable_depth and self.require_depth_calibrations:
                    tf_key = "wrist_T_flange" if cam_cfg.frame in ("flange", "ee") else "scene_T_base"
                    if tf_key not in handeye:
                        raise FileNotFoundError(
                            f"Depth-enabled camera {cam_cfg.name!r} requires calibrated {tf_key} "
                            f"under {self.config.handeye_dir} (refusing silent identity fallback)"
                        )

            # Register each device on `self` BEFORE calling `.connect()` / `.start()` so partial
            # startup failures always clean up already-allocated sockets, threads, or serial ports.
            self.arm = self._arm_factory(self.config.franka)
            self.arm.connect()

            for cam_cfg in self.config.cameras:
                cam = self._camera_factory(cam_cfg, max_age_s=stale_limit)
                self.cameras[cam_cfg.name] = cam
                cam.start()
                is_wrist = cam_cfg.frame in ("flange", "ee")
                tf_key = "wrist_T_flange" if is_wrist else "scene_T_base"
                frame_key = "wrist_frame" if is_wrist else "scene_frame"
                extr = handeye.get(tf_key)
                if extr is not None:
                    resolved_frame = str(handeye.get(frame_key, cam_cfg.frame))
                    self.calibrations[cam_cfg.name] = cam.build_calibration(
                        extr,
                        parent_frame=resolved_frame,
                    )
                elif not cam_cfg.enable_depth:
                    self.calibrations[cam_cfg.name] = cam.build_calibration(np.eye(4, dtype=np.float32))

            for pad_cfg in self.config.tactile_pads:
                pad = self._tactile_factory(pad_cfg, max_age_s=stale_limit)
                self.tactile_pads[pad_cfg.name] = pad
                pad.start()

            if self.enable_teleop:
                self.teleop = self._teleop_factory(
                    self.config.teleop,
                    deoxys_root=self.config.franka.deoxys_root,
                )
                self.teleop.start()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        teleop = self.teleop
        self.teleop = None
        if teleop is not None:
            try:
                teleop.close()
            except Exception:
                pass

        pads = list(self.tactile_pads.values())
        self.tactile_pads.clear()
        for pad in pads:
            try:
                pad.stop()
            except Exception:
                pass

        cams = list(self.cameras.values())
        self.cameras.clear()
        for cam in cams:
            try:
                cam.stop()
            except Exception:
                pass

        arm = self.arm
        self.arm = None
        if arm is not None:
            try:
                arm.close()
            except Exception:
                pass
