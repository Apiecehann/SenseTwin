"""Unit tests for the `real_world` Sim-to-Real observation aligner."""
from __future__ import annotations

import numpy as np

from real_world import CameraCalibration, RealObservationFrame, SenseTwinObservationAligner
from sensetwin.sensors.tactile.tactile_frame import TactileFrame


def test_aligner_fuses_rgbd_pointcloud_and_resizes_tactile() -> None:
    aligner = SenseTwinObservationAligner(image_size_wh=(160, 120), tactile_size_wh=(160, 120), fps_points=256)
    rgb = np.full((240, 320, 3), 128, dtype=np.uint8)
    depth = np.full((240, 320), 0.55, dtype=np.float32)
    tac_l = np.full((480, 640, 3), 90, dtype=np.uint8)
    tac_r = np.full((480, 640, 3), 110, dtype=np.uint8)

    frame = RealObservationFrame(
        timestamp_s=1.0,
        joint_pos=np.zeros(7, dtype=np.float32),
        gripper_width=0.04,
        rgb={"scene": rgb},
        depth_m={"scene": depth},
        tactile={
            "pad_left": TactileFrame(tac_l),
            "pad_right": TactileFrame(tac_r),
        },
        jaw_wrench_6d=np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    k = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    cam_to_world = np.eye(4, dtype=np.float32)
    cam_to_world[:3, 3] = [0.45, 0.0, 0.70]
    cam_to_world[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float32)

    out = aligner.align_frame(frame, {"scene": CameraCalibration("scene", k, cam_to_world)})
    assert out["observation.state"].shape == (8,)
    assert out["images"]["scene"].shape == (120, 160, 3)
    assert out["sensors"]["tactile:pad_left"].shape == (120, 160, 3)
    assert out["sensors"]["tactile:pad_right"].shape == (120, 160, 3)
    assert "tactile_depth:pad_left" not in out["sensors"]
    assert out["sensors"]["pointcloud_fused:workspace"].shape == (256, 6)
    assert out["sensors"]["force:jaw_6d"].shape == (6,)
