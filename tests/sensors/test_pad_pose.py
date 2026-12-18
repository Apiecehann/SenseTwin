"""Pad poses use the body frame without reading deformed vertices."""

from types import SimpleNamespace

import numpy as np

from sensetwin.sensors.tactile.pad_pose import matrix_pose
from sensetwin.sensors.tactile.gel_attachment import pose_matrix
from sensetwin.sensors.tactile.tactile import TactileSensor


def test_pose_reads_only_pad_frames() -> None:
    sensor = object.__new__(TactileSensor)
    sensor._initialize_handle = None
    sensor._invalidate_initialize_handle = None
    sensor._prim_deletion_handle = None
    sensor._pads = (
        SimpleNamespace(world_frame=pose_matrix),
        SimpleNamespace(world_frame=pose_matrix),
    )
    sensor._update_outdated_buffers = lambda: None
    poses = iter([
        np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]),
        np.array([4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 1.0]),
    ])
    sensor._pose_values = lambda env: next(poses)
    sensor.pad_state = lambda env: (_ for _ in ()).throw(
        AssertionError("pose_w must not read vertices")
    )

    result = sensor.pose_w()

    np.testing.assert_array_equal(
        result,
        np.array([
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0],
            [4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float32),
    )


def test_matrix_pose_keeps_rotation_branch_values() -> None:
    matrices = [
        np.eye(4),
        np.diag([1.0, -1.0, -1.0, 1.0]),
        np.diag([-1.0, 1.0, -1.0, 1.0]),
        np.diag([-1.0, -1.0, 1.0, 1.0]),
    ]
    expected = [
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
    for matrix, quaternion in zip(matrices, expected, strict=True):
        np.testing.assert_allclose(
            matrix_pose(matrix)[3:], quaternion, atol=1e-7
        )
