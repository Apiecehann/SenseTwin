"""Pad poses use the body frame without reading deformed vertices."""

from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from sensetwin.sensors.tactile.pad_pose import matrix_pose
from sensetwin.sensors.tactile.gel_attachment import pad_frame, pose_matrix
from sensetwin.sensors.tactile.gel_body import GelPad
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


def _assert_quaternion_equivalent(
    actual: np.ndarray,
    expected: np.ndarray,
) -> None:
    np.testing.assert_allclose(np.linalg.norm(actual), 1.0, atol=1e-6)
    direct = np.max(np.abs(actual - expected))
    negated = np.max(np.abs(actual + expected))
    assert min(direct, negated) <= 1e-6


def test_matrix_pose_matches_random_rotation_quaternions() -> None:
    random = np.random.default_rng(20261218)
    for _ in range(512):
        rotation = Rotation.random(random_state=random).as_matrix()
        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = random.normal(size=3)

        pose = matrix_pose(matrix)

        np.testing.assert_allclose(pose[:3], matrix[:3, 3], atol=1e-7)
        _assert_quaternion_equivalent(
            pose[3:], Rotation.from_matrix(rotation).as_quat()
        )
        np.testing.assert_allclose(
            Rotation.from_quat(pose[3:]).as_matrix(),
            rotation,
            atol=1e-6,
        )


def test_matrix_pose_y_and_z_branches_match_legacy_component_order() -> None:
    for axis in ("y", "z"):
        rotation = Rotation.from_euler(axis, 3.0 * np.pi / 4.0).as_matrix()
        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        expected = Rotation.from_matrix(rotation).as_quat()
        _assert_quaternion_equivalent(matrix_pose(matrix)[3:], expected)


def test_pose_w_matches_left_and_right_composed_pad_frames() -> None:
    left = GelPad(
        "pad_left", None, 0, 0, body_row=0,
        placement=pad_frame(
            (0.0, -0.0069253, 0.027),
            (-2.0 ** -0.5, 0.0, 0.0, 2.0 ** -0.5),
        ),
    )
    right = GelPad(
        "pad_right", None, 0, 0, body_row=1,
        placement=pad_frame(
            (0.0, 0.0069253, 0.027),
            (2.0 ** -0.5, 0.0, 0.0, 2.0 ** -0.5),
        ),
    )
    body = np.concatenate([
        [0.4, -0.2, 0.8],
        Rotation.from_euler(
            "xyz", (-np.pi / 4.0, -3.0 * np.pi / 4.0, -7.0 * np.pi / 12.0)
        ).as_quat(),
    ])
    sensor = object.__new__(TactileSensor)
    sensor._initialize_handle = None
    sensor._invalidate_initialize_handle = None
    sensor._prim_deletion_handle = None
    sensor._pads = (left, right)
    sensor._update_outdated_buffers = lambda: None
    sensor._pose_values = lambda env: body

    poses = sensor.pose_w()

    for env, pad in enumerate((left, right)):
        frame = pad.world_frame(body)
        np.testing.assert_allclose(poses[env, :3], frame[:3, 3], atol=1e-7)
        _assert_quaternion_equivalent(
            poses[env, 3:], Rotation.from_matrix(frame[:3, :3]).as_quat()
        )
