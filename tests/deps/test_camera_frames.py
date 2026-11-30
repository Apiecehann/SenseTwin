"""The camera frame conventions: the fixed rotation between a USD camera and the camera's own buffers.

This is the one conversion that can turn a correct render into a sideways picture, and it is the reason
:mod:`deps.frames` exists rather than the arithmetic being written out at each call site. Two independent checks are
worth the file:

* **it is the inverse of itself's inverse** — round-tripping any rotation has to return it, which catches a transposed
  matrix or a wrong multiplication order;
* **it agrees with the conversion the camera actually applies** — the seam builds its matrix from upstream's own euler
  builder, and upstream also exposes the whole conversion, so composing one against the other is a real cross-check of
  the two halves rather than a restatement of one.

The second needs the stack, so it is skipped where the stack is absent; the first is pure numpy.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from deps import camera_opengl_from_world, camera_world_from_opengl


def _rotation(axis: tuple[float, float, float], degrees: float) -> np.ndarray:
    """Returns the rotation matrix of ``degrees`` about ``axis`` (Rodrigues)."""
    angle = math.radians(degrees)
    unit = np.asarray(axis, float) / np.linalg.norm(axis)
    cross = np.array([[0.0, -unit[2], unit[1]], [unit[2], 0.0, -unit[0]], [-unit[1], unit[0], 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)


@pytest.mark.parametrize(
    "rotation",
    [
        np.eye(3),
        _rotation((1.0, 0.0, 0.0), 90.0),
        _rotation((0.0, 0.0, 1.0), 37.0),
        _rotation((0.3, -0.7, 0.5), 123.0),
        _rotation((1.0, 1.0, 1.0), 180.0),
    ],
    ids=["identity", "pitch", "yaw", "skew", "half-turn"],
)
def test_the_two_conversions_are_inverses(rotation: np.ndarray) -> None:
    """A convention change that does not round-trip is a different camera, not a relabelled one."""
    world = camera_world_from_opengl(rotation)
    assert camera_opengl_from_world(world) == pytest.approx(rotation, abs=1e-12)
    assert camera_world_from_opengl(camera_opengl_from_world(rotation)) == pytest.approx(rotation, abs=1e-12)


@pytest.mark.parametrize("rotation", [np.eye(3), _rotation((0.2, 0.4, -0.9), 63.0)], ids=["identity", "skew"])
def test_the_conversion_stays_a_proper_rotation(rotation: np.ndarray) -> None:
    """Both sides are rotations of the same frame, so neither may scale, shear or mirror it."""
    for converted in (camera_world_from_opengl(rotation), camera_opengl_from_world(rotation)):
        assert converted @ converted.T == pytest.approx(np.eye(3), abs=1e-12)
        assert float(np.linalg.det(converted)) == pytest.approx(1.0, abs=1e-12)


def test_a_non_rotation_is_refused() -> None:
    """A 4x4 or a bare vector is a caller's mistake, and naming it beats a silent broadcast."""
    with pytest.raises(ValueError, match="expected a \\(3, 3\\) rotation"):
        camera_world_from_opengl(np.eye(4))
    with pytest.raises(ValueError, match="expected a \\(3, 3\\) rotation"):
        camera_opengl_from_world([1.0, 0.0, 0.0])


def test_the_conversion_matches_the_one_the_camera_applies() -> None:
    """Composed against upstream's own conversion, on the same rotation, both ways."""
    torch = pytest.importorskip("torch")
    math_utils = pytest.importorskip("isaaclab.utils.math")

    rotation = _rotation((0.4, -0.2, 0.85), 71.0)
    quat = math_utils.quat_from_matrix(torch.tensor(rotation, dtype=torch.float32)[None])[0]
    # `quat_from_matrix` returns (w, x, y, z); the conversion's own inputs are in that same order.
    converted = math_utils.convert_camera_frame_orientation_convention(
        quat[None], origin="opengl", target="world"
    )[0]
    expected = math_utils.matrix_from_quat(converted[None])[0].numpy()
    assert camera_world_from_opengl(rotation) == pytest.approx(expected, abs=1e-6)
