"""Camera frame conventions: the one conversion between a USD camera prim and the camera's own buffers.

A camera's orientation exists in two conventions inside this stack and they are not the same one:

* a **USD camera prim** is authored in OpenGL — looking down ``-Z`` with ``+Y`` up — and that is what
  ``CameraCfg.OffsetCfg`` is converted into before the prim is created;
* the **camera data buffers** hold the camera's orientation in Isaac Lab's ``"world"`` convention — looking along
  ``+X`` with ``+Z`` up — which the camera sensor writes from the prim's world transform and the renderer converts
  back to OpenGL before it traces rays.

The conversion is a fixed rotation, so getting it wrong is not a subtle tilt: it is a **90-degree roll** of every
frame, which an image shows as a sideways scene and a number shows as nothing at all. It lives here, in the seam,
because the matrix that expresses it is upstream's (``isaaclab.utils.math``) and no file outside ``deps/**`` may
import that — while the tool that checks a render against its mount does need to name the convention the sensor is
expected to report.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = ["CAMERA_CONVENTION_ORDER", "camera_opengl_from_world", "camera_world_from_opengl"]

CAMERA_CONVENTION_ORDER: str = "XYZ"
"""Euler order of the fixed rotation between the two conventions [-].

Copied from the conversion itself rather than chosen: ``convert_camera_frame_orientation_convention`` rotates by
``(pi/2, -pi/2, 0)`` in this order.
"""

_CONVENTION: np.ndarray | None = None


def _convention() -> np.ndarray:
    """Returns the fixed rotation matrix that takes the OpenGL camera axes to the world convention's [-].

    Resolved from upstream's own matrix builder, once, so the number cannot drift from the conversion the renderer
    applies.

    Returns:
        A ``(3, 3)`` rotation matrix.
    """
    global _CONVENTION
    if _CONVENTION is None:
        import torch

        from isaaclab.utils.math import matrix_from_euler

        angles = torch.tensor([math.pi / 2.0, -math.pi / 2.0, 0.0], dtype=torch.float32)
        _CONVENTION = matrix_from_euler(angles, CAMERA_CONVENTION_ORDER).numpy().astype(np.float64)
    return _CONVENTION


def _as_rotation(rotation: Any) -> np.ndarray:
    """Returns a ``(3, 3)`` float64 rotation from anything array-like."""
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"expected a (3, 3) rotation matrix, got shape {matrix.shape}")
    return matrix


def camera_world_from_opengl(rotation: Any) -> np.ndarray:
    """Converts a camera rotation from the OpenGL (USD) convention to the world convention.

    Args:
        rotation: A ``(3, 3)`` rotation whose columns are the camera's axes in a parent or world frame, OpenGL
            convention (``+X`` right, ``+Y`` up, ``-Z`` forward).

    Returns:
        The same orientation in the world convention (``+X`` forward, ``+Y`` left, ``+Z`` up).
    """
    return _as_rotation(rotation) @ _convention().T


def camera_opengl_from_world(rotation: Any) -> np.ndarray:
    """Converts a camera rotation from the world convention back to the OpenGL (USD) one.

    Args:
        rotation: A ``(3, 3)`` rotation in the world convention.

    Returns:
        The same orientation in the OpenGL convention.
    """
    return _as_rotation(rotation) @ _convention()
