"""Apply the observation's rigid frame at the listener boundary."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def nonidentity_frame(frame):
    """Preserve the legacy arithmetic when no effective transform is present."""
    if frame is None:
        return None
    if frame.origin_world_m == (0.0, 0.0, 0.0) and np.array_equal(
            np.asarray(frame.world_to_group_rotation), np.eye(3)):
        return None
    return frame


def is_identity_frame(frame) -> bool:
    """Whether a frame preserves the existing no-transform arithmetic."""
    return nonidentity_frame(frame) is None


def group_positions(positions, frame):
    """Transform world microphone positions as points, without mutation."""
    if frame is None:
        return positions
    return np.asarray([frame.point(position) for position in positions])


def group_quaternions(quaternions, frame):
    """Compose world orientations as q_group = q_frame * q_world."""
    if frame is None:
        return quaternions
    parent = Rotation.from_matrix(frame.world_to_group_rotation).as_quat()
    vector = quaternions[:, :3]
    rotated = (parent[3] * vector + quaternions[:, 3, None] * parent[:3]
               + np.cross(parent[:3], vector))
    scalar = parent[3] * quaternions[:, 3] - vector @ parent[:3]
    result = np.column_stack((rotated, scalar))
    return result / np.linalg.norm(result, axis=1)[:, None]
