"""Rotation conversions used by both sensors and robots."""

from __future__ import annotations

import torch

__all__ = ["quat_to_matrix"]


def quat_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    """Converts ``(x, y, z, w)`` quaternions to rotation matrices.

    Args:
        quat: ``(num_envs, 4)`` unit quaternions in scalar-last order.

    Returns:
        ``(num_envs, 3, 3)`` rotation matrices.
    """
    x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    row0 = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
        ],
        dim=-1,
    )
    row1 = torch.stack(
        [
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
        ],
        dim=-1,
    )
    row2 = torch.stack(
        [
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    )
    return torch.stack([row0, row1, row2], dim=-2)
