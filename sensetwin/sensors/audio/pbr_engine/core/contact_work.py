"""Work on body zero relative to body one at a shared contact point."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ContactPointEvent:
    """Producer binding for one validated clock increment."""

    source_id: str
    segment_id: str
    world: int
    shapes: tuple[int, int]
    start_s: float
    points: dict[str, np.ndarray]


def impulse_work_j(points):
    """Partition discrete work using common frozen contact arms."""
    midpoint = dict(points)
    for name in ("relative_velocity_m_s", "relative_angular_velocity_rad_s"):
        before = points[name].astype(np.float64)
        after = points.get("post_" + name)
        if after is None or after.shape != before.shape:
            raise ValueError(f"missing or misaligned post_{name}")
        midpoint[name] = (before + after) * 0.5
    return signed_work_j(midpoint)


def signed_work_j(points):
    """Return normal, sliding, rolling and spin work per validated point.

    Pre-step motion alone gives only a first-order estimate.
    Both relative velocities are body zero minus body one. Torque is a
    free couple at point_world_m. All vectors use the world frame.
    """
    normal = points["normal_a_to_b"].astype(np.float64)
    axial, slide = _power(
        normal, points["force_on_body0_world_n"],
        points["relative_velocity_m_s"])
    spin, roll = _power(
        normal, points["torque_on_body0_contact_nm"],
        points["relative_angular_velocity_rad_s"])
    dt = np.repeat(points["duration_s"], points["point_count"])
    work = np.column_stack((axial, slide, roll, spin)) * dt[:, None]
    if not np.isfinite(work).all():
        raise ValueError("non-finite contact work")
    return work


def _power(normal, load, motion):
    load = load.astype(np.float64)
    motion = motion.astype(np.float64)
    norm_sq = _dot(normal, normal)
    axial = _dot(load, normal) * _dot(motion, normal) / norm_sq
    # Cross both operands to rotate their tangents by the same quarter
    # turn. Subtracting axial power from total can erase small work.
    tangent = _dot(np.cross(load, normal), np.cross(motion, normal))
    return axial, tangent / norm_sq


def _dot(left, right):
    return np.einsum("ij,ij->i", left, right)
