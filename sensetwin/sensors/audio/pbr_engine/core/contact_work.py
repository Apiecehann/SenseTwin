"""Work on body zero relative to body one at a shared contact point."""

import numpy as np


def signed_work_j(points):
    """Return normal, sliding, rolling and spin work per validated point.

    Both relative velocities are body zero minus body one. Torque is a
    free couple at point_world_m. All vectors use the world frame.
    """
    normal = points["normal_a_to_b"].astype(np.float64)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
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
    axial = _dot(load, normal) * _dot(motion, normal)
    return axial, _dot(load, motion) - axial


def _dot(left, right):
    return np.einsum("ij,ij->i", left, right)
