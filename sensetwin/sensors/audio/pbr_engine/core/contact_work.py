"""Work on body zero relative to body one at a shared contact point."""

from dataclasses import dataclass

import numpy as np

from .numeric import numeric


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
    return _work(points, True)


def signed_work_j(points):
    """Return normal, sliding, rolling and spin work per validated point.

    Pre-step motion alone gives only a first-order estimate.
    Both relative velocities are body zero minus body one. Torque is a
    free couple at point_world_m. All vectors use the world frame.
    """
    return _work(points, False)


def _work(points, impulse):
    vectors = [
        points["normal_a_to_b"],
        points["force_on_body0_world_n"],
        points["torque_on_body0_contact_nm"],
        points["relative_velocity_m_s"],
        points["relative_angular_velocity_rad_s"],
    ]
    if impulse:
        vectors.extend(_after(points, vectors[3:]))
    dt = np.repeat(points["duration_s"], points["point_count"])
    if not dt.size:
        return np.empty((0, 4))
    return _submit_work(vectors, dt)


def _submit_work(vectors, dt):
    try:
        data = numeric(661, dt, np.column_stack(vectors), dt.size * 4)
    except ValueError as exc:
        raise ValueError("non-finite contact work") from exc
    return data.reshape(-1, 4)


def _after(points, motion):
    names = ("relative_velocity_m_s", "relative_angular_velocity_rad_s")
    for name, before in zip(names, motion):
        after = points.get("post_" + name)
        if after is None or after.shape != before.shape:
            raise ValueError(f"missing or misaligned post_{name}")
        yield after
