"""Immutable contact batch records and their CPU validation helpers."""
from __future__ import annotations

from dataclasses import dataclass
import math

Point = tuple[float, float, float]


@dataclass(frozen=True)
class ControlContactSample:
    """One instantaneous solved contact with its pre-substep association."""

    world: int
    shape0: int
    shape1: int
    body0: int
    body1: int
    point0_world_m: Point
    point1_world_m: Point
    midpoint_world_m: Point
    normal_a_to_b: Point
    force_on_body0_world_n: Point
    torque_on_body0_contact_nm: Point


@dataclass(frozen=True)
class ControlBodyPose:
    """One body pose associated with either contact or event evidence."""

    world: int
    body_id: int
    position_world_m: Point
    quaternion_world_xyzw: tuple[float, float, float, float]


@dataclass(frozen=True)
class ControlContactBatch:
    """An immutable CPU drain plus separate control-end event poses."""

    sample_index: int
    capture_sequence: int
    time_s: float
    duration_s: float
    contacts: tuple[ControlContactSample, ...]
    contact_body_poses: tuple[ControlBodyPose, ...]
    event_body_poses: tuple[ControlBodyPose, ...]
    shape_labels: tuple[str, ...]
    body_labels: tuple[str, ...]
    shape_body: tuple[int, ...]
    shape_world: tuple[int, ...]
    body_world: tuple[int, ...]
    pair_summaries: tuple[object, ...] = ()
    pair_impact_runs: tuple[object, ...] = ()
    dropped_samples: int = 0
    member_motion: object = None


def checked_capture(contacts, state_pre, dt):
    _checked_dt(dt)
    if contacts is None or contacts.force is None:
        raise RuntimeError("contact snapshot needs solved contact forces")
    if state_pre is None or state_pre.body_q is None:
        raise RuntimeError("contact snapshot needs pre-step body poses")


def _checked_dt(dt):
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("contact snapshot needs a positive substep")


def _checked_clock(time_s, duration_s):
    if not math.isfinite(time_s) or time_s < 0.0:
        raise ValueError("time_s must be finite and non-negative")
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("duration_s must be finite and positive")


def _sample(arrays, index):
    return _checked_sample(ControlContactSample(
        int(arrays["world"][index]), int(arrays["shape0"][index]),
        int(arrays["shape1"][index]), int(arrays["body0"][index]),
        int(arrays["body1"][index]),
        tuple(map(float, arrays["point0"][index])),
        tuple(map(float, arrays["point1"][index])),
        tuple(map(float, arrays["midpoint"][index])),
        tuple(map(float, arrays["normal"][index])),
        tuple(map(float, arrays["force"][index])),
        tuple(map(float, arrays["torque"][index])),
    ))


def _checked_sample(sample):
    vectors = tuple(value for value in vars(sample).values()
                    if isinstance(value, tuple))
    if not all(math.isfinite(value) for vector in vectors for value in vector):
        raise ValueError("contact snapshot contains non-finite contact data")
    norm = math.hypot(*sample.normal_a_to_b)
    if not math.isclose(norm, 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError("contact snapshot normal must have unit length")
    return sample


def _contact_body_ids(samples):
    bodies = {body for sample in samples
              for body in (sample.body0, sample.body1)}
    return sorted(body for body in bodies if body >= 0)


def _pose(transforms, body_id, body_world):
    row = transforms[body_id]
    values = tuple(float(value) for value in row)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("contact snapshot contains a non-finite body pose")
    norm = math.hypot(*values[3:7])
    if norm == 0.0:
        raise ValueError("contact snapshot contains a zero quaternion")
    quaternion = tuple(value / norm for value in values[3:7])
    return ControlBodyPose(
        int(body_world[body_id]), body_id, values[:3], quaternion)
