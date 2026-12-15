"""Pure bounded member-motion records and consecutive-pose estimates."""
from __future__ import annotations

from dataclasses import dataclass
import math

from .automatic_contact_geometry import dot, scale, sub

Vector3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class MemberMotion:
    """One body's control-interval endpoint motion, including static bodies."""
    member_id: str
    start_v_m_s: Vector3
    end_v_m_s: Vector3
    start_omega_rad_s: Vector3
    end_omega_rad_s: Vector3
    max_delta_v_m_s: float
    max_delta_omega_rad_s: float
    time_s: float
    source: str


@dataclass(frozen=True, slots=True)
class MotionRecord:
    """A bounded O(B) snapshot; no preceding or following batches are kept."""
    time_s: float
    source: str
    members: tuple[MemberMotion, ...]


def member_velocities(current, previous, dt):
    """Finite-difference member origins over consecutive control steps."""
    if not previous or dt <= 0:
        return {}
    return {member: scale(sub(position, previous[member]), 1.0 / dt)
            for member, position in current.items() if member in previous}


def contact_speeds(found, previous, dt):
    """Measure relative normal velocity at each mapped contact port."""
    before = {contact.key: contact for contact in previous.contacts} if (
        previous) else {}
    return tuple(replace_contact(contact, speed_m_s=_normal_speed(
        contact, before.get(contact.key), dt))
        for _, contact in sorted(found.items()))


def replace_contact(contact, speed_m_s):
    from dataclasses import replace
    return replace(contact, speed_m_s=speed_m_s)


def _normal_speed(contact, previous, dt):
    if previous is None or dt <= 0:
        return 0.0
    delta = sub(contact.port_a.position, previous.port_a.position)
    first = scale(delta, 1 / dt)
    second = first
    if contact.port_b is not None:
        delta = sub(contact.port_b.position, previous.port_b.position)
        second = scale(delta, 1 / dt)
    return abs(dot(sub(second, first), contact.normal))


def build_motion_record(current, previous, dt, time_s=None,
                        older=None, source="pose_fd") -> MotionRecord | None:
    """Construct one O(B) record from at most three bounded pose captures."""
    if not current:
        return None
    if previous is None:
        previous = current
    members = tuple(
        _member(member, pose, previous.get(member), older, dt, time_s, source)
        for member, pose in sorted(current.items()))
    return MotionRecord(float(time_s or 0.0), source, members)


def _member(member, pose, before, older, dt, time_s, source):
    start_v = _velocity(pose, before, dt)
    end_v = _velocity(before, before, dt)
    start_w = _angular(pose, before, dt)
    end_w = _angular(before, before, dt)
    if older is not None:
        older_pose = older.get(member)
        if before is not None and older_pose is not None:
            start_v = _velocity(before, older_pose, dt)
            end_v = _velocity(pose, before, dt)
            start_w = _angular(before, older_pose, dt)
            end_w = _angular(pose, before, dt)
    else:
        start_v = end_v = _velocity(pose, before, dt)
        start_w = end_w = _angular(pose, before, dt)
    return MemberMotion(
        str(member), start_v, end_v, start_w, end_w,
        magnitude(sub(start_v, end_v)), magnitude(sub(start_w, end_w)),
        float(time_s or 0.0), source)


def _velocity(pose, before, dt):
    if before is None or dt <= 0:
        return (0.0, 0.0, 0.0)
    delta = sub(position(pose), position(before))
    return scale(delta, 1.0 / float(dt))


def _angular(pose, before, dt):
    if before is None or dt <= 0:
        return (0.0, 0.0, 0.0)
    delta = quaternion_delta(quaternion(pose), quaternion(before))
    return scale(delta, 1.0 / float(dt))


def quaternion_delta(current, before):
    """Return the shortest-arc xyzw delta as a rotation-vector proxy."""
    from .automatic_contact_geometry import cross
    sign = -1.0 if sum(a * b for a, b in zip(current, before)) < 0 else 1.0
    vector = tuple(sign * b for b in before)
    xyz = cross(current[:3], vector[:3])
    scalar = current[3] * vector[3] + sum(
        a * b for a, b in zip(current[:3], vector[:3]))
    angle = 2.0 * math.atan2(math.sqrt(sum(v * v for v in xyz)), scalar)
    norm = math.sqrt(sum(v * v for v in xyz))
    if norm < 1e-15:
        return (0.0, 0.0, 0.0)
    return tuple(angle * value / norm for value in xyz)


def position(pose):
    return vector(getattr(pose, "position_world_m", None) or
                  _field(pose, "position_m", "position"))


def quaternion(pose):
    return vector(getattr(pose, "quaternion_world_xyzw", None) or
                  _field(pose, "quaternion_xyzw", "quaternion"))


def _field(pose, *names):
    value = next((_pose_field(pose, name) for name in names
                  if _pose_field(pose, name) is not None), None)
    return (0.0, 0.0, 0.0, 1.0) if value is None else value


def _pose_field(pose, name):
    return pose.get(name) if isinstance(pose, dict) else getattr(
        pose, name, None)


def vector(values):
    return tuple(float(value) for value in values)


def magnitude(values):
    return math.sqrt(sum(value * value for value in values))


def build_state_motion_record(current, previous, time_s,
                              source="simulator_body_state"):
    """Build endpoint v/omega records from true bounded body-state samples."""
    if not current:
        return None
    previous = previous or {}
    members = []
    for member, state in sorted(current.items()):
        end_v, end_w = _state_motion(state, member)
        before = _previous_state(previous, member, state)
        start_v, start_w = _state_motion(before, member)
        members.append(MemberMotion(
            str(member), start_v, end_v, start_w, end_w,
            magnitude(sub(start_v, end_v)),
            magnitude(sub(start_w, end_w)), float(time_s), source))
    return MotionRecord(float(time_s), source, tuple(members))


def _previous_state(previous, member, current):
    if not previous:
        return current
    state = previous.get(member)
    if state is None:
        raise ValueError(f"previous motion state is missing member {member!r}")
    return state


def _state_motion(state, member):
    if state is None:
        raise ValueError(f"motion state is missing member {member!r}")
    try:
        return state["v_m_s"], state["omega_rad_s"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"motion state is incomplete for member {member!r}") from error
