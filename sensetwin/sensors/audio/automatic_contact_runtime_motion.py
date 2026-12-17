"""Bounded true body-state sampling for production member motion."""
from __future__ import annotations

import math
import operator
import warnings
from dataclasses import replace
from types import SimpleNamespace

from .automatic_contact_geometry import rotate


def state_contact_speeds(contacts, batch, frame, positions):
    """Measure port speed from authoritative body twists when available."""
    motion = getattr(batch, "member_motion", None)
    if motion is None:
        return contacts
    values = _motion_map(motion)
    return tuple(replace(
        contact, speed_m_s=_state_speed(contact, values, frame, positions))
        for contact in contacts)


def _motion_map(motion):
    rows = motion.members if hasattr(motion, "members") else motion["members"]
    return {item.member_id if hasattr(item, "member_id") else item["member_id"]:
            item for item in rows}


def _state_speed(contact, values, frame, positions):
    ports = (contact.port_a,) if contact.port_b is None else (
        contact.port_a, contact.port_b)
    velocities = [_port_velocity(
        values[port.member_id], port, positions[port.member_id], frame)
        for port in ports]
    relative = velocities[0] if len(velocities) == 1 else _sub(
        velocities[1], velocities[0])
    return abs(_dot(relative, contact.normal))


def _port_velocity(motion, port, member_position, frame):
    value = lambda name, default: (getattr(motion, name, None)
                                   if hasattr(motion, name)
                                   else motion.get(name, default))
    velocity = frame.vector(value("end_v_m_s", (0.0, 0.0, 0.0)))
    angular = frame.vector(value("end_omega_rad_s", (0.0, 0.0, 0.0)))
    lever = _sub(port.position, member_position)
    return _add(velocity, _cross(angular, lever))


def _add(first, second):
    return tuple(a + b for a, b in zip(first, second))


def _sub(first, second):
    return tuple(a - b for a, b in zip(first, second))


def _dot(first, second):
    return sum(a * b for a, b in zip(first, second))


def _cross(first, second):
    return (first[1] * second[2] - first[2] * second[1],
            first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0])


def member_states(manager, cfg, batch, transforms):
    """Sample every configured body once from control-end body twists."""
    state = _control_state(manager)
    if state is None:
        raise RuntimeError(
            "automatic contact motion requires control-end body state")
    twists, poses = _state_arrays(state)
    bodies = _configured_bodies(cfg.body_members, batch.body_labels)
    return {
        cfg.body_members[label]: _motion_member(
            bodies[label], label, cfg, transforms, twists, poses)
        for label in cfg.body_members
    }


def _control_state(manager):
    getter = getattr(manager, "get_state_0", None)
    if getter is None:
        return None
    return _ready_state(getter())


def _ready_state(state):
    if state is None:
        return None
    return state if _has_state_arrays(state) else None


def _has_state_arrays(state):
    return all(getattr(state, name, None) is not None
               for name in ("body_qd", "body_q"))


def _body_entries(labels):
    if hasattr(labels, "items"):
        return labels.items()
    return enumerate(labels)


def _configured_bodies(declared, labels):
    found = {label: body for body, label in _body_entries(labels)
             if label in declared}
    missing = sorted(set(declared) - set(found))
    if missing:
        raise ValueError(f"configured body labels absent from model: {missing}")
    return found


def _motion_member(body, label, cfg, transforms, twists, poses):
    member = cfg.body_members[label]
    body = _body_index(body, label)
    _require_index(twists, body, "body_qd")
    _require_index(poses, body, "body_q")
    twist = twists[body]
    pose = poses[body]
    _require_row(twist, body, "body_qd", 6)
    _require_row(pose, body, "body_q", 7)
    linear = _vector(twist[:3], f"body_qd[{body}] linear velocity")
    angular = _vector(twist[3:6], f"body_qd[{body}] angular velocity")
    quaternion = _vector(pose[3:7], f"body_q[{body}] quaternion")
    transform = transforms[member]
    velocity = _member_velocity(
        linear, angular, quaternion, transform.position_m)
    return {"v_m_s": velocity, "omega_rad_s": angular}


def _body_index(body, label):
    try:
        index = operator.index(body)
    except TypeError as error:
        raise ValueError(
            f"configured body {label!r} has a non-integer id") from error
    return index


def _require_row(row, body, name, width):
    if row is None or len(row) < width:
        raise ValueError(f"{name}[{body}] is missing motion state")


def _require_index(values, body, name):
    if body < 0 or body >= len(values):
        raise ValueError(f"{name}[{body}] is outside the body state")


def _vector(values, name):
    try:
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} is missing motion state") from error
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} contains non-finite motion state")
    return result


def _state_arrays(state):
    import numpy as np

    def array(value):
        return value.numpy() if hasattr(value, "numpy") else np.asarray(value)

    twists, poses = array(state.body_qd), array(state.body_q)
    _require_state_matrix(twists, "body_qd", 6)
    _require_state_matrix(poses, "body_q", 7)
    if len(twists) != len(poses):
        raise RuntimeError("automatic contact motion body state counts differ")
    return twists, poses


def _require_state_matrix(values, name, width):
    if values.ndim != 2:
        raise RuntimeError("automatic contact motion needs body state matrices")
    if values.shape[1] < width:
        raise RuntimeError(
            "automatic contact motion has invalid body state width")


def _member_velocity(linear, angular, quaternion, offset):
    from .automatic_contact_geometry import add, cross, rotate

    rotated = rotate(quaternion, offset)
    return add(linear, cross(angular, rotated))


def member_pose_states(batch, cfg):
    """Sample member origins from the separately captured event poses."""
    labels = {label: body for body, label in _body_entries(batch.body_labels)}
    poses = {pose.body_id: pose for pose in batch.event_body_poses}
    states = {}
    for label, member in cfg.body_members.items():
        if labels[label] not in poses:
            return None
        pose = poses[labels[label]]
        offset = cfg.body_to_member[member].get(
            "position_m", (0.0, 0.0, 0.0))
        position = tuple(
            value + delta for value, delta in zip(
                pose.position_world_m,
                rotate(pose.quaternion_world_xyzw, offset)))
        states[member] = SimpleNamespace(
            position_world_m=position,
            quaternion_world_xyzw=pose.quaternion_world_xyzw)
    return states


def merge_state_pose_motion(record, pose_record):
    """Keep authoritative body state; diagnose pose/body disagreement."""
    if record is None:
        return pose_record
    _warn_conflicts(record, pose_record)
    return record


def _warn_conflicts(record, pose_record):
    if pose_record is None:
        return
    posed = {item.member_id: item for item in pose_record.members}
    for item in record.members:
        _warn_conflict(item, posed[item.member_id])


def _warn_conflict(item, fallback):
    if _conflicting(item, fallback):
        warnings.warn(
            "pose motion conflicts with body state for "
            f"{item.member_id}; retaining body state",
            RuntimeWarning, stacklevel=4)


def _conflicting(item, fallback):
    return _stationary(item) and not _stationary(fallback)


def _stationary(motion):
    return not any((*motion.start_v_m_s, *motion.end_v_m_s,
                    *motion.start_omega_rad_s, *motion.end_omega_rad_s))
