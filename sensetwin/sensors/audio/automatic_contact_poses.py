"""Sample event-time acoustic member poses in the group frame."""
from __future__ import annotations

from dataclasses import replace

from .automatic_contact_geometry import (
    matrix, member_frame, quaternion_from_matrix,
)
from .automatic_contact_mapping import placed_ports
from .automatic_contact_model import AutomaticMemberPose
from .newton_contact import GroupFrame
from .pbr_engine.physics.group.frames import GroupObjectFrame
from .pbr_engine.physics.group.model import ObjectPose

_TIME_TOLERANCE_S = 1.0e-9


def capture_time(time_s, captures):
    """Return the capture end whose interval contains the event time."""
    return next((batch.time_s for batch in captures
                 if batch.time_s - batch.duration_s - 1.0e-12 <= time_s
                 <= batch.time_s + 1.0e-12), time_s)


def event_time_aliases(acoustics, captures):
    """Map physical impact times to their sampled capture-end pose times."""
    if acoustics is None:
        return {}
    return {event.time_s: capture_time(event.time_s, captures)
            for event in acoustics.strikes}


def event_member_poses(captures, registry, event_times, policy, rejected=(),
                       aliases=None):
    """Use each event's own end-state poses; never interpolate captures."""
    frame = policy.group_frame or GroupFrame()
    by_time = {batch.time_s: batch for batch in captures}
    aliases = aliases or {}
    result = []
    for event in sorted(set(event_times) - set(rejected)):
        sampled = aliases.get(event, event)
        batch = by_time.get(sampled)
        if batch is None:
            raise ValueError(f"event {event} has no sampled end-state poses")
        result.extend(_member_poses(sampled, batch, registry, frame))
    return tuple(sorted(
        result, key=lambda pose: (pose.time_s, pose.member_id)))


def event_port_positions(captures, registry, ports, policy, event,
                         port_context=None):
    """Place authored ports at the event's own sampled body poses."""
    batch = next((item for item in captures if item.time_s == event), None)
    if batch is None:
        return {}
    frame = policy.group_frame or GroupFrame()
    placed = placed_ports(
        ports, batch, registry, frame, batch.event_body_poses,
        port_context=port_context)
    return {port.name: port.position for port in placed}


def _member_poses(time_s, batch, registry, frame):
    result, seen = [], set()
    for pose in batch.event_body_poses:
        member = _acoustic_member(registry, pose.body_id)
        if member is None:
            continue
        position, rotation = member_frame(
            pose, registry.body_to_member[member], frame)
        rotation = _group_rotation(rotation, frame)
        seen.add(member)
        result.append(AutomaticMemberPose(time_s, member, position, rotation))
    _require_members(seen, registry)
    return result


def _acoustic_member(registry, body_id):
    member = registry.body_members.get(body_id)
    return None if member in (None, -1) else member


def _require_members(seen, registry):
    missing = set(registry.body_to_member) - seen
    if missing:
        raise ValueError(f"event pose is missing members {sorted(missing)}")


def _group_rotation(rotation, frame):
    rows = frame.world_to_group_rotation
    if rows is None:
        return rotation
    local_matrix = matrix(rotation)
    combined = tuple(tuple(
        sum(row[column] * local_matrix[column][other] for column in range(3))
        for other in range(3)) for row in rows)
    return quaternion_from_matrix(combined)


def event_frames(objects, poses, aliases=None):
    """Place every member at each sampled or aliased event time."""
    times = {}
    for pose in poses:
        times.setdefault(pose.time_s, {})[pose.member_id] = pose
    for event_time, capture_time in (aliases or {}).items():
        if any(abs(event_time - existing) <= _TIME_TOLERANCE_S
               for existing in times):
            continue
        times[event_time] = times[capture_time]
    return tuple(GroupObjectFrame(time_s, _frame(members, objects))
                 for time_s, members in sorted(times.items()))


def _frame(members, objects):
    if set(members) != {member.id for member in objects}:
        raise ValueError("automatic event frame must contain every member")
    return tuple(replace(member, pose=ObjectPose(
        members[member.id].position_m,
        _rotation(members[member.id].quaternion_xyzw)))
        for member in objects)


def _rotation(quaternion):
    x, y, z, w = quaternion
    return ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
             2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
             2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w),
             1 - 2 * (x * x + y * y)))
