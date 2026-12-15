"""Select and compile the frozen graph for one friction source."""
from __future__ import annotations

from dataclasses import replace

from ..physics.group.external import active_supports
from ..physics.group.plan import compile_group_plan
from .friction_contact import hold_active, source_tangential_contact
from .friction_plan import connected_objects

_SPAN_TOLERANCE_S = 1.0e-9


class FrictionRenderError(ValueError):
    """A friction observation lacks an explicit bilateral render contract."""


def source_plan(obs, source, plans, component_cache=None):
    """Select an authored interval or compile this pair's connected scope."""
    if authored_pair_plan(obs, source):
        return standalone_plan(obs, source, component_cache=component_cache)
    matching = matching_plans(plans, source)
    if matching:
        return matching[0]
    reject_partial_span(plans, source)
    return standalone_plan(obs, source, component_cache=component_cache)


def matching_plans(plans, source) -> tuple:
    matching = tuple(plan for start, end, plan in plans
                     if start <= source.start_s + _SPAN_TOLERANCE_S
                     and source.end_s <= end + _SPAN_TOLERANCE_S)
    if len(matching) > 1:
        raise FrictionRenderError(
            f"Friction segment {source.segment_id!r} spans ambiguous groups"
        )
    return matching


def authored_pair_plan(obs, source) -> bool:
    return (obs.group_auto_measured
            and getattr(source, "member_a_poses_xyzw", None) is not None)


def reject_partial_span(plans, source) -> None:
    overlaps = any(start < source.end_s and source.start_s < end
                   for start, end, _ in plans)
    if overlaps:
        raise FrictionRenderError(
            f"Friction segment {source.segment_id!r} crosses a group boundary"
        )


def standalone_plan(obs, source, component_cache=None):
    if has_pair_poses(obs):
        from .friction_plan import standalone_friction_plan
        objects = objects_at(obs, source.start_s, source)
        return standalone_friction_plan(
            obs, source, objects, component_cache=component_cache)
    holds = tuple(hold for hold in obs.group_holds
                  if hold_active(hold, source.start_s))
    objects = objects_at(obs, source.start_s, source)
    objects, holds, members = connected_objects(
        objects, holds, (source.member_a, source.member_b))
    supports = active_supports(
        _port_records(obs.group_supports, members), source.start_s,
        source.end_s)
    return compile_group_plan(
        objects, holds, loads=_port_records(obs.group_loads, members),
        friction=obs.contact_mu,
        preloads=_pair_records(obs.group_preloads, members), supports=supports,
        support_preloads=_port_records(obs.group_support_preloads, members),
        auto_measured=obs.group_auto_measured,
        validate_geometry=not obs.group_auto_measured,
        tangential_contact=source_tangential_contact(obs, source),
        component_cache=component_cache,
    )


def _port_records(records, members):
    return tuple(item for item in records
                 if item.port.partition(".")[0] in members)


def _pair_records(records, members):
    return tuple(
        item for item in records
        if item.port_a.partition(".")[0] in members
        and item.port_b.partition(".")[0] in members
    )


def objects_at(obs, time_s: float, source=None) -> tuple:
    if has_pair_poses(obs):
        return objects_from_source(obs, source or time_s)
    return (obs.group_objects if not obs.group_auto_measured
            else frame_objects(obs, time_s))


def frame_objects(obs, time_s: float) -> tuple:
    matching = tuple(frame.objects for frame in obs.group_object_frames
                     if abs(frame.time_s - time_s) <= _SPAN_TOLERANCE_S)
    if len(matching) != 1:
        raise FrictionRenderError(
            "Automatic friction needs exactly one group frame at its segment"
        )
    return matching[0]


def has_pair_poses(obs) -> bool:
    return any(getattr(item, "member_a_poses_xyzw", None) is not None
               for item in obs.friction_sources)


def objects_from_source(obs, source) -> tuple:
    from scipy.spatial.transform import Rotation
    from ..physics.group.model import ObjectPose
    poses = {"member_a": source.member_a_poses_xyzw[0],
             "member_b": source.member_b_poses_xyzw[0]}
    return tuple(object_at_pose(member, poses, Rotation, ObjectPose)
                 for member in obs.group_objects)


def object_at_pose(member, poses, rotation_type, pose_type):
    values = poses.get(member.id)
    if values is None:
        return member
    matrix = rotation_type.from_quat(values[3:]).as_matrix()
    return replace(member, pose=pose_type(
        tuple(values[:3]), tuple(tuple(row) for row in matrix)))
