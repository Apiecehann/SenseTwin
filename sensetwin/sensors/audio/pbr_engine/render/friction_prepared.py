"""Compile bilateral friction sources into reusable modal drive plans."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..core.friction_tracks import resample_friction_source
from ..physics.graph.traction import (
    assembly_traction_frame, assembly_traction_map, channel_frame,
    rotate_traction_map,
)
from ..physics.graph.spec import split_port_ref
from ..physics.group.external import active_supports
from ..physics.group.plan import compile_group_plan
from ..physics.group.traction_routing import route_traction_pair
from ..physics.listener import AssemblyRadiationSource
from ..physics.posed_radiation import PosedRadiationSource
from .friction_geometry import (
    component_pose_tracks, contact_position, frozen_traction_force,
)
from .friction_contact import hold_active, source_tangential_contact
from .prepared import readonly, readonly_bank

_NATIVE_TRACKS = "sdt_pbr_render_principled_bank_from_tracks"
_SPAN_TOLERANCE_S = 1.0e-9


class FrictionRenderError(ValueError):
    """A friction observation lacks an explicit bilateral render contract."""


@dataclass(frozen=True)
class FrictionBankPlan:
    """One group bank and the source's signed generalized force track."""
    group: str
    bank: object
    drive: np.ndarray


@dataclass(frozen=True)
class FrictionSourcePlan:
    """One independent source's coherent banks, direct position and power."""
    source: object
    banks: tuple[FrictionBankPlan, ...]
    position: np.ndarray
    power_w: np.ndarray


@dataclass(frozen=True)
class PreparedFrictionRender:
    """All source state shared by reference and listener renders."""
    sources: tuple[FrictionSourcePlan, ...]
    n_samples: int
    meta: dict
    impacts: tuple = ()

    def render_raw(self, renderer, direct: bool) -> tuple[np.ndarray, dict]:
        """Render friction and discrete events before one finalization."""
        from .friction import render_prepared_raw
        from .friction_impacts import render_friction_impacts
        audio, meta = render_prepared_raw(renderer, self, direct)
        audio += render_friction_impacts(renderer, self.impacts, self.n_samples)
        return audio, meta

    def render(self, renderer, obs) -> tuple[np.ndarray, dict]:
        """Render and finalize one reference or listener channel."""
        audio, meta = self.render_raw(renderer, self.meta["friction_direct"])
        pcm, budget = renderer._finalize_pressure(audio, obs)
        return pcm, {**meta, **budget}


def prepare_friction_source(renderer, obs, *, direct: bool | None = None,
                            plans=None) -> PreparedFrictionRender:
    """Resample, route and freeze every source once per observation."""
    native = getattr(renderer, "sdt_so", None)
    if not hasattr(native, _NATIVE_TRACKS):
        raise FrictionRenderError(
            f"Friction rendering requires native export {_NATIVE_TRACKS}"
        )
    enabled = _direct_mode(obs, direct)
    available = _plans(obs) if plans is None else tuple(plans)
    prepared = tuple(
        _prepare_source(obs, resample_friction_source(source, obs.n_samples),
                        available)
        for source in obs.friction_sources)
    _freeze(prepared)
    from .friction_impacts import prepare_friction_impacts
    impacts = prepare_friction_impacts(renderer, obs)
    return PreparedFrictionRender(
        prepared, obs.n_samples, _meta(prepared, enabled), impacts)


def _freeze(prepared) -> None:
    for item in prepared:
        readonly(item.position, item.power_w)
        for bank in item.banks:
            readonly(bank.drive)
            readonly_bank(bank.bank)


def _direct_mode(obs, direct) -> bool:
    value = getattr(obs, "friction_direct", False) if direct is None else direct
    if type(value) is not bool:
        raise FrictionRenderError("friction_direct must be boolean")
    return value


def _plans(obs) -> tuple:
    if not obs.group_objects:
        raise FrictionRenderError(
            "friction_sources require group_objects for group_impact"
        )
    if _has_pair_poses(obs):
        return ()
    from .group_timeline import compile_authored_timeline
    timeline = compile_authored_timeline(obs)
    return tuple((item.start_s, item.end_s, item.plan)
                 for item in timeline.intervals)


def _prepare_source(obs, source, plans):
    plan = _source_plan(obs, source, plans)
    routes = _routes(plan, source)
    banks = tuple(_bank_plan(plan, source, route, members)
                  for route, members in routes)
    return FrictionSourcePlan(source, banks, contact_position(source),
                              np.asarray(source.power_w, dtype=np.float64))


def _source_plan(obs, source, plans):
    if _authored_pair_plan(obs, source):
        return _standalone_plan(obs, source)
    matching = _matching_plans(plans, source)
    if matching:
        return matching[0]
    _reject_partial_span(plans, source)
    return _standalone_plan(obs, source)


def _matching_plans(plans, source) -> tuple:
    matching = tuple(plan for start, end, plan in plans
                     if start <= source.start_s + _SPAN_TOLERANCE_S
                     and source.end_s <= end + _SPAN_TOLERANCE_S)
    if len(matching) > 1:
        raise FrictionRenderError(
            f"Friction segment {source.segment_id!r} spans ambiguous groups"
        )
    return matching


def _authored_pair_plan(obs, source) -> bool:
    return (obs.group_auto_measured
            and getattr(source, "member_a_poses_xyzw", None) is not None)


def _reject_partial_span(plans, source) -> None:
    overlaps = any(start < source.end_s and source.start_s < end
                   for start, end, _ in plans)
    if overlaps:
        raise FrictionRenderError(
            f"Friction segment {source.segment_id!r} crosses a group boundary"
        )


def _standalone_plan(obs, source):
    if _has_pair_poses(obs):
        from .friction_plan import standalone_friction_plan
        objects = _objects_at(obs, source.start_s, source)
        return standalone_friction_plan(obs, source, objects)
    holds = tuple(hold for hold in obs.group_holds
                  if hold_active(hold, source.start_s))
    objects = _objects_at(obs, source.start_s, source)
    supports = active_supports(obs.group_supports, source.start_s,
                               source.end_s)
    return compile_group_plan(
        objects, holds, loads=obs.group_loads, friction=obs.contact_mu,
        preloads=obs.group_preloads, supports=supports,
        support_preloads=obs.group_support_preloads,
        auto_measured=obs.group_auto_measured,
        validate_geometry=not obs.group_auto_measured,
        tangential_contact=source_tangential_contact(obs, source),
    )


def _objects_at(obs, time_s: float, source=None) -> tuple:
    if _has_pair_poses(obs):
        return _objects_from_source(obs, source or time_s)
    return (obs.group_objects if not obs.group_auto_measured
            else _frame_objects(obs, time_s))


def _frame_objects(obs, time_s: float) -> tuple:
    matching = tuple(frame.objects for frame in obs.group_object_frames
                     if abs(frame.time_s - time_s) <= _SPAN_TOLERANCE_S)
    if len(matching) != 1:
        raise FrictionRenderError(
            "Automatic friction needs exactly one group frame at its segment"
        )
    return matching[0]


def _has_pair_poses(obs) -> bool:
    return any(getattr(item, "member_a_poses_xyzw", None) is not None
               for item in obs.friction_sources)


def _objects_from_source(obs, source) -> tuple:
    from scipy.spatial.transform import Rotation
    from ..physics.group.model import ObjectPose
    poses = {"member_a": source.member_a_poses_xyzw[0],
             "member_b": source.member_b_poses_xyzw[0]}
    return tuple(_object_at_pose(member, poses, Rotation, ObjectPose)
                 for member in obs.group_objects)


def _object_at_pose(member, poses, rotation_type, pose_type):
    values = poses.get(member.id)
    if values is None:
        return member
    matrix = rotation_type.from_quat(values[3:]).as_matrix()
    return replace(member, pose=pose_type(
        tuple(values[:3]), tuple(tuple(row) for row in matrix)))


def _routes(plan, source) -> tuple:
    group_of = {member.id: item.group.id
                for item in plan.groups for member in item.group.members}
    compiled = {item.group.id: item.compiled for item in plan.groups}
    try:
        modal_a = _group_map(
            compiled[group_of[source.member_a]], source.port_a)
        modal_b = _group_map(
            compiled[group_of[source.member_b]], source.port_b)
    except (KeyError, StopIteration) as error:
        raise FrictionRenderError(
            f"Friction segment {source.segment_id!r} names no compiled group"
        ) from error
    routed = route_traction_pair(group_of[source.member_a], modal_a,
                                 group_of[source.member_b], modal_b)
    if len(routed) == 1:
        return ((routed[0], ("member_a", "member_b")),)
    return ((routed[0], ("member_a",)),
            (routed[1], ("member_b",)))


def _group_map(compiled, reference: str) -> np.ndarray:
    element_id, port_id = split_port_ref(reference)
    port = _port(compiled, element_id, port_id)
    frame = _group_frame(compiled, reference, port)
    return rotate_traction_map(assembly_traction_map(compiled, reference),
                               frame)


def _port(compiled, element_id: str, port_id: str):
    element = next(item for item in compiled.spec.elements
                   if item.id == element_id)
    return next(item for item in element.ports if item.id == port_id)


def _group_frame(compiled, reference: str, port) -> np.ndarray:
    local = assembly_traction_frame(compiled, reference)
    if port.group_normal is None and port.group_direction is None:
        return local
    return channel_frame(port.group_normal or port.normal,
                         port.group_direction or port.direction)


def _bank_plan(plan, source, route, members) -> FrictionBankPlan:
    item = next(item for item in plan.groups if item.group.id == route.group)
    bank = _posed_bank(item.compiled, source, len(source.power_w))
    forces = tuple(frozen_traction_force(source, member) for member in members)
    drive = np.sum([sign * rows @ force.T
                    for sign, rows, force in zip(
                        route.signs, route.rows, forces)], axis=0)
    return FrictionBankPlan(route.group, bank, np.ascontiguousarray(drive))


def _posed_bank(compiled, source, n_samples: int):
    base = compiled.radiation_source
    if not isinstance(base, AssemblyRadiationSource):
        raise FrictionRenderError(
            "Friction rendering requires assembled pose-aware radiation"
        )
    poses = component_pose_tracks(source, compiled, n_samples)
    return replace(compiled.bank,
                   radiation_source=PosedRadiationSource(base, poses))


def _meta(prepared, direct: bool) -> dict:
    groups = {bank.group for item in prepared for bank in item.banks}
    modes = sum(len(bank.bank.frequency_hz)
                for item in prepared for bank in item.banks)
    return {"active": True, "mechanism": "group_impact",
            "friction_sources": len(prepared), "groups": len(groups),
            "modes": int(modes), "friction_direct": direct}
