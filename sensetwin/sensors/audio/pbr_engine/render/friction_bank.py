"""Route one bilateral source through frozen groups into modal bank drives."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..physics.graph.traction import (
    assembly_traction_frame, assembly_traction_map, channel_frame,
)
from ..physics.graph.spec import split_port_ref
from ..physics.group.traction_routing import route_traction_pair
from ..physics.listener import AssemblyRadiationSource
from ..physics.posed_radiation import PosedRadiationSource
from .friction_geometry import (
    component_pose_tracks, contact_position, frozen_traction_force,
)
from .friction_motion import angular_sources
from .friction_owners import source_world
from .friction_source_plan import FrictionRenderError, source_plan
from .friction_windows import prepare_bank_window


@dataclass(frozen=True)
class FrictionBankPlan:
    """One group bank and the source's signed generalized force track."""
    group: str
    bank: object
    drive: np.ndarray
    start: int = 0
    members: tuple[str, ...] = ()
    identity: object = None
    world: int = 0


@dataclass(frozen=True)
class FrictionSourcePlan:
    """One independent source's coherent banks, direct position and power."""
    source: object
    banks: tuple[FrictionBankPlan, ...]
    position: np.ndarray
    power_w: np.ndarray
    start: int
    owner: str
    scale: float = 1.0
    generated: tuple = ()
    prescribed: bool = False
    mechanism: str = "traction"


def prepare_bank_source(obs, source, plans, component_cache, build_cache,
                        start):
    """Compile and route one active source without renderer/listener state."""
    plan = source_plan(obs, source, plans, component_cache=build_cache)
    routes = _routes(plan, source)
    world = source_world(obs, source)
    def component(channel, power):
        banks = tuple(
            replace(_bank_plan(plan, channel, route, members,
                               component_cache, start), world=world)
            for route, members in routes)
        return FrictionSourcePlan(
            channel, banks, contact_position(channel), power, start,
            f"{source.member_a}|{source.member_b}")

    textures = tuple(
        replace(component(row, power), mechanism=kind)
        for row, power, kind in angular_sources(plan, source))
    return replace(component(source, source.power_w),
                   generated=textures, prescribed=True)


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
    """Express body-frame modal rows in the force's group/world axes."""
    mapping = assembly_traction_map(compiled, reference)
    element_id, port_id = split_port_ref(reference)
    element = next(item for item in compiled.spec.elements
                   if item.id == element_id)
    port = next(item for item in element.ports if item.id == port_id)
    if port.group_normal is None and port.group_direction is None:
        return mapping
    body = assembly_traction_frame(compiled, reference)
    group = channel_frame(
        port.group_normal or port.normal,
        port.group_direction or port.direction)
    return mapping @ (group @ body.T)


def _bank_plan(plan, source, route, members, cache, start) -> FrictionBankPlan:
    item = next(item for item in plan.groups if item.group.id == route.group)
    bank = _posed_bank(item.compiled, source, len(source.power_w), cache)
    forces = tuple(frozen_traction_force(source, member) for member in members)
    drive = np.sum([sign * rows @ force.T
                    for sign, rows, force in zip(
                        route.signs, route.rows, forces)], axis=0)
    drive = drive / bank.mass_kg[:, None]
    drive = _prepared_drive(bank, drive, start, start + len(source.power_w))
    members = tuple(sorted(member.id for member in item.group.members))
    return FrictionBankPlan(route.group, bank, np.ascontiguousarray(drive),
                            start=start, members=members,
                            identity=item.compiled.bank)


def _prepared_drive(bank, drive, start: int, n_samples: int):
    window = prepare_bank_window(bank, drive, start, n_samples)
    if window is None:
        return drive
    local = window.drive(drive)
    return np.pad(local, ((0, 0), (window.start - start, 0)))


def _posed_bank(compiled, source, n_samples: int, cache):
    base = compiled.radiation_source
    if not isinstance(base, AssemblyRadiationSource):
        raise FrictionRenderError(
            "Friction rendering requires assembled pose-aware radiation"
        )
    poses = component_pose_tracks(source, compiled, n_samples)
    return replace(compiled.bank, radiation_source=PosedRadiationSource(
        base, poses, cache))
