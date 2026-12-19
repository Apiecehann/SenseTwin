"""Freeze the capture geometry used by detached point evaluation."""

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import NamedTuple

from .automatic_contact_capture_geometry import geometry_policy
from .automatic_contact_model import AutomaticContactPolicy
from .automatic_contact_registry import ContactIdentityRegistry


class BodyPose(NamedTuple):
    world: int
    body_id: int
    position_world_m: tuple
    quaternion_world_xyzw: tuple


@dataclass(frozen=True, slots=True)
class PointContext:
    world: int
    registry: ContactIdentityRegistry
    policy: AutomaticContactPolicy
    shape_body: MappingProxyType
    shape_world: MappingProxyType
    body_world: MappingProxyType
    contact_body_poses: tuple[BodyPose, ...]
    event_body_poses: tuple[BodyPose, ...]


def _freeze(values):
    return MappingProxyType(dict(values))


def _registry(registry):
    transforms = {name: replace(
        transform, position_m=tuple(transform.position_m),
        quaternion_world_xyzw=tuple(transform.quaternion_world_xyzw))
        for name, transform in registry.body_to_member.items()}
    return replace(
        registry, shape_members=_freeze(registry.shape_members),
        body_members=_freeze(registry.body_members),
        body_to_member=_freeze(transforms),
        external_radii_m=_freeze(registry.external_radii_m))


def _policy(policy):
    frame = policy.group_frame
    if frame is None:
        return policy
    rotation = frame.world_to_group_rotation
    if rotation is not None:
        rotation = tuple(map(tuple, rotation))
    frozen = replace(frame, origin_world_m=tuple(frame.origin_world_m),
                     world_to_group_rotation=rotation)
    return replace(policy, group_frame=frozen)


def _poses(poses, worlds):
    return tuple(BodyPose(
        getattr(p, "world", worlds.get(p.body_id)), p.body_id,
        tuple(p.position_world_m), tuple(p.quaternion_world_xyzw))
        for p in poses)


def _context(batch, world, registry, policy):
    return PointContext(
        world, registry, policy, _freeze(batch.shape_body),
        _freeze(batch.shape_world), _freeze(batch.body_world),
        _poses(batch.contact_body_poses, batch.body_world),
        _poses(batch.event_body_poses, batch.body_world))


def with_context(bindings, batches, registry, policy, ports, world=0):
    """Share the resolved window policy and registry across increments."""
    if not bindings:
        return ()
    effective = _policy(geometry_policy(policy, ports.authored))
    frozen = _registry(registry)
    return tuple(replace(binding, context=_context(
        batch, world, frozen, effective))
        for binding, batch in zip(bindings, batches, strict=True))
