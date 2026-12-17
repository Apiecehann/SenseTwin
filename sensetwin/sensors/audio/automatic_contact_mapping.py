"""Explicit identity, port mapping and per-capture wrench aggregation."""
from __future__ import annotations
from dataclasses import dataclass, replace
import math
from .automatic_contact_geometry import (
    Port, add, dot, member_frame, rotate, scale, sub, unit,
)
from .automatic_contact_matching import (
    _compatible_distance, _compatible_ports, _index_ports, _match_count,
    _match_limits, _matches, _nearest_match, _nearest_scored, _scored_matches,
    _second_candidates, _select_match,
)
from .automatic_contact_model import Point
from .automatic_contact_motion import contact_speeds, member_velocities
from .automatic_contact_ports import authored_ports, pose_source
from .automatic_contact_runtime_motion import state_contact_speeds
from .automatic_contact_registry import ContactIdentityRegistry
from .automatic_contact_roles import contact_roles
from .automatic_contact_summary_evidence import (
    merge_occupancy, unloaded_summary,
)
from .newton_contact import GroupFrame
_TOLERANCE = 1.0e-6

@dataclass(frozen=True)
class ContactEvidence:
    """One canonical contact's group-frame instantaneous wrench."""
    key: tuple[str, str, str, int | None]
    port_a: Port
    port_b: Port | None
    position: Point
    normal: Point
    force: Point
    torque: Point
    radius: float
    external_shape: int | None
    speed_m_s: float = 0.0
    normal_impulse_ns: float | None = None
    absence_s: float = 0.0
    source: str = "newton_control_step"
    occupancy: object | None = None

@dataclass(frozen=True)
class CaptureEvidence:
    """All mapped evidence and member velocities in one control capture."""
    batch: object
    contacts: tuple[ContactEvidence, ...]
    member_positions: dict[str, Point]
    velocities: dict[str, Point]
    unresolved_shapes: tuple[int, ...] = ()
    ignored_contacts: tuple[tuple[int, int], ...] = ()
    unsupported_contacts: tuple[str, ...] = ()
    @property
    def complete(self) -> bool:
        return not (self.unresolved_shapes or self.unsupported_contacts)
def capture_evidence(batch, registry, ports, policy, previous=None,
                     port_context=None):
    """Map and aggregate every manifold point before lifecycle thresholds."""
    frame = _frame(policy)
    members = participating_members(batch, registry)
    positions = member_positions(batch, registry, frame, members)
    if members:
        ports = placed_ports(ports, batch, registry, frame, members=members,
                             port_context=port_context)
    unresolved, ignored, unsupported = contact_roles(batch, registry)
    ignored = tuple(sorted(set(ignored) | set(_unloaded_pairs(batch))))
    before, dt = _previous_state(previous, batch)
    velocities = member_velocities(positions, before, dt)
    found = _map_samples(batch, registry, ports, frame, policy)
    contacts = contact_speeds(found, previous, dt)
    contacts = state_contact_speeds(contacts, batch, frame, positions)
    return CaptureEvidence(batch, contacts, positions, velocities,
                            unresolved, ignored, unsupported)


def _previous_state(previous, batch):
    if previous is None:
        return {}, 0.0
    return previous.member_positions, batch.time_s - previous.batch.time_s
def participating_members(batch, registry):
    return frozenset(member for sample in batch.contacts
                     for member in _participants(sample, registry))
def _participants(sample, registry):
    first = registry.shape_members.get(sample.shape0)
    second = registry.shape_members.get(sample.shape1)
    if _skip_contact(sample, registry, first, second):
        return ()
    return tuple(set((first, second)) & registry.body_to_member.keys())
def _map_samples(batch, registry, ports, frame, policy):
    found = {}
    ports_by_member = _index_ports(ports)
    limits = _match_limits(policy)
    for sample in batch.contacts:
        evidence = _sample_evidence(
            sample, registry, ports_by_member, limits, frame, policy)
        if evidence is not None:
            _accumulate(found, evidence)
    return found
def _sample_evidence(sample, registry, ports, limits, frame, policy):
    first = registry.shape_members.get(sample.shape0)
    second = registry.shape_members.get(sample.shape1)
    if _skip_contact(sample, registry, first, second):
        return None
    midpoint = frame.point(sample.midpoint_world_m)
    normal = unit(frame.vector(sample.normal_a_to_b))
    force0 = frame.vector(sample.force_on_body0_world_n)
    return _member_contact(sample, first, second, midpoint, normal, force0,
                           registry, ports, limits, frame, policy)
def _skip_contact(sample, registry, first, second):
    if _zero_force(sample):
        return True
    if not _has_member(registry, first, second):
        return True
    return _blocked_contact(sample, registry, first, second)
def _zero_force(sample):
    if any(sample.force_on_body0_world_n):
        return False
    if not getattr(sample, "pair_summary", False):
        return True
    return _zero_summary_excitation(sample)
def _zero_summary_excitation(sample):
    return unloaded_summary(sample)
def _unloaded_pairs(batch):
    return tuple(sorted((min(row.shape0, row.shape1),
                         max(row.shape0, row.shape1))
                        for row in getattr(batch, "pair_summaries", ())
                        if unloaded_summary(row)))
def _blocked_contact(sample, registry, first, second):
    if _unresolved_endpoint(sample, registry, first, second): return True
    if first is not None and first == second: return True
    return any(shape in registry.ignored_shapes
               for shape in (sample.shape0, sample.shape1))
def _has_member(registry, first, second):
    return (first in registry.body_to_member
            or second in registry.body_to_member)
def _unresolved_endpoint(sample, registry, first, second):
    external = registry.external_shapes
    if first is None and sample.shape0 not in external: return True
    return second is None and sample.shape1 not in external
def _member_contact(sample, first, second, midpoint, normal, force0,
                    registry, ports, limits, frame, policy):
    if first in registry.body_to_member and second in registry.body_to_member:
        return _hold(sample, first, second, midpoint, normal, force0,
                     registry, ports, limits, frame, policy)
    member = first if first in registry.body_to_member else second
    return _support(sample, member, midpoint, normal, force0,
                    registry, ports, limits, policy)
def _hold(sample, first, second, midpoint, normal, force0, registry, ports,
          limits, frame, policy):
    pair = _nearest_match(
        ports.get(first, ()), ports.get(second, ()), midpoint, normal,
        limits, "support-port pairs")
    a, b = sorted(pair, key=lambda port: port.name)
    factor = -1.0 if registry.body_members.get(
        sample.body0) != b.member_id else 1.0
    return _oriented(sample, a, b, None, midpoint, normal, force0, frame,
                     factor, _series_radius(a.radius, b.radius))
def _support(sample, member, midpoint, normal, force, registry, ports, limits,
             policy):
    port = _nearest_match(
        ports.get(member, ()), (), midpoint, normal, limits, "acoustic ports",
        owner="support")[0]
    factor = _endpoint_factor(sample, registry, member)
    shape = _external_shape(sample, registry)
    radius = _series_radius(port.radius, registry.external_radii_m[shape])
    return _oriented(sample, port, None, shape, midpoint, normal, force,
                     _frame(policy), factor, radius)
def _series_radius(first, second):
    if first is None: return _positive_radius(second)
    if second is None: return _positive_radius(first)
    return 1.0 / (1.0 / _positive_radius(first)
                  + 1.0 / _positive_radius(second))
def _positive_radius(radius):
    if radius is None or radius <= 0:
        raise ValueError("series contact radius needs positive curvature")
    return radius
def _endpoint_factor(sample, registry, member):
    return 1.0 if registry.body_members.get(sample.body0) == member else -1.0
def _external_shape(sample, registry):
    return (sample.shape0 if sample.shape0 in registry.external_shapes
            else sample.shape1)
def _oriented(sample, a, b, external, midpoint, normal, force0, frame, factor,
               radius):
    force = scale(force0, factor)
    is_summary = getattr(sample, "pair_summary", False)
    impulse, occupied, absence, source = _sample_measures(
        sample, is_summary)
    _compressive(force0, normal)
    torque0 = frame.vector(sample.torque_on_body0_contact_nm)
    direction = _direction(force, b.normal if b is not None else a.normal)
    key = _contact_key(a, b, external)
    position = a.position if b is None else b.position
    torque = _port_torque(midpoint, position, force, torque0, factor, frame)
    return ContactEvidence(
        key, a, b, position, direction, force, torque, radius, external,
        normal_impulse_ns=impulse, absence_s=absence, source=source,
        occupancy=occupied)


def _port_torque(midpoint, position, force, torque0, factor, frame):
    """Shift the measured contact-point couple onto the acoustic port."""
    lever = sub(midpoint, position)
    return add(scale(torque0, factor), frame.vector(_cross(lever, force)))


def _cross(first, second):
    return (first[1] * second[2] - first[2] * second[1],
            first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0])


def _sample_measures(sample, is_summary):
    if not is_summary:
        return None, None, 0.0, "newton_control_step"
    return (sample.normal_impulse_ns, sample.occupancy, sample.absence_s,
            sample.source)
def _contact_key(a, b, external):
    if b is None:
        return "support", a.name, "", external
    return "hold", a.name, b.name, external
def _compressive(force, normal):
    tolerance = _TOLERANCE * math.sqrt(dot(force, force))
    if dot(force, normal) > tolerance:
        raise ValueError("Newton reaction is tensile on body0")
def _direction(force, normal):
    direction = unit(normal)
    if dot(force, direction) < 0:
        direction = scale(direction, -1)
    tolerance = _TOLERANCE * math.sqrt(dot(force, force))
    if dot(force, direction) < -tolerance:
        raise ValueError("force is not compressive on the acoustic member")
    return direction
def _accumulate(found, evidence):
    previous = found.get(evidence.key)
    if previous is None:
        found[evidence.key] = evidence
        return
    if dot(previous.normal, evidence.normal) < 1 - _TOLERANCE:
        raise ValueError("manifold normals disagree for one canonical contact")
    found[evidence.key] = replace(
        previous, force=add(previous.force, evidence.force),
        torque=add(previous.torque, evidence.torque),
        normal_impulse_ns=_summary_impulse(previous, evidence),
        absence_s=_summary_absence(previous, evidence),
        occupancy=_summary_occupancy(previous, evidence))
def _summary_impulse(first, second):
    if first.normal_impulse_ns is None:
        return None
    return first.normal_impulse_ns + second.normal_impulse_ns
def _summary_absence(first, second):
    if first.occupancy is None or second.occupancy is None:
        return 0.0
    return merge_occupancy(first.occupancy, second.occupancy).absence_s
def _summary_occupancy(first, second):
    if first.occupancy is None or second.occupancy is None:
        return None
    return merge_occupancy(first.occupancy, second.occupancy)
def placed_ports(ports, batch, registry, frame, poses=None, *, members=None,
                 port_context=None):
    if (port_context is not None and ports is port_context.authored):
        return port_context.placed(batch, registry, frame, poses,
                                   members=members)
    return _placed_ports(ports, batch, registry, frame, poses, members)


def _placed_ports(ports, batch, registry, frame, poses, members):
    frames = _member_frames(batch, registry, frame, poses, members)
    placed = []
    for port in ports:
        if not _included(port.member_id, members):
            continue
        origin, rotation = _port_frame(port, frames)
        local = rotate(rotation, port.local_position)
        position = add(origin, frame.vector(local))
        normal = unit(frame.vector(rotate(rotation, port.local_normal)))
        placed.append(replace(port, position=position, normal=normal))
    return tuple(placed)
def _included(member, members):
    return members is None or member in members
def _port_frame(port, frames):
    if port.member_id not in frames:
        raise ValueError(
            f"member {port.member_id} has no contact body pose")
    return frames[port.member_id]
def _member_frames(batch, registry, frame, poses=None, members=None):
    frames = {}
    for pose in _pose_source(batch, poses):
        member = registry.body_members.get(pose.body_id)
        if not _frame_member(member, members):
            continue
        _unique_member(member, frames)
        frames[member] = member_frame(
            pose, registry.body_to_member[member], frame)
    return frames
def _frame_member(member, members):
    return member not in (None, -1) and _included(member, members)
def _pose_source(batch, poses):
    return pose_source(batch, poses)
def _unique_member(member, frames):
    if member in frames:
        raise ValueError(f"member {member} has multiple body poses")
def member_positions(batch, registry, frame, members=None):
    frames = _member_frames(batch, registry, frame, members=members)
    return {member: value[0] for member, value in frames.items()}
def _frame(policy):
    return policy.group_frame or GroupFrame()
