"""Map and aggregate current shape-pair summaries onto bilateral ports."""
from dataclasses import dataclass, replace
import math

from .automatic_contact_friction_sources import (
    continuous_friction_sources, split_friction_rows,
)
from .automatic_contact_geometry import dot, member_frame, scale, unit
from .automatic_contact_mapping import (
    _matches, _select_match, _series_radius, placed_ports)
from .automatic_contact_ports import authored_ports
from .automatic_contact_summary_evidence import (
    merge_occupancy, representative_duration, summary_occupancy,
)
from .newton_contact import GroupFrame

@dataclass(frozen=True)
class MappedPairSummary:
    """One control interval aggregated by canonical acoustic port pair."""

    key: tuple[str, str, str, None]
    source_id: str
    world: int
    shape_pairs: tuple[tuple[int, int], ...]
    port_a: str
    port_b: str
    member_a: str
    member_b: str
    start_s: float
    end_s: float
    first_contact_s: float
    occupied_duration_s: float
    normal_impulse_ns: float
    tangential_impulse_ns: tuple[float, float, float]
    friction_work_j: float
    slip_distance_m: float
    closing_speed_m_s: float
    position_world_m: tuple[float, float, float]
    normal_world: tuple[float, float, float]
    normal: tuple[float, float, float]
    first_offset: int
    last_offset: int
    substep_count: int
    occupancy: object
    impact_impulse_ns: float
    representative_duration_s: float
    material_a: str
    material_b: str
    member_a_poses_xyzw: tuple[float, ...]
    member_b_poses_xyzw: tuple[float, ...]
    compatibility_markers: tuple[str, ...]
    mass_a: float = 0.0
    mass_b: float = 0.0
    static_a: bool = False
    static_b: bool = False
@dataclass(frozen=True)
class SummaryMapping:
    rows: tuple[MappedPairSummary, ...]
    unresolved_shapes: tuple[int, ...]
    ignored_contacts: tuple[tuple[int, int], ...]
    unsupported_contacts: tuple[str, ...]
def map_summary_batch(batch, objects, registry, policy, ports=None,
                      sticky=None, port_context=None):
    """Map every occupied summary without requiring raw manifold rows."""
    ports = (port_context.authored if port_context is not None else
             authored_ports(objects, policy)) if ports is None else ports
    summaries = tuple(sorted(_summaries(batch), key=lambda summary: (
        summary.world, min(summary.shape0, summary.shape1),
        max(summary.shape0, summary.shape1))))
    members = _members(summaries, registry)
    placed = _placed(batch, registry, policy, ports, members, port_context)
    rows, unresolved, ignored, unsupported = [], [], [], []
    for summary in summaries:
        _map_or_diagnose(summary, placed, registry, policy, batch, rows,
                         unresolved, ignored, unsupported, objects)
    return SummaryMapping(
        _aggregate(rows), tuple(sorted(set(unresolved))),
        tuple(sorted(set(ignored))), tuple(sorted(set(unsupported))))
def _map_or_diagnose(summary, placed, registry, policy, batch, rows,
                     unresolved, ignored, unsupported, objects):
    mapped = _map_one(summary, placed, registry, policy, batch)
    if mapped is None:
        _diagnose(summary, registry, unresolved, ignored, unsupported)
        return
    a = next(item for item in objects if item.id == mapped.member_a)
    b = next(item for item in objects if item.id == mapped.member_b)
    rows.append(replace(mapped, mass_a=a.mass_kg, mass_b=b.mass_kg,
                        static_a=a.is_static, static_b=b.is_static))

def _summaries(batch):
    return tuple(item for item in getattr(batch, "pair_summaries", ())
                 if item.world == getattr(batch, "world", item.world))

def _members(summaries, registry):
    return frozenset(registry.shape_members[shape] for item in summaries
                     for shape in (item.shape0, item.shape1)
                     if shape in registry.shape_members)

def _placed(batch, registry, policy, ports, members, port_context):
    return ports if not members else placed_ports(
        ports, batch, registry, policy.group_frame or GroupFrame(),
        members=members, port_context=port_context)

def _map_one(summary, ports, registry, policy, batch):
    shapes = tuple(sorted((summary.shape0, summary.shape1)))
    first, second = (registry.shape_members.get(shape) for shape in shapes)
    if first is None or second is None or first == second:
        return None
    frame = policy.group_frame or GroupFrame()
    midpoint = frame.point(summary.first_midpoint_world_m)
    normal = unit(frame.vector(summary.first_normal_a_to_b))
    firsts = tuple(port for port in ports if port.member_id == first)
    seconds = tuple(port for port in ports if port.member_id == second)
    matches = _matches(firsts, seconds, midpoint, normal, policy)
    match = _select_match(matches, midpoint, "support-port pairs")
    return _record(summary, shapes, match, batch, first, registry, policy)
def _record(summary, shapes, match, batch, first, registry, policy):
    a, b = sorted(match, key=lambda port: port.name)
    dt = batch.duration_s / summary.substep_count
    start = batch.time_s - batch.duration_s
    first_s = start + summary.first_occupied_substep * dt
    sign = 1.0 if a.member_id == first else -1.0
    normal_world = unit(summary.first_normal_a_to_b)
    tangent = tuple(-sign * value for value in summary.tangential_impulse_ns)
    occupancy = summary_occupancy(summary, batch.duration_s)
    impulse = summary.first_contact_normal_impulse_ns
    impact = summary.normal_impulse_ns if impulse is None else impulse
    members = tuple(sorted((a.member_id, b.member_id)))
    return MappedPairSummary(
        ("hold", a.name, b.name, None), f"automatic:{members[0]}:{members[1]}",
        summary.world, (shapes,), a.name, b.name, a.member_id, b.member_id,
        start, batch.time_s, first_s, occupancy.duration_s,
        float(summary.normal_impulse_ns), tangent,
        float(summary.friction_work_j), float(summary.slip_distance_m),
        float(summary.first_closing_speed_m_s),
        tuple(summary.first_midpoint_world_m), normal_world,
        scale(normal_world, sign), summary.first_occupied_substep,
        summary.last_occupied_substep, summary.substep_count, occupancy,
        impact, representative_duration(occupancy), "", "",
        _member_pose(batch, registry, a.member_id, policy),
        _member_pose(batch, registry, b.member_id, policy),
        summary.compatibility_markers)
def _member_pose(batch, reg, member, policy):
    bodies = {b for b, n in reg.body_members.items() if n == member}
    poses = tuple(pose for pose in batch.event_body_poses
                  if pose.body_id in bodies)
    if len(poses) != 1:
        raise ValueError(f"member {member} needs one event-time body pose")
    frame = policy.group_frame or GroupFrame()
    origin, rotation = member_frame(
        poses[0], reg.body_to_member[member], frame)
    return tuple(origin) + tuple(rotation)
def _diagnose(summary, registry, unresolved, ignored, unsupported):
    shapes = tuple(sorted((summary.shape0, summary.shape1)))
    if any(shape in registry.ignored_shapes for shape in shapes):
        ignored.append(shapes)
    elif any(shape not in registry.shape_members
             and shape not in registry.external_shapes for shape in shapes):
        unresolved.append(next(shape for shape in shapes
                               if shape not in registry.shape_members
                               and shape not in registry.external_shapes))
    else:
        unsupported.append(f"bilateral friction unavailable: {shapes}")
def _aggregate(rows):
    _reject_member_port_conflicts(rows)
    found = {}
    for row in rows:
        previous = found.get(row.key)
        found[row.key] = row if previous is None else _merge(previous, row)
    return tuple(found[key] for key in sorted(found))

def _reject_member_port_conflicts(rows):
    found = {}
    for row in rows:
        pair = tuple(sorted((row.member_a, row.member_b)))
        ports = tuple(sorted((row.port_a, row.port_b)))
        previous = found.setdefault(pair, ports)
        if previous != ports:
            raise ValueError(
                f"member pair {pair} maps to multiple canonical port pairs: "
                f"{previous}, {ports}")
def _merge(first, second):
    if dot(first.normal, second.normal) < 1.0 - 1.0e-6:
        raise ValueError("summary normals disagree for one canonical contact")
    occupancy = merge_occupancy(first.occupancy, second.occupancy)
    representative, other = _representative(first, second)
    return replace(
        first, shape_pairs=tuple(sorted(set(
            first.shape_pairs + second.shape_pairs))),
        first_contact_s=representative.first_contact_s,
        occupied_duration_s=occupancy.duration_s,
        normal_impulse_ns=first.normal_impulse_ns + second.normal_impulse_ns,
        tangential_impulse_ns=tuple(a + b for a, b in zip(
            first.tangential_impulse_ns, second.tangential_impulse_ns)),
        friction_work_j=first.friction_work_j + second.friction_work_j,
        slip_distance_m=first.slip_distance_m + second.slip_distance_m,
        closing_speed_m_s=representative.closing_speed_m_s,
        position_world_m=representative.position_world_m,
        normal_world=representative.normal_world, normal=representative.normal,
        member_a_poses_xyzw=representative.member_a_poses_xyzw,
        member_b_poses_xyzw=representative.member_b_poses_xyzw,
        first_offset=representative.first_offset,
        last_offset=max(first.last_offset, second.last_offset),
        occupancy=occupancy, impact_impulse_ns=_impact(representative, other),
        representative_duration_s=_representative_duration(
            representative, occupancy, other),
        compatibility_markers=tuple(sorted(set(
            first.compatibility_markers + second.compatibility_markers))))

def _representative(first, second):
    if first.first_contact_s < second.first_contact_s:
        return first, second
    if second.first_contact_s < first.first_contact_s:
        return second, first
    _same_geometry(first, second)
    return first, second

def _same_geometry(first, second):
    position = math.dist(first.position_world_m, second.position_world_m)<=1e-9
    normal = dot(first.normal, second.normal) >= 1.0 - 1.0e-6
    poses = (first.member_a_poses_xyzw == second.member_a_poses_xyzw
             and first.member_b_poses_xyzw == second.member_b_poses_xyzw)
    if not (position and normal and poses):
        raise ValueError("earliest summary substeps have conflicting geometry")

def _impact(first, other):
    if first.first_contact_s != other.first_contact_s:
        return first.impact_impulse_ns
    return first.impact_impulse_ns + other.impact_impulse_ns

def _representative_duration(first, occupancy, other):
    if first.first_contact_s != other.first_contact_s:
        return first.representative_duration_s
    return representative_duration(occupancy)

def material_hints(objects, port_a, port_b):
    """Read the declared element material for each canonical port."""
    return (_material(objects, port_a), _material(objects, port_b))

def _material(objects, reference):
    member_id, _, ref = reference.partition(".")
    member = next(item for item in objects if item.id == member_id)
    element_id, _, port_id = ref.rpartition(".")
    element = next(item for item in member.spec.elements
                   if item.id == element_id)
    if not any(port.id == port_id for port in element.ports):
        raise ValueError(f"Unknown support port {reference!r}")
    material = getattr(element, "material", None)
    if not isinstance(material, str) or not material.strip():
        raise ValueError(f"port {reference!r} has no acoustic material")
    return material

def merge_automatic_contact_events(existing, generated, sustained,
                                   diagnostics=None):
    """Replace measured matches and suppress only unique sustained jitter."""
    diagnostics = {} if diagnostics is None else diagnostics
    outcomes = {"keep": [], "replace": [], "suppress": [], "ambiguous": []}
    for event in existing:
        outcomes[_event_action(event, generated, sustained)].append(event)
    diagnostics.update(
        replaced_events=outcomes["replace"],
        suppressed_events=outcomes["suppress"],
        ambiguous_events=outcomes["ambiguous"])
    return tuple(sorted((*outcomes["keep"], *outcomes["ambiguous"],
                         *generated), key=lambda event: event.time_s))

def _event_action(event, generated, sustained):
    action = _unique_action(_generated_matches(event, generated), "replace")
    if action != "keep":
        return action
    return _unique_action(_sustained_matches(event, sustained), "suppress")

def _unique_action(matches, unique):
    return (unique if len(matches) == 1 else
            "ambiguous" if len(matches) > 1 else "keep")

def _generated_matches(event, generated):
    pair = _event_pair(event)
    if pair is None:
        return ()
    return tuple(item for item in generated
                 if tuple(sorted((item.contact.port_a,
                                  item.contact.port_b))) == pair
                 and abs(item.time_s - event.time_s) <= (
                     item.contact.duration_s or 1.0e-9) + 1.0e-12)

def _sustained_matches(event, sustained):
    pair = _event_pair(event)
    if pair is None:
        return ()
    return tuple(item for item in sustained
                 if (item.port_a, item.port_b) == pair
                 and item.start_s - 1.0e-12 <= event.time_s
                 <= item.end_s + 1.0e-12)

def _event_pair(event):
    contact = event.contact
    if contact is None or not contact.port_a or not contact.port_b:
        return None
    return tuple(sorted((contact.port_a, contact.port_b)))
