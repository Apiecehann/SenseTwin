"""Map measured shape-pair summaries onto canonical bilateral ports."""
from dataclasses import dataclass, replace
from .automatic_contact_geometry import dot, member_frame, scale, unit
from .automatic_contact_mapping import _matches, _series_radius, placed_ports
from .automatic_contact_ports import authored_ports
from .newton_contact import GroupFrame
@dataclass(frozen=True)
class MappedPairSummary:
    """One control interval aggregated by canonical acoustic port pair."""
    key: tuple[str, str, str, None]; source_id: str; world: int
    shape_pairs: tuple[tuple[int, int], ...]
    port_a: str; port_b: str; member_a: str; member_b: str
    start_s: float; end_s: float; first_contact_s: float
    occupied_duration_s: float; normal_impulse_ns: float
    tangential_impulse_ns: tuple[float, float, float]
    friction_work_j: float; slip_distance_m: float; closing_speed_m_s: float
    position_world_m: tuple[float, float, float]
    normal_world: tuple[float, float, float]
    normal: tuple[float, float, float]; first_offset: int; last_offset: int
    substep_count: int; longest_absent_substeps: int
    material_a: str; material_b: str
    member_a_poses_xyzw: tuple[float, ...]
    member_b_poses_xyzw: tuple[float, ...]
    mass_a: float = 0.0; mass_b: float = 0.0
    static_a: bool = False; static_b: bool = False
@dataclass(frozen=True)
class SummaryMapping:
    rows: tuple[MappedPairSummary, ...]
    unresolved_shapes: tuple[int, ...]
    ignored_contacts: tuple[tuple[int, int], ...]
    unsupported_contacts: tuple[str, ...]
def map_summary_batch(batch, objects, registry, policy, ports=None,
                      sticky=None):
    """Map every occupied summary without requiring raw manifold rows."""
    ports = authored_ports(objects, policy) if ports is None else ports
    summaries = tuple(sorted(_summaries(batch), key=lambda summary: (
        summary.world, min(summary.shape0, summary.shape1),
        max(summary.shape0, summary.shape1))))
    members = _members(summaries, registry)
    placed = _placed(batch, registry, policy, ports, members)
    rows, unresolved, ignored, unsupported = [], [], [], []
    for summary in summaries:
        _map_or_diagnose(summary, placed, registry, policy, batch, rows,
                         unresolved, ignored, unsupported, sticky, objects)
    return SummaryMapping(
        _aggregate(rows), tuple(sorted(set(unresolved))),
        tuple(sorted(set(ignored))), tuple(sorted(set(unsupported))))
def _map_or_diagnose(summary, placed, registry, policy, batch, rows,
                     unresolved, ignored, unsupported, sticky, objects):
    mapped = _map_one(summary, placed, registry, policy, batch)
    if mapped is None:
        _diagnose(summary, registry, unresolved, ignored, unsupported)
    else:
        mapped = _sticky_row(mapped, summary, sticky, batch, registry, policy)
        a = next(item for item in objects if item.id == mapped.member_a)
        b = next(item for item in objects if item.id == mapped.member_b)
        rows.append(replace(mapped, mass_a=a.mass_kg, mass_b=b.mass_kg,
                            static_a=a.is_static, static_b=b.is_static))
def _sticky_row(row, summary, sticky, batch, registry, policy):
    sticky = {} if sticky is None else sticky
    shapes = tuple(sorted((summary.shape0, summary.shape1)))
    previous = sticky.get(shapes)
    if previous is None:
        return row
    sign = _sticky_sign(previous, registry, shapes)
    tangent = tuple(-sign * value for value in summary.tangential_impulse_ns)
    return replace(
        row, key=previous.key, source_id=previous.source_id,
        port_a=previous.port_a, port_b=previous.port_b,
        member_a=previous.member_a, member_b=previous.member_b,
        normal=scale(row.normal_world, sign), tangential_impulse_ns=tangent,
        member_a_poses_xyzw=_member_pose(
            batch, registry, previous.member_a, policy),
        member_b_poses_xyzw=_member_pose(
            batch, registry, previous.member_b, policy))
def _sticky_sign(previous, registry, shapes):
    return (1.0 if previous.member_a == registry.shape_members[shapes[0]]
            else -1.0)
def _summaries(batch):
    return tuple(item for item in getattr(batch, "pair_summaries", ())
                 if item.world == getattr(batch, "world", item.world))
def _members(summaries, registry):
    return frozenset(registry.shape_members[shape] for item in summaries
                     for shape in (item.shape0, item.shape1)
                     if shape in registry.shape_members)
def _placed(batch, registry, policy, ports, members):
    return ports if not members else placed_ports(ports, batch, registry,
        policy.group_frame or GroupFrame(), members=members)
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
    matches = _matches(firsts, seconds, midpoint, normal, policy,
                       nearest=True)
    if len(matches) != 1:
        raise ValueError(f"contact maps to {len(matches)} support-port pairs")
    return _record(summary, shapes, matches[0], batch, first, registry, policy)
def _record(summary, shapes, match, batch, first, registry, policy):
    a, b = sorted(match, key=lambda port: port.name)
    dt = batch.duration_s / summary.substep_count
    start = batch.time_s - batch.duration_s
    first_s = start + summary.first_occupied_substep * dt
    last_s = start + (summary.last_occupied_substep + 1) * dt
    sign = 1.0 if a.member_id == first else -1.0
    normal_world = unit(summary.first_normal_a_to_b)
    # Core pair routing applies (-1, +1): these vectors act on member_b.
    tangent = tuple(-sign * value for value in summary.tangential_impulse_ns)
    return MappedPairSummary(
        ("hold", a.name, b.name, None), f"automatic:{a.name}:{b.name}",
        summary.world, (shapes,), a.name, b.name, a.member_id, b.member_id,
        start, batch.time_s, first_s, last_s - first_s,
        float(summary.normal_impulse_ns), tangent,
        float(summary.friction_work_j), float(summary.slip_distance_m),
        float(summary.first_closing_speed_m_s),
        tuple(summary.first_midpoint_world_m), normal_world,
        scale(normal_world, sign), summary.first_occupied_substep,
        summary.last_occupied_substep, summary.substep_count,
        summary.longest_absent_substeps, "", "",
        _member_pose(batch, registry, a.member_id, policy),
        _member_pose(batch, registry, b.member_id, policy))
def _member_pose(batch, reg, member, policy):
    bodies = {body for body, name in reg.body_members.items() if name == member}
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
    found = {}
    for row in rows:
        previous = found.get(row.key)
        found[row.key] = row if previous is None else _merge(previous, row)
    return tuple(found[key] for key in sorted(found))
def _merge(first, second):
    if dot(first.normal, second.normal) < 1.0 - 1.0e-6:
        raise ValueError("summary normals disagree for one canonical contact")
    earliest = min((first, second), key=lambda row: row.first_contact_s)
    latest = max((first, second), key=lambda row: row.first_contact_s)
    return replace(
        first, shape_pairs=tuple(sorted(set(
            first.shape_pairs + second.shape_pairs))),
        first_contact_s=earliest.first_contact_s,
        occupied_duration_s=min(first.end_s - first.start_s,
                                first.occupied_duration_s
                                + second.occupied_duration_s),
        normal_impulse_ns=first.normal_impulse_ns + second.normal_impulse_ns,
        tangential_impulse_ns=tuple(a + b for a, b in zip(
            first.tangential_impulse_ns, second.tangential_impulse_ns)),
        friction_work_j=first.friction_work_j + second.friction_work_j,
        slip_distance_m=first.slip_distance_m + second.slip_distance_m,
        closing_speed_m_s=max(first.closing_speed_m_s,
                              second.closing_speed_m_s),
        position_world_m=earliest.position_world_m,
        normal_world=earliest.normal_world, normal=earliest.normal,
        first_offset=min(first.first_offset, second.first_offset),
        last_offset=max(first.last_offset, second.last_offset),
        longest_absent_substeps=min(first.longest_absent_substeps,
                                    second.longest_absent_substeps),
        material_a=first.material_a or latest.material_a,
        material_b=first.material_b or latest.material_b)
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
        raise ValueError(f"contact port {reference!r} has no acoustic material")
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
def split_friction_rows(rows, track, boundaries, active):
    """Split rows without using any boundary from a later control capture."""
    pending = list(boundaries)
    result = []
    for index, row in enumerate(rows):
        result.extend(_split_row(row, track, pending, active or index > 0))
    return result
def _split_row(row, track, pending, split_start):
    _boundary_segment(track, pending, row.start_s, split_start)
    result, start = [], row.start_s
    for cut in _internal_cuts(row, pending):
        result.append(_segment_row(row, start, cut, track.segment))
        track.segment += 1
        start = cut
    result.append(_segment_row(row, start, row.end_s, track.segment))
    return result
def _boundary_segment(track, pending, start, split_start):
    while pending and pending[0] <= start + 1.0e-12:
        pending.pop(0)
        if split_start:
            track.segment += 1
def _internal_cuts(row, pending):
    cuts = []
    while pending and pending[0] < row.end_s - 1.0e-12:
        cut = pending.pop(0)
        if cut > row.start_s + 1.0e-12:
            cuts.append(cut)
    return cuts
def _segment_row(row, start, end, segment):
    return replace(row, start_s=start, end_s=end,
                   segment_id=f"{row.source_id}:segment:{segment}")
def continuous_friction_sources(rows):
    """Project plain causal rows into the core immutable source contract."""
    groups = {}
    for row in rows:
        groups.setdefault((row.source_id, row.segment_id), []).append(row)
    return tuple(_continuous_source(group)
                 for _, group in sorted(groups.items())
                 if any(row.power_w > 1.0e-12 for row in group))
def _continuous_source(group):
    from .pbr_engine.core.friction_source import ContinuousFrictionSource
    group = sorted(group, key=lambda row: row.sample_time_s)
    first = group[0]
    return ContinuousFrictionSource(
        source_id=first.source_id, member_a=first.port_a.partition(".")[0],
        port_a=first.port_a, member_b=first.port_b.partition(".")[0],
        port_b=first.port_b, start_s=min(row.start_s for row in group),
        end_s=max(row.end_s for row in group), n_samples=len(group),
        sample_times_s=tuple(row.sample_time_s for row in group),
        normal=tuple(row.normal_world for row in group),
        normal_load_n=tuple(row.normal_load_n for row in group),
        slip_speed_m_s=tuple(row.slip_speed_m_s for row in group),
        power_w=tuple(row.power_w for row in group),
        material_a=first.material_a, material_b=first.material_b,
        segment_id=first.segment_id, provenance="automatic_measured",
        tangential_force_world_n=tuple(row.tangential_force_world_n
                                       for row in group),
        position_world_m=tuple(row.position_world_m for row in group),
        member_a_poses_xyzw=tuple(row.member_a_poses_xyzw for row in group),
        member_b_poses_xyzw=tuple(row.member_b_poses_xyzw for row in group),
        member_pose_frame="group")
