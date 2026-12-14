"""Apply offline automatic-contact evidence to a causal observation."""
from __future__ import annotations
from dataclasses import replace; import math
from . import automatic_contact_apply_inputs as apply_inputs
from .automatic_contact_acoustics import (
    continuous_friction_sources, derive_independent_automatic_contact_acoustics,
    merge_automatic_contact_events,
)
from .automatic_contact_mapping import participating_members
from .automatic_contact_model import FrameTransform
from .automatic_contact_ports import AutomaticContactPortContext
from .automatic_contact_registry import ContactIdentityRegistry
from .automatic_contact_timeline import derive_automatic_contact_timeline
from .automatic_contact_world import world_batch
from .pbr_engine.core.acoustic_frame import AcousticFrame
from .pbr_engine.core.contact_record import ContactRecord, LoadInterval
from .pbr_engine.physics.group.external import ExternalSupportRecord
from .pbr_engine.physics.group.frames import GroupObjectFrame
from .pbr_engine.physics.group.model import (
    GroupObject, ObjectPose,
)
_LOCAL_SUPPORT_KINDS = {"support", "ground", "line_support"}
def apply_automatic_contacts(observation, artifact, *, world: int = 0):
    """Return an observation with automatic holds, supports and event poses."""
    apply_inputs.require_artifact(artifact)
    objects = _objects(observation)
    apply_inputs.require_captures(artifact)
    registry = resolve_registry(artifact.cfg, artifact.batches)
    selected = tuple(world_batch(batch, world) for batch in artifact.batches)
    summaries = any(getattr(batch, "pair_summaries", ()) for batch in selected)
    if not summaries and not any(
            participating_members(batch, registry) for batch in selected):
        return observation, _empty_diagnostics()
    ports = AutomaticContactPortContext(
        objects, artifact.manifest["policy"])
    acoustics = _independent_acoustics(
        objects, artifact, registry, world, summaries, ports)
    changes = _acoustic_changes(observation, acoustics)
    event_times = _event_times(observation.events, acoustics, changes, selected)
    timeline = derive_automatic_contact_timeline(
        objects, artifact.batches, registry, event_times,
        artifact.manifest["policy"], world=world, port_context=ports)
    _reject_events(timeline.diagnostics.rejected_events)
    auto = tuple(_hold(span) for span in timeline.spans if span.kind == "hold")
    supports = tuple(_support(span) for span in timeline.spans
                     if span.kind == "support")
    diagnostics = {"authored_duplicates": [], "support_duplicates": [],
                   "telemetry_replaced": 0, "automatic_holds": len(auto),
                   "automatic_supports": len(supports)}
    authored, _ = _authored_holds(observation.group_holds, auto, diagnostics)
    diagnostics["automatic_holds"] = sum(
        hold.source == "automatic" for hold in authored)
    kept_supports = _authored_supports(
        objects, observation.group_supports, supports, diagnostics)
    preloads, support_preloads = _preloads(timeline, kept_supports)
    frames = _frames(objects, timeline.member_poses)
    if acoustics is not None:
        diagnostics.update(acoustics.diagnostics)
    return replace(
        observation, group_objects=objects, group_holds=authored,
        group_supports=kept_supports,
        group_preloads=_without_telemetry(observation.group_preloads)
        + preloads,
        group_support_preloads=_without_telemetry(
            observation.group_support_preloads) + support_preloads,
        group_object_frames=frames, group_auto_measured=True,
        acoustic_frame=AcousticFrame.from_record(
            artifact.manifest["policy"].group_frame), **changes), diagnostics
def _independent_acoustics(objects, artifact, registry, world, summaries,
                           port_context):
    if not summaries:
        return None
    return derive_independent_automatic_contact_acoustics(
        objects, artifact.batches, registry, artifact.manifest["policy"],
        world=world, port_context=port_context)
def _acoustic_changes(observation, acoustics):
    if acoustics is None:
        return {}
    events = merge_automatic_contact_events(
        observation.events, acoustics.strikes, acoustics.sustained_pairs,
        acoustics.diagnostics)
    return {"events": events, "friction_sources": (
        observation.friction_sources
        + continuous_friction_sources(acoustics.friction_sources))}
def _event_times(events, acoustics, _changes, selected):
    times = [event.time_s for event in events]
    if acoustics is None:
        return times
    acoustic = [event.time_s for event in acoustics.strikes]
    return times + [_sample_time(time, selected) for time in acoustic]
def _sample_time(time_s, selected):
    return next((batch.time_s for batch in selected
                 if batch.time_s - batch.duration_s - 1.0e-12 <= time_s
                 <= batch.time_s + 1.0e-12), time_s)
def _empty_diagnostics():
    return {"authored_duplicates": [], "support_duplicates": [],
            "telemetry_replaced": 0, "automatic_holds": 0,
            "automatic_supports": 0}
def resolve_registry(cfg, batches):
    """Resolve scene labels against capture ids, preserving static -1 ids."""
    if not batches:
        raise ValueError("automatic application needs capture identity maps")
    first = batches[0]
    shapes = _labels(first.shape_labels)
    bodies = _labels(first.body_labels)
    _stable_labels(first, batches)
    shape_members = _resolve(cfg.shape_members, shapes, "shape")
    body_members = _resolve(cfg.body_members, bodies, "body")
    body_members.setdefault(-1, -1)
    external = _resolve_set(cfg.external_shapes, shapes, "external")
    ignored = _resolve_set(cfg.ignored_shapes, shapes, "ignored")
    radii = _resolve_radii(cfg.external_radii_m, shapes)
    transforms = {member: _transform(value)
                  for member, value in cfg.body_to_member.items()}
    return ContactIdentityRegistry(
        shape_members, body_members, external, ignored, radii, transforms)
def _stable_labels(first, batches):
    for batch in batches[1:]:
        if (batch.shape_labels != first.shape_labels
                or batch.body_labels != first.body_labels):
            raise ValueError("capture identity labels changed between batches")
def _transform(value):
    if isinstance(value, FrameTransform):
        return value
    return FrameTransform(tuple(value["position_m"]),
                          tuple(value["quaternion_world_xyzw"]))
def _labels(labels):
    if len(set(labels.values())) != len(labels):
        raise ValueError("capture identity labels must be unique")
    return {label: key for key, label in labels.items()}
def _resolve(values, labels, name):
    missing = set(values) - set(labels)
    if missing:
        raise ValueError(
            f"capture is missing {name} labels: {sorted(missing)}")
    return {labels[label]: member for label, member in values.items()}
def _resolve_set(values, labels, name):
    missing = set(values) - set(labels)
    if missing:
        raise ValueError(
            f"capture is missing {name} labels: {sorted(missing)}")
    return frozenset(labels[label] for label in values)
def _resolve_radii(values, labels):
    return {next(iter(_resolve_set((label,), labels, "external"))): radius
            for label, radius in values.items()}
def _objects(observation):
    objects = tuple(observation.group_objects)
    if not objects or not all(
            isinstance(item, GroupObject) for item in objects):
        raise ValueError("automatic application needs GroupObject members")
    return objects
def _reject_events(rejected):
    if rejected:
        raise ValueError(
            f"automatic evidence rejected event times: {tuple(rejected)}")
def _hold(span):
    duration = span.end_s - span.start_s
    if duration <= 0:
        raise ValueError("automatic hold needs a positive duration")
    return ContactRecord.sustained(
        span.start_s, duration, span.mean_force_n, port_a=span.port_a,
        port_b=span.port_b, normal=span.normal, source="automatic")
def _support(span):
    duration = span.end_s - span.start_s
    if duration <= 0:
        raise ValueError("automatic support needs a positive duration")
    return ExternalSupportRecord(
        span.start_s, span.port_a, span.normal, span.radius_m,
        span.external_shape,
        (LoadInterval(0.0, duration, span.mean_force_n, 0.0),))
def _authored_holds(authored, automatic, diagnostics):
    kept, duplicates = [], []
    for record in authored:
        _validate_source(record, "automatic")
        if record.source == "telemetry":
            diagnostics["telemetry_replaced"] += 1
            continue
        kept.append(record)
        duplicates.extend(_authored_matches(record, automatic, diagnostics))
    added = tuple(item for item in automatic if item not in duplicates)
    return tuple(kept) + added, tuple(duplicates)
def _authored_matches(record, automatic, diagnostics):
    found = []
    for candidate in automatic:
        if candidate in found:
            continue
        decision = _duplicate(record, candidate)
        _apply_decision(decision, candidate, found, diagnostics)
    return found
def _apply_decision(decision, candidate, found, diagnostics):
    if decision is None:
        return
    if decision == "conflict":
        raise ValueError(
            f"authored/automatic contact conflict at {_pair(candidate)}")
    found.append(candidate)
    diagnostics["authored_duplicates"].append(_pair(candidate))
def _validate_source(record, unwanted):
    if not isinstance(record, ContactRecord):
        raise TypeError("group_holds must contain ContactRecord values")
    if record.source == unwanted:
        raise ValueError("observation already contains automatic holds")
def _duplicate(authored, automatic):
    if not _overlap(authored, automatic):
        return None
    return _definition_decision(authored, automatic)
def _definition_decision(authored, automatic):
    normal = _oriented(authored, automatic)
    if normal is None:
        return None
    if _same_definition(normal, authored, automatic):
        return "duplicate"
    return "conflict"
def _same_definition(normal, authored, automatic):
    return (_same_normal(normal, automatic.normal)
            and _same_spans(authored, automatic))
def _pair(record):
    return record.port_a, record.port_b
def _overlap(first, second):
    return any(first.time_s + row.start_s < second.time_s
               + other.start_s + other.duration_s and second.time_s
               + other.start_s < first.time_s + row.start_s + row.duration_s
               for row in first.intervals for other in second.intervals)
def _oriented(authored, automatic):
    pair = _pair(automatic)
    if _pair(authored) == pair:
        return authored.normal
    if (authored.port_a, authored.port_b) == pair[::-1]:
        return authored.normal
    return None
def _same_normal(first, second):
    return (first is not None and second is not None
            and math.dist(first, second) <= 1e-6)
def _same_spans(first, second):
    a = [(row.start_s, row.duration_s) for row in first.intervals]
    b = [(row.start_s, row.duration_s) for row in second.intervals]
    return len(a) == len(b) and all(
        math.isclose(x[0], y[0], abs_tol=1e-9)
        and math.isclose(x[1], y[1], abs_tol=1e-9)
        for x, y in zip(a, b))
def _authored_supports(objects, existing, automatic, diagnostics):
    occupied = _local_supports(objects)
    kept = list(existing)
    for support in automatic:
        if support.port in occupied:
            diagnostics["support_duplicates"].append(support.port)
            continue
        _check_support_conflict(existing, support)
        kept.append(support)
    diagnostics["automatic_supports"] = len(kept) - len(existing)
    return tuple(kept)
def _check_support_conflict(existing, support):
    if any(item.port == support.port for item in existing):
        raise ValueError(
            f"authored/automatic support conflict at {support.port}")
def _local_supports(objects):
    return {f"{member.id}.{ref}" for member in objects
            for junction in member.spec.junctions
            if junction.kind in _LOCAL_SUPPORT_KINDS
            for ref in junction.ports}
def _preloads(timeline, supports):
    allowed = {support.port for support in supports}
    preloads = tuple(item for window in timeline.preload_windows
                     for item in window.preloads)
    support_preloads = tuple(item for window in timeline.preload_windows
                             for item in window.supports
                             if item.port in allowed)
    return preloads, support_preloads
def _without_telemetry(values):
    kept = []
    for value in values:
        if getattr(value, "source", None) == "telemetry":
            continue
        kept.append(value)
    return tuple(kept)
def _frames(objects, poses):
    times = {}
    for pose in poses:
        times.setdefault(pose.time_s, {})[pose.member_id] = pose
    frames = []
    for time_s, members in sorted(times.items()):
        placed = _frame(members, objects)
        frames.append(GroupObjectFrame(time_s, placed))
    return tuple(frames)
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
