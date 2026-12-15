"""Apply offline automatic-contact evidence to a causal observation."""
from __future__ import annotations
import math
from .automatic_contact_match_index import ContactMatchIndex
from .automatic_contact_model import FrameTransform
from .automatic_contact_registry import ContactIdentityRegistry
from .pbr_engine.core.contact_record import ContactRecord, LoadInterval
from .pbr_engine.physics.group.external import ExternalSupportRecord
from .pbr_engine.physics.group.model import GroupObject
_LOCAL_SUPPORT_KINDS = {"support", "ground", "line_support"}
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
    index = ContactMatchIndex(automatic)
    kept = []
    for record in authored:
        _validate_source(record, "automatic")
        if record.source == "telemetry":
            diagnostics["telemetry_replaced"] += 1
            continue
        kept.append(record)
        _match_authored(record, index, diagnostics)
    added = index.unmatched()
    return tuple(kept) + added


def _match_authored(record, index, diagnostics):
    duplicates, conflict = index.match(record, _decision)
    for candidate in duplicates:
        diagnostics["authored_duplicates"].append(_pair(candidate))
    if conflict is not None:
        raise ValueError(
            f"authored/automatic contact conflict at {_pair(conflict)}")


def _decision(record, candidate):
    decision = _duplicate(record, candidate)
    if decision is None:
        return None
    if decision == "conflict":
        raise ValueError(
            f"authored/automatic contact conflict at {_pair(candidate)}")
    return decision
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
    existing_ports = {support.port for support in existing}
    kept = list(existing)
    for support in automatic:
        if support.port in occupied:
            diagnostics["support_duplicates"].append(support.port)
            continue
        _check_support_conflict(existing_ports, support)
        kept.append(support)
    diagnostics["automatic_supports"] = len(kept) - len(existing)
    return tuple(kept)
def _check_support_conflict(existing, support):
    if support.port in existing:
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


from .automatic_contact_apply_stream import StreamingApplyTransformer
