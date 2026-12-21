"""Detector-only motion witnesses for occupied but unloaded summaries."""
from dataclasses import dataclass

from .automatic_contact_run_mapping import matching_runs
from .automatic_contact_summary_evidence import (
    summary_occupancy, unloaded_summary,
)


@dataclass(frozen=True)
class SilentMotionWitness:
    """Zero-impulse row consumed only by the motion-lookahead state machine."""

    source_id: str
    world: int
    member_a: str
    member_b: str
    static_a: bool
    static_b: bool
    start_s: float
    first_contact_s: float
    last_offset: int
    substep_count: int
    occupancy: object
    normal_impulse_ns: float = 0.0
    impact_candidates: tuple = ()
    port_a: str = ""
    port_b: str = ""


def unloaded_motion_witnesses(batch, objects, registry):
    """Build current-world witnesses without resolving acoustic ports."""
    worlds = _worlds(batch)
    if len(worlds) != 1:
        return ()
    members = {item.id: item for item in objects}
    summaries = _silent_summaries(batch, worlds)
    return _unique_witnesses(summaries, batch, members, registry)


def _silent_summaries(batch, worlds):
    return tuple(summary for summary in sorted(
        batch.pair_summaries, key=_summary_key)
        if summary.world in worlds and _silent_summary(summary, batch))


def _unique_witnesses(summaries, batch, members, registry):
    found = {}
    for summary in summaries:
        row = _witness(summary, batch, members, registry)
        if row is not None:
            found.setdefault(row.source_id, row)
    return tuple(found[key] for key in sorted(found))


def _silent_summary(summary, batch):
    return not matching_runs(summary, batch) and unloaded_summary(summary)


def select_detector_world(detector, batch, mapping, witnesses):
    """Discard pair state rather than reusing it in another solved world."""
    worlds = _detector_worlds(batch, mapping, witnesses)
    if len(worlds) != 1:
        return
    world = next(iter(worlds))
    if detector._world not in (None, world):
        detector.states.clear()
    detector._world = world


def _detector_worlds(batch, mapping, witnesses):
    selected = getattr(batch, "world", None)
    if selected is not None:
        return frozenset((selected,))
    worlds = {row.world for row in mapping.rows}
    worlds.update(row.world for row in witnesses)
    return frozenset(worlds)


def _worlds(batch):
    selected = getattr(batch, "world", None)
    if selected is not None:
        return frozenset((selected,))
    return frozenset(item.world for item in batch.pair_summaries)


def _summary_key(summary):
    return (summary.world, min(summary.shape0, summary.shape1),
            max(summary.shape0, summary.shape1))


def _witness(summary, batch, members, registry):
    shapes = tuple(sorted((summary.shape0, summary.shape1)))
    pair = _registered_pair(shapes, registry)
    if pair is None or not _visible_pair(shapes, pair, members, registry):
        return None
    occupancy = summary_occupancy(summary, batch.duration_s)
    dt = occupancy.substep_dt
    start = batch.time_s - batch.duration_s
    first, second = pair
    return SilentMotionWitness(
        f"automatic:{first}:{second}", summary.world, first, second,
        members[first].is_static, members[second].is_static,
        start, start + occupancy.first * dt, occupancy.last,
        occupancy.substep_count, occupancy)


def _registered_pair(shapes, registry):
    pair = tuple(registry.shape_members.get(shape) for shape in shapes)
    if None in pair or pair[0] == pair[1]:
        return None
    return pair


def preserve_unknown(detector, batch, present):
    """Missing observations cannot prove release or confirm a strike."""
    data = getattr(batch, "contact_points", None)
    for source in _unobserved(detector, data):
        state = detector.states.get(source)
        if state is not None:
            state.pending = state.absent_since = state.release_s = None
            present.add(source)


def _unobserved(detector, data):
    if not data:
        return
    for i, world in enumerate(data.get("fault_world", ())):
        yield from _source(detector, data, i, world)


def _source(detector, data, i, world):
    known = (detector._world in (None, world), data["fault_code"][i] != 5)
    if not all(known):
        return
    shapes = data["fault_shape0"][i], data["fault_shape1"][i]
    pair = _registered_pair(shapes, detector.registry)
    if pair:
        a, b = sorted(pair)
        yield f"automatic:{a}:{b}"


def _visible_pair(shapes, pair, members, registry):
    return not (any(shape in registry.ignored_shapes for shape in shapes)
                or any(name not in members for name in pair))
