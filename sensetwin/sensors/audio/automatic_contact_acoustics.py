"""Independent pair-local impacts and current-geometry bilateral friction."""
from __future__ import annotations
from dataclasses import dataclass, field, replace

from .automatic_contact_acoustics_friction import (
    AutomaticContactSustainedPair, _Track, absent_tracks, advance_pair,
    boundaries, candidate_track,
)
from .automatic_contact_acoustics_mapping import (
    map_summary_batch, material_hints, merge_automatic_contact_events,
)
from .automatic_contact_capture_geometry import geometry_policy
from .automatic_contact_friction_sources import continuous_friction_sources
from .automatic_contact_impact_stream import MotionImpactDetector
from .automatic_contact_ports import AutomaticContactPortContext
from .automatic_contact_substep_friction import expand_friction_rows
from .pbr_engine.core.friction_motion import AngularMotion
from .automatic_contact_world import world_batch

Vector = tuple[float, ...]


@dataclass(frozen=True)
class AutomaticContactFrictionSource(AngularMotion):
    source_id: str; segment_id: str; world: int; shape0: int; shape1: int
    port_a: str; port_b: str; start_s: float; end_s: float
    sample_time_s: float; power_w: float; tangential_force_world_n: Vector
    slip_speed_m_s: float; slip_distance_m: float; position_world_m: Vector
    normal_world: Vector; normal_load_n: float; material_a: str
    material_b: str; occupied: bool; member_a_poses_xyzw: Vector
    member_b_poses_xyzw: Vector
    power_evidence: str = "interval_integrated"
    evidence_source: str = "automatic_measured"
    shape_pairs: tuple = ()


@dataclass(frozen=True)
class AutomaticContactAcoustics:
    strikes: tuple[DiscreteStrikeEvent, ...] = ()
    friction_sources: tuple[AutomaticContactFrictionSource, ...] = ()
    sustained_pairs: tuple[AutomaticContactSustainedPair, ...] = ()
    diagnostics: dict = field(default_factory=dict)


def derive_independent_automatic_contact_acoustics(
        objects, batches, registry, policy, world: int = 0,
        port_context=None, impact_sink=None, motion_initialized=False,
        impact_enabled=True, detector=None, tracks=None,
        close_sustained=True, return_strikes=False, mapping_cache=None,
        substep_friction_block_size=1):
    port_context = port_context or AutomaticContactPortContext(objects, policy)
    policy = geometry_policy(policy, port_context.authored)
    if detector is not None:
        detector.policy = policy
    captures = _captures(batches, world, detector)
    diagnostics = _diagnostics()
    legacy_strikes = _legacy_strikes(
        impact_sink, impact_enabled, return_strikes)
    tracks, rows, sustained = _shared_tracks(tracks), [], []
    sink = _ImpactSink(legacy_strikes, impact_sink, tracks)
    detector = _impact_detector(
        detector, impact_enabled, objects, registry, policy, sink,
        port_context, motion_initialized)
    for batch in captures:
        _derive_batch(batch, objects, registry, policy, port_context,
                      detector, tracks, rows, sustained, diagnostics,
                      mapping_cache)
    _finalize_detector(detector, close_sustained)
    _impact_diagnostics(detector, diagnostics)
    rows = expand_friction_rows(
        rows, captures, registry, world, diagnostics,
        substep_friction_block_size)
    return _acoustics(captures, tracks, legacy_strikes or (), rows, sustained,
                       diagnostics, close_sustained)


def _finalize_detector(detector, close_sustained):
    finalize = getattr(detector, "finalize", None)
    if close_sustained and finalize is not None:
        finalize()


def _derive_batch(batch, objects, registry, policy, port_context, detector,
                   tracks, rows, sustained, diagnostics, mapping_cache=None):
    mapping = _batch_mapping(
        batch, objects, registry, policy, port_context, mapping_cache)
    _merge_diagnostics(diagnostics, mapping)
    mapped = _material_rows(mapping.rows, objects)
    _prepare_tracks(tracks, mapped)
    active = {name: track.state in ("candidate", "sustained")
               for name, track in tracks.items()}
    if detector is not None:
        detector.process(batch, mapping=mapping)
    absent_tracks(tracks, mapped, batch, policy, rows, sustained, detector)
    _sync_impact_tracks(detector, tracks, sustained)
    _advance_tracks(tracks, mapped, batch, policy, rows, sustained, active)


def _batch_mapping(batch, objects, registry, policy, port_context, cache):
    if cache is None:
        return map_summary_batch(
            batch, objects, registry, policy, port_context=port_context)
    key = batch.sample_index, batch.capture_sequence, batch.time_s
    if (mapping := cache.get(key)) is not None:
        return mapping
    mapping = map_summary_batch(
        batch, objects, registry, policy, port_context=port_context)
    cache.put(key, mapping)
    return mapping


def _prepare_tracks(tracks, mapped):
    for source_id in mapped:
        tracks.setdefault(source_id, _Track(source_id))
        _freeze_candidate(tracks[source_id], mapped[source_id])


def _advance_tracks(tracks, mapped, batch, policy, rows, sustained, active):
    for source_id in sorted(mapped):
        track = tracks[source_id]
        row = mapped[source_id]
        bounds = boundaries(track, row, policy)
        advance_pair(track, row, batch, policy, rows, sustained, bounds,
                     active[source_id])
        candidate_track(track, row)


def _diagnostics():
    return {"unresolved_shapes": [], "ignored_contacts": [],
            "unsupported_contacts": [], "generated_strikes": 0,
            "friction_rows": 0, "suppressed_events": [],
            "replaced_events": [], "ambiguous_events": [],
            "censored_impacts": []}


def _sync_impact_tracks(detector, tracks, sustained):
    for source_id, track in _impact_tracks(detector, tracks):
        _sync_track(detector.states[source_id], track, sustained)


def _impact_tracks(detector, tracks):
    if detector is None:
        return
    yield from _emitted_tracks(tracks)


def _emitted_tracks(tracks):
    for source_id, track in tracks.items():
        if track.impact_emitted:
            yield source_id, track


def _sync_track(state, track, sustained):
    if state.latch is not None:
        return
    release = state.release_s or state.last_release_s
    _remember_impact(track, sustained, release)
    track.impact_emitted = False
    track.state = "released" if track.release_s else "separated"


def _remember_impact(track, sustained, release):
    if track.state != "sustained" or track.last_row is None:
        return
    from .automatic_contact_acoustics_friction import remember_span
    track.release_s = release
    remember_span(track, sustained, release)


def _freeze_candidate(track, row):
    if track.state not in ("separated", "released"):
        return
    if row.impact_candidates:
        track.frozen_row = row


def _legacy_strikes(impact_sink, impact_enabled, return_strikes):
    if impact_sink is None and impact_enabled and return_strikes:
        return []
    return None


def _shared_tracks(tracks):
    return {} if tracks is None else tracks


def _impact_detector(detector, enabled, objects, registry, policy, sink,
                     port_context, motion_initialized):
    if detector is not None or not enabled:
        return detector
    return MotionImpactDetector(
        objects, registry, policy, sink, port_context=port_context,
        motion_initialized=motion_initialized)


def _impact_diagnostics(detector, diagnostics):
    if detector is None:
        return
    diagnostics.update(vars(detector.diagnostics))
    diagnostics["generated_strikes"] = detector.diagnostics.impacts


class _ImpactSink:
    """Adapt confirmed stream records to legacy friction track state."""

    def __init__(self, legacy, external, tracks):
        self.legacy = legacy
        self.external = external
        self.tracks = tracks

    def append(self, record):
        payload = record.payload
        if payload["kind"] == "impact":
            self._impact(payload, record)
        self._legacy(payload)
        self._external(record)

    def _legacy(self, payload):
        if self.legacy is not None and payload["kind"] == "impact":
            self.legacy.append(payload["event"])

    def _external(self, record):
        if self.external is None:
            return
        write = getattr(self.external, "write_event", self.external.append)
        write(record)

    def _impact(self, payload, record):
        track = self.tracks[payload["source_id"]]
        if track.state == "released":
            track.segment += 1
        track.state = "sustained"
        track.impact_emitted = True
        track.start_s = record.time_s
        track.release_s = None


def _captures(batches, world, detector):
    captures = tuple(world_batch(batch, world) for batch in batches)
    # Empty live intervals prime motion and release sustained contacts.
    if detector is not None and all(
            item.member_motion is not None for item in captures):
        return captures
    present = any(item.pair_summaries or item.pair_impact_runs
                  for item in captures)
    return captures if present else ()


def _merge_diagnostics(diagnostics, mapping):
    for name in ("unresolved_shapes", "ignored_contacts",
                 "unsupported_contacts"):
        diagnostics[name] = sorted(set(
            diagnostics[name] + list(getattr(mapping, name))))


def _material_rows(rows, objects):
    grouped = {}
    for row in rows:
        grouped.setdefault(row.source_id, []).append(row)
    return {source_id: _member_row(group, objects)
            for source_id, group in grouped.items()}


def _member_row(rows, objects):
    row = min(rows, key=lambda item: (
        item.first_contact_s, item.start_s, item.key))
    a, b = material_hints(objects, row.port_a, row.port_b)
    candidates = tuple(sorted(
        (candidate for item in rows for candidate in item.impact_candidates),
        key=lambda item: (item.first_contact_s, item.port_a, item.port_b)))
    return replace(row, material_a=a, material_b=b,
                   impact_candidates=candidates)


def _acoustics(captures, tracks, strikes, rows, sustained, diagnostics,
               close_sustained):
    end = max((item.time_s for item in captures), default=0.0)
    for track in _active_tracks(tracks, close_sustained):
        _append_sustained(track, sustained, end)
    diagnostics["friction_rows"] = len(rows)
    return AutomaticContactAcoustics(
        tuple(sorted(strikes, key=lambda event: (
            event.time_s, event.contact.port_a,
            event.contact.port_b))), tuple(rows),
        tuple(sorted(sustained, key=lambda span: (
            span.start_s, span.end_s, span.port_a, span.port_b))), diagnostics)


def _active_tracks(tracks, close_sustained):
    if not close_sustained:
        return ()
    return (track for track in tracks.values()
            if track.state == "sustained" and track.start_s is not None)


def _append_sustained(track, sustained, end):
    sustained.append(AutomaticContactSustainedPair(
        track.source_id, track.last_row.port_a, track.last_row.port_b,
        track.start_s, max(end, track.start_s + 1.0e-12)))
