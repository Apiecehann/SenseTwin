"""Bounded offline application of one automatic-contact capture window."""
from __future__ import annotations

from dataclasses import replace

from . import automatic_contact_apply_inputs as apply_inputs
from .automatic_contact_acoustics import (
    continuous_friction_sources,
    derive_independent_automatic_contact_acoustics,
    merge_automatic_contact_events,
)
from .automatic_contact_apply import (
    _authored_holds, _authored_supports, _hold, _objects, _preloads,
    _reject_events, _support, _without_telemetry, resolve_registry,
)
from .automatic_contact_mapping import participating_members
from .automatic_contact_point_binding import bind_window
from .automatic_contact_point_context import with_context
from .automatic_contact_poses import (
    capture_time, event_frames, event_time_aliases,
)
from .automatic_contact_ports import AutomaticContactPortContext
from .automatic_contact_timeline import derive_automatic_contact_timeline
from .automatic_contact_world import world_batch
from .pbr_engine.core.acoustic_frame import AcousticFrame


def apply_automatic_contact_window(observation, artifact, *, world: int = 0,
                                   substep_path=None,
                                   substep_friction_block_size=1):
    """Apply one bounded offline window; production streams all windows."""
    artifact = _substep_artifact(artifact, substep_path)
    context = _window_context(observation, artifact, world)
    objects, registry, selected, summaries, ports = context
    if ports is None:
        quiet = _quiet_window(observation, artifact, registry, objects, world)
        return quiet, _empty_diagnostics()
    acoustics = _independent_acoustics(
        objects, artifact, registry, world, summaries, ports,
        substep_friction_block_size)
    rows = () if acoustics is None else acoustics.friction_sources
    bindings = bind_window(artifact.batches, rows, artifact.manifest)
    changes = _acoustic_changes(observation, acoustics)
    aliases = _observed_aliases(observation.events, acoustics, selected)
    event_times = _event_times(observation.events, acoustics)
    timeline = derive_automatic_contact_timeline(
        objects, artifact.batches, registry, event_times,
        artifact.manifest["policy"], world=world, port_context=ports,
        event_aliases=aliases)
    _reject_events(timeline.diagnostics.rejected_events)
    auto, supports, diagnostics = _automatic_evidence(timeline)
    authored = _authored_holds(observation.group_holds, auto, diagnostics)
    diagnostics["automatic_holds"] = sum(
        hold.source == "automatic" for hold in authored)
    kept_supports = _authored_supports(
        objects, observation.group_supports, supports, diagnostics)
    preloads, support_preloads = _preloads(timeline, kept_supports)
    frames = event_frames(objects, timeline.member_poses, aliases)
    _update_acoustic_diagnostics(diagnostics, acoustics)
    return replace(
        observation, group_objects=objects, group_holds=authored,
        point_bindings=with_context(
            bindings, artifact.batches, registry, artifact.manifest["policy"],
            ports, world),
        group_supports=kept_supports,
        group_preloads=_without_telemetry(observation.group_preloads)
        + preloads,
        group_support_preloads=_without_telemetry(
            observation.group_support_preloads) + support_preloads,
        group_object_frames=frames, group_auto_measured=True,
        acoustic_frame=AcousticFrame.from_record(
            artifact.manifest["policy"].group_frame), **changes), diagnostics


def _quiet_window(observation, artifact, registry, objects, world):
    bindings = bind_window(artifact.batches, (), artifact.manifest)
    if bindings:
        policy = artifact.manifest["policy"]
        ports = AutomaticContactPortContext(objects, policy)
        return replace(observation, point_bindings=with_context(
            bindings, artifact.batches, registry, policy, ports, world))
    return observation


def _substep_artifact(artifact, substep_path):
    path = substep_path or artifact.substep_path
    attached = any(getattr(batch, "substep_forces", None) is not None
                   for batch in artifact.batches)
    if path is None:
        if artifact.cfg.capture_substeps and not attached:
            raise FileNotFoundError(
                "capture_substeps is enabled but no sidecar was supplied")
        return artifact
    from .automatic_contact_substep_replay import attach_substeps_to_batches

    batches = attach_substeps_to_batches(path, artifact.batches)
    return replace(artifact, batches=batches, substep_path=str(path))


def _window_context(observation, artifact, world):
    apply_inputs.require_artifact(artifact)
    if len(artifact.batches) > 64:
        raise ValueError("offline application accepts one bounded window")
    objects = _objects(observation)
    apply_inputs.require_captures(artifact)
    registry = resolve_registry(artifact.cfg, artifact.batches)
    selected = tuple(world_batch(batch, world) for batch in artifact.batches)
    summaries = _has_acoustic_evidence(selected)
    if _no_acoustic_evidence(selected, registry, summaries):
        return objects, registry, selected, summaries, None
    ports = AutomaticContactPortContext(objects, artifact.manifest["policy"])
    return objects, registry, selected, summaries, ports


def _independent_acoustics(objects, artifact, registry, world, summaries,
                           port_context, substep_friction_block_size):
    if not summaries:
        return None
    return derive_independent_automatic_contact_acoustics(
        objects, artifact.batches, registry, artifact.manifest["policy"],
        world=world, port_context=port_context, return_strikes=True,
        substep_friction_block_size=substep_friction_block_size)


def _has_acoustic_evidence(batches):
    return any(batch.pair_summaries or batch.pair_impact_runs
               for batch in batches)


def _no_acoustic_evidence(batches, registry, summaries):
    return not summaries and not any(
        participating_members(batch, registry) for batch in batches)


def _acoustic_changes(observation, acoustics):
    if acoustics is None:
        return {}
    events = merge_automatic_contact_events(
        observation.events, acoustics.strikes, acoustics.sustained_pairs,
        acoustics.diagnostics)
    return {"events": events, "friction_sources": (
        observation.friction_sources
        + continuous_friction_sources(acoustics.friction_sources))}


def _observed_aliases(events, acoustics, selected):
    aliases = event_time_aliases(acoustics, selected)
    for event in events:
        aliases.setdefault(event.time_s, capture_time(event.time_s, selected))
    return aliases


def _event_times(events, acoustics):
    times = [event.time_s for event in events]
    if acoustics is None:
        return times
    return times + [event.time_s for event in acoustics.strikes]


def _automatic_evidence(timeline):
    auto = tuple(_hold(span) for span in timeline.spans if span.kind == "hold")
    supports = tuple(_support(span) for span in timeline.spans
                     if span.kind == "support")
    diagnostics = {"authored_duplicates": [], "support_duplicates": [],
                   "telemetry_replaced": 0, "automatic_holds": len(auto),
                   "automatic_supports": len(supports)}
    return auto, supports, diagnostics


def _update_acoustic_diagnostics(diagnostics, acoustics):
    if acoustics is not None:
        diagnostics.update(acoustics.diagnostics)


def _empty_diagnostics():
    return {"authored_duplicates": [], "support_duplicates": [],
            "telemetry_replaced": 0, "automatic_holds": 0,
            "automatic_supports": 0}
