"""Select one Newton world without changing control-capture cadence."""
from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace


def world_batch(batch, world):
    """Filter solved contacts and both pose streams to one world."""
    body_world = batch.body_world
    contact_poses = tuple(
        pose for pose in batch.contact_body_poses
        if _body_in_world(body_world, pose.body_id, world))
    event_poses = tuple(
        pose for pose in batch.event_body_poses
        if _body_in_world(body_world, pose.body_id, world))
    return SimpleNamespace(
        sample_index=batch.sample_index,
        capture_sequence=batch.capture_sequence,
        time_s=batch.time_s, duration_s=batch.duration_s,
        contacts=tuple(contact for contact in batch.contacts
                       if contact.world == world),
        contact_body_poses=contact_poses, event_body_poses=event_poses,
        shape_body=batch.shape_body,
        pair_summaries=tuple(
            summary for summary in batch.pair_summaries
            if summary.world == world),
        pair_impact_runs=tuple(
            run for run in batch.pair_impact_runs
            if run.world == world),
        substep_forces=_world_substeps(
            getattr(batch, "substep_forces", None), world),
        member_motion=getattr(batch, "member_motion", None))


def _world_substeps(values, world):
    if values is None:
        return None
    selected = values["world"].reshape(-1) == world
    return {name: array[selected] for name, array in values.items()}


def _body_in_world(body_world, body_id, world):
    if isinstance(body_world, Mapping):
        return body_world.get(body_id) == world
    if type(body_id) is not int or not 0 <= body_id < len(body_world):
        return False
    return body_world[body_id] == world
