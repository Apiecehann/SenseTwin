"""Deferred fixed-receiver gains with exact repeated-pose run reuse."""
from __future__ import annotations


def fixed_posed_gain_tasks(source, positions, receiver_at, sample_rate, out):
    """Prepare the existing fixed-track plan without executing its tasks."""
    from ..physics.radiation_track_wrappers import batch_gain_component

    tasks, parts, copies = [], [], []
    components = zip(
        source.base.apertures, source.base.blocks,
        source.base.fallback_amplitudes, source.base.anchors, source.poses)
    for index, (aperture, block, amplitude, anchor, pose) in enumerate(
            components):
        result = batch_gain_component(
            source, index, aperture, block, amplitude, anchor, positions,
            receiver_at, sample_rate, pose, True)
        if result is None:
            return None
        part, local_tasks, local_copies = result
        for task in local_tasks:
            task["name"] = f"source:{id(source)}/component:{index}"
        parts.append(part)
        tasks.extend(local_tasks)
        copies.extend(local_copies)
    return tuple(tasks), tuple(parts), tuple(copies)
