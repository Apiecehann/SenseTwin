"""Streaming sidecar ownership for the automatic-contact runtime."""
from __future__ import annotations


class SubstepSidecarMixin:
    """Keep one bounded device-drain spool, never episode history in RAM."""

    def _append_substeps(self, summary, batch):
        if not getattr(self.cfg, "capture_substeps", False):
            return getattr(summary, "substep_forces", None)
        from .automatic_contact_substep_io import ContactSubstepWriter

        forces = _required_forces(summary)
        forces = _bind_sequence(forces, batch, self._last_batch,
                                self.sample_index, summary.substep_count,
                                self.resolved_registry)
        if self._substep_writer is None:
            self._substep_writer = ContactSubstepWriter(self._substep_root)
        self._substep_writer.append(forces)
        return forces

    def _save_substeps(self, path):
        if self._substep_writer is None:
            return
        from pathlib import Path

        target = Path(path).with_name("contact_substeps.npz")
        self._substep_writer.save(target)
        self._substep_writer = None

    def _close_substeps(self):
        if self._substep_writer is not None:
            self._substep_writer.close()
            self._substep_writer = None


def _required_forces(summary):
    forces = getattr(summary, "substep_forces", None)
    if forces is None:
        raise RuntimeError("substep capture requested but not recorded")
    return forces


def _bind_sequence(forces, batch, previous, index, count, registry=None):
    from dataclasses import replace
    from types import SimpleNamespace
    import numpy as np
    from .automatic_contact_point_io import check_pairs
    from .automatic_contact_points import validate_increment
    from .automatic_contact_solve import seal

    source = forces.contact_points
    if source is None or "duration_s" not in source:
        raise ValueError("missing contact_points or duration_s, recapture")
    start = batch.time_s - batch.duration_s
    if previous is not None:
        start = previous.time_s
    sequence = int(batch.capture_sequence)
    points = dict(
        source, sequence=np.full(count, sequence, np.int32),
        sample_index=np.full(count, index, np.int32),
        substep_time_s=start + np.cumsum(source["duration_s"]))
    control = SimpleNamespace(
        sample_index=batch.sample_index, capture_sequence=sequence,
        time_s=batch.time_s, duration_s=batch.duration_s,
        event_body_poses=getattr(batch, "event_body_poses", None),
        dropped_samples=batch.dropped_samples, contact_points=points)
    from .automatic_contact_pose_track import select
    select(points, registry)
    seal(points)
    validate_increment(
        control, sample_index=index, start_s=start, substeps=count)
    points["captured_counts"] = points["point_count"].copy()
    check_pairs(points, forces.arrays)
    forces.arrays["sequence"].fill(sequence)
    return replace(forces, first_sequence=sequence, last_sequence=sequence,
                   contact_points=points)
