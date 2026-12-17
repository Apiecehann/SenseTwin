"""Streaming sidecar ownership for the automatic-contact runtime."""
from __future__ import annotations


class SubstepSidecarMixin:
    """Keep one bounded device-drain spool, never episode history in RAM."""

    def _append_substeps(self, summary, capture_sequence):
        if not getattr(self.cfg, "capture_substeps", False):
            return
        from .automatic_contact_substep_io import ContactSubstepWriter

        forces = _required_forces(summary)
        forces = _bind_sequence(forces, capture_sequence)
        if self._substep_writer is None:
            self._substep_writer = ContactSubstepWriter(self._substep_root)
        self._substep_writer.append(forces)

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


def _bind_sequence(forces, capture_sequence):
    from sensetwin.sim.backends.newton_contact_accumulator_records import (
        PairSubstepForces,
    )

    arrays = forces.arrays
    arrays["sequence"].fill(int(capture_sequence))
    return PairSubstepForces(
        arrays, forces.overflowed, int(capture_sequence), int(capture_sequence))
