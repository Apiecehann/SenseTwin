"""Opt-in bounded device capture and one-transfer drain for pair substeps."""
from __future__ import annotations

import warp as wp

from .newton_contact_pose_track import drain, record, collect
from . import newton_contact_accumulator_substeps as substeps
from . import newton_contact_accumulator_points as points
from .newton_contact_accumulator_records import PairSubstepForces
from .newton_contact_accumulator_schema import (
    SUBSTEP_RECORD_ORDER, SUBSTEP_SPECS,
)
from .newton_contact_accumulator_substep_staging import SubstepForceStaging


class SubstepCaptureMixin:
    """Generate pair-substep records without per-substep host sync."""

    def _post_twists(self, before, after):
        if not self.capture_substeps:
            return None
        post = getattr(after, "body_qd", None)
        if getattr(post, "shape", None) != before.body_qd.shape:
            raise ValueError("expected matching post-step body_qd")
        return post

    def _allocate_substeps(self):
        self._substep_arrays = {
            name: wp.zeros(self.substep_force_capacity, dtype=dtype,
                           device=self.device)
            for name, dtype, _fill in SUBSTEP_SPECS}
        self._substep_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        self._substep_order = wp.zeros(
            self.substep_force_capacity, dtype=wp.int32, device=self.device)
        self._substep_start = wp.zeros(
            1, dtype=wp.float64, device=self.device)
        self._substep_sample = wp.full(
            1, -1, dtype=wp.int32, device=self.device)
        self._substep_overflow = wp.zeros(
            1, dtype=wp.int32, device=self.device)
        self._substep_staging = SubstepForceStaging(
            self.device, self.substep_force_capacity)
        self._points = points.allocate(self)

    def _seek_substeps(self, time_s, sample_index):
        if self.tolerate_invalid:
            self._interval_origin = float(time_s)
        self._substep_start.fill_(float(time_s))
        self._substep_sample.fill_(int(sample_index))

    def _reset_substeps(self):
        self._interval_origin = 0.
        if self._frames is not None:
            self._frames.zero_()
        if self._endpoints is not None:
            self._endpoints[0].zero_()
        self._points.size.zero_()
        self._points.durations.zero_()
        self._substep_count.zero_()
        self._substep_overflow.zero_()
        self._substep_start.zero_()
        self._substep_sample.fill_(-1)

    def _record_substep_pairs(self, contacts, state, dt):
        record(self, state.body_q)
        wp.launch(
            substeps.record_substep_pairs, dim=self.pair_capacity,
            inputs=[
                contacts.rigid_contact_max,
                self.current_substep, self._drain_arrays["capture_sequence"],
                contacts.rigid_contact_count,
                self._substep_sample, self._substep_start, wp.float64(dt),
                contacts.rigid_contact_shape0, contacts.rigid_contact_shape1,
                contacts.rigid_contact_point0, contacts.rigid_contact_point1,
                contacts.rigid_contact_normal, contacts.force,
                self.shape_body, self.shape_world,
                state.body_q, state.body_qd, self.first_row,
                self._substep_impulse, *self._motion,
                self.substep_force_capacity, self._substep_count,
                self._substep_overflow,
                *(self._substep_arrays[name]
                  for name in SUBSTEP_RECORD_ORDER),
                self._substep_order,
            ],
            device=self.device,
        )

    def _drain_substeps(self, steps):
        if not self.capture_substeps:
            return None
        count = int(wp.to_torch(self._substep_count).item())
        overflow = bool(int(wp.to_torch(self._substep_overflow).item()))
        if overflow:
            return PairSubstepForces({}, True, count, count)
        evidence = points.drain(self._points, steps, self._faces)
        collect(self, steps, evidence)
        drain(self._frames, steps, evidence)
        return self._records(count, evidence)

    def _records(self, count, evidence):
        if count == 0:
            return _empty(self, evidence)
        arrays = self._substep_staging.drain(
            self._substep_arrays, count, self._substep_order,
            self._drain_arrays["capture_sequence"])
        arrays = {name: values.copy() for name, values in arrays.items()}
        if self.tolerate_invalid:
            ends = self._interval_origin + evidence["duration_s"].cumsum()
            arrays["substep_time_s"] = ends[arrays["substep_index"]]
        return PairSubstepForces(
            arrays, False, int(arrays["sequence"].min()),
            int(arrays["sequence"].max()), evidence)

    def _close_substeps(self):
        self._endpoints = None
        self._frames = None
        self._points = points.PointTable()
        self._substep_staging = None


def _empty(owner, evidence):
    return PairSubstepForces({
        name: owner._substep_staging.host_arrays[name][:0].copy()
        for name, _dtype, _fill in SUBSTEP_SPECS}, contact_points=evidence)
