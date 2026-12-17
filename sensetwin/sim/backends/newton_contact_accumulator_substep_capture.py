"""Opt-in bounded device capture and one-transfer drain for pair substeps."""
from __future__ import annotations

import warp as wp

from . import newton_contact_accumulator_substeps as substeps
from .newton_contact_accumulator_records import PairSubstepForces
from .newton_contact_accumulator_schema import (
    SUBSTEP_RECORD_ORDER, SUBSTEP_SPECS,
)
from .newton_contact_accumulator_substep_staging import SubstepForceStaging

_SCRATCH = {"normal": wp.float32, "tangent": wp.vec3,
            "work": wp.float32, "slip": wp.float32}


class SubstepCaptureMixin:
    """Generate pair-substep records without per-substep host sync."""

    def _allocate_substeps(self):
        self._substep_arrays = {
            name: wp.zeros(self.substep_force_capacity, dtype=dtype,
                           device=self.device)
            for name, dtype, _fill in SUBSTEP_SPECS}
        self._substep_scratch = {
            name: wp.zeros(self.pair_capacity, dtype=dtype,
                           device=self.device)
            for name, dtype in _SCRATCH.items()}
        self._substep_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        self._substep_order = wp.zeros(
            self.substep_force_capacity, dtype=wp.int32, device=self.device)
        self._substep_start = wp.zeros(
            1, dtype=wp.float64, device=self.device)
        self._substep_sample = wp.full(
            1, -1, dtype=wp.int32, device=self.device)
        self._substep_overflow = wp.zeros(1, dtype=wp.int32, device=self.device)
        self._substep_staging = SubstepForceStaging(
            self.device, self.substep_force_capacity)

    def _seek_substeps(self, time_s, sample_index):
        self._substep_start.fill_(float(time_s))
        self._substep_sample.fill_(int(sample_index))

    def _reset_substeps(self):
        self._substep_count.zero_()
        self._substep_overflow.zero_()
        self._substep_start.zero_()
        self._substep_sample.fill_(-1)

    def _capture_substeps(self, contacts, state, substep_index, dt):
        self._clear_substep_values()
        self._accumulate_substep_rows(contacts, state, dt)
        self._record_substep_pairs(contacts, state, substep_index, dt)

    def _clear_substep_values(self):
        wp.launch(
            substeps.clear_substep_pair_values, dim=self.pair_capacity,
            inputs=list(self._substep_scratch.values()), device=self.device,
        )

    def _accumulate_substep_rows(self, contacts, state, dt):
        wp.launch(
            substeps.accumulate_substep_rows,
            dim=contacts.rigid_contact_max,
            inputs=[
                contacts.rigid_contact_count, contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1, contacts.rigid_contact_point0,
                contacts.rigid_contact_point1, contacts.rigid_contact_normal,
                contacts.force, self.shape_body, self.shape_world,
                state.body_q, state.body_qd, self.pair_capacity, dt,
                self.states, *(self._arrays[name] for name in (
                    "world", "shape0", "shape1")),
                *self._substep_scratch.values(),
            ],
            device=self.device,
        )

    def _record_substep_pairs(self, contacts, state, substep_index, dt):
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
                *self._substep_scratch.values(),
                self.substep_force_capacity, self._substep_count,
                self._substep_overflow,
                *(self._substep_arrays[name]
                  for name in SUBSTEP_RECORD_ORDER),
                self._substep_order,
            ],
            device=self.device,
        )

    def _drain_substeps(self):
        if not self.capture_substeps:
            return None
        count = int(wp.to_torch(self._substep_count).item())
        overflow = bool(int(wp.to_torch(self._substep_overflow).item()))
        if overflow or count == 0:
            return _empty_or_overflow(self, count, overflow)
        arrays = self._substep_staging.drain(
            self._substep_arrays, count, self._substep_order,
            self._drain_arrays["capture_sequence"])
        return PairSubstepForces(
            {name: values.copy() for name, values in arrays.items()},
            False, int(arrays["sequence"].min()),
            int(arrays["sequence"].max()))

    def _close_substeps(self):
        self._substep_staging = None


def _empty_or_overflow(owner, count, overflow):
    if overflow:
        return PairSubstepForces({}, True, count, count)
    return PairSubstepForces({
        name: owner._substep_staging.host_arrays[name][:0].copy()
        for name, _dtype, _fill in SUBSTEP_SPECS})
