"""Device-resident acoustic summaries aggregated by canonical shape pair."""
from __future__ import annotations

import warp as wp

from . import newton_contact_accumulator_kernels as kernels
from . import newton_contact_accumulator_staging as staging
from .newton_contact_accumulator_records import (
    PairAcousticDrain, PairAcousticSummary, PairImpactRun, Point,
    impact_run, invalid_normal, summary,
)
from .newton_contact_accumulator_validation import (
    capacity as _capacity, checked_dt as _checked_dt,
    checked_inputs as _checked_inputs, checked_sequence as _checked_sequence,
    checked_substep_index as _checked_substep_index,
    checked_time as _checked_time, cpu as _cpu,
    reset_array as _reset_array,
)
from .newton_contact_accumulator_schema import INVALID_NORMAL_FIELDS
from .newton_contact_accumulator_substep_capture import SubstepCaptureMixin
from . import newton_contact_accumulator_run_drain as run_drain

_NEXT_DEVICE_SUBSTEP = -1


class PairAcousticAccumulator(SubstepCaptureMixin):
    """Accumulate solved contacts without host work until a summary drain."""

    def __init__(self, device, pair_capacity: int,
                 occupancy_substep_capacity: int = 256,
                 impact_run_capacity: int = 4096, *,
                 capture_substeps: bool = False,
                 substep_force_capacity: int = 262144):
        _capacity(pair_capacity, "pair_capacity")
        _capacity(occupancy_substep_capacity, "occupancy_substep_capacity")
        _capacity(impact_run_capacity, "impact_run_capacity")
        _capacity(substep_force_capacity, "substep_force_capacity")
        if not isinstance(capture_substeps, bool):
            raise ValueError("capture_substeps must be a bool")
        self.device = wp.get_device(device)
        self.pair_capacity = pair_capacity
        self.impact_run_capacity = impact_run_capacity
        self.capture_substeps = capture_substeps
        self.substep_force_capacity = substep_force_capacity
        self.occupancy_substep_capacity = occupancy_substep_capacity
        self.mask_words = 8
        if occupancy_substep_capacity > 256:
            raise ValueError("occupancy mask capacity cannot exceed 256")
        self.ready = False
        self._allocate()
        wp.load_module(module=kernels.__name__, device=self.device)
        wp.load_module(module=staging.__name__, device=self.device)

    def bind(self, model):
        """Bind shape-to-body and shape-to-world identity maps once."""
        if model.shape_body is None or model.shape_world is None:
            raise RuntimeError("acoustic pair accumulator needs shape maps")
        self.shape_body = model.shape_body
        self.shape_world = model.shape_world
        self.ready = True

    def _allocate(self):
        self._drain_arrays = {
            name: wp.zeros(count, dtype=dtype, device=self.device)
            for name, dtype, count in kernels.DRAIN_SPECS}
        self._arrays = {
            name: wp.full(self.pair_capacity, fill, dtype=dtype,
                          device=self.device)
            for name, dtype, fill in kernels.PAIR_SPECS}
        self.first_row = wp.zeros(self.pair_capacity, dtype=wp.int32,
                                  device=self.device)
        self.first_positive_row = wp.zeros(
            self.pair_capacity, dtype=wp.int32, device=self.device)
        self.states = wp.zeros(self.pair_capacity, dtype=wp.int32,
                               device=self.device)
        self.current_substep = wp.zeros(1, dtype=wp.int32,
                                        device=self.device)
        self._substep_impulse = wp.zeros(
            self.pair_capacity, dtype=wp.float32, device=self.device)
        self._run_arrays = {
            name: wp.full(self.impact_run_capacity, fill, dtype=dtype,
                          device=self.device)
            for name, dtype, fill in kernels.RUN_SPECS}
        self._run_scratch = {
            name: wp.full(self.pair_capacity, fill, dtype=dtype,
                          device=self.device)
            for name, dtype, fill in kernels.RUN_SCRATCH_SPECS}
        self._run_states = wp.zeros(
            self.impact_run_capacity, dtype=wp.int32, device=self.device)
        self._run_indices = wp.full(
            1, 0, dtype=wp.int32, device=self.device)
        self._next_substep = None
        self._staging = (
            staging.PinnedPairStaging(
                self.device, self.pair_capacity, self.impact_run_capacity)
            if self.device.is_cuda else None
        )
        if self.capture_substeps:
            try:
                self._allocate_substeps()
            except (MemoryError, RuntimeError) as error:
                raise RuntimeError(
                    "substep force capacity allocation failed; reduce "
                    "substep_force_capacity") from error

    def capture(self, contacts, state_pre, substep_index=None, dt=0.0):
        """Capture the next device substep or an explicit sparse index."""
        if not self.ready:
            raise RuntimeError("acoustic pair accumulator is not bound")
        _checked_dt(dt)
        if substep_index is not None:
            _checked_substep_index(substep_index)
            _checked_sequence(substep_index, self._next_substep,
                              self.occupancy_substep_capacity)
        _checked_inputs(contacts, state_pre)
        self._launch_begin(contacts, substep_index, dt)
        self._launch_rows(contacts, state_pre, dt)
        if self.capture_substeps:
            self._capture_substeps(contacts, state_pre, substep_index, dt)
        self._launch_finish(contacts, state_pre, dt)
        self._next_substep = substep_index

    def seek(self, time_s, sample_index):
        """Set the exact control-interval start clock without device sync."""
        _checked_time(time_s)
        if isinstance(sample_index, bool) or sample_index < 0:
            raise ValueError("sample_index must be a non-negative integer")
        self._seek_substeps(time_s, sample_index)

    def _launch_begin(self, contacts, substep_index, dt):
        clock = (_NEXT_DEVICE_SUBSTEP
                 if substep_index is None else substep_index)
        wp.launch(
            kernels.begin_pair_capture, dim=self.pair_capacity,
            inputs=[contacts.rigid_contact_max, dt, clock,
                    self.first_row, self.first_positive_row,
                    self.pair_capacity],
            outputs=[*(self._drain_arrays[name] for name in (
                "substep_count", "capture_sequence", "duration_s")),
                self.current_substep, self._substep_impulse],
            device=self.device,
        )

    def _launch_rows(self, contacts, state_pre, dt):
        arrays = self._arrays
        inputs = [
            contacts.rigid_contact_count, contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1, contacts.rigid_contact_point0,
            contacts.rigid_contact_point1, contacts.rigid_contact_normal,
            contacts.force, self.shape_body, self.shape_world,
            state_pre.body_q, state_pre.body_qd, self.pair_capacity, dt,
            self.states, self.first_row, self._drain_arrays["overflowed"],
            self._drain_arrays["dropped_contact_rows"],
            self._substep_impulse,
            *(self._drain_arrays[name] for name in INVALID_NORMAL_FIELDS),
        ]
        outputs = [
            arrays["world"], arrays["shape0"], arrays["shape1"],
            arrays["normal_impulse_ns"], arrays["tangential_impulse_ns"],
            arrays["friction_work_j"], arrays["slip_distance_m"],
            self.first_positive_row,
        ]
        wp.launch(
            kernels.accumulate_pair_rows,
            dim=contacts.rigid_contact_max,
            inputs=inputs, outputs=outputs, device=self.device,
        )

    def _launch_finish(self, contacts, state_pre, dt):
        arrays = self._arrays
        inputs = [
            contacts.rigid_contact_max, self.impact_run_capacity,
            self.current_substep,
            contacts.rigid_contact_count, contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1, contacts.rigid_contact_point0,
            contacts.rigid_contact_point1, contacts.rigid_contact_normal,
            contacts.force, self.shape_body, self.shape_world,
            state_pre.body_q, state_pre.body_qd, self.first_row,
            self.first_positive_row, dt,
            self.mask_words, self._substep_impulse,
        ]
        outputs = [
            arrays["first_occupied"], arrays["last_occupied"],
            arrays["occupied_substeps"], arrays["longest_absent_substeps"],
            arrays["first_closing_speed_m_s"],
            arrays["first_midpoint_world_m"], arrays["first_normal_a_to_b"],
            *(arrays[f"occupancy_word_{index}"] for index in range(8)),
            *(arrays[name] for name in ("world", "shape0", "shape1")),
            *(self._run_scratch[name]
              for name in ("active_substep", "first_positive_substep",
                           "first_positive_normal_impulse_ns",
                           "first_positive_closing_speed_m_s",
                            "midpoint_world_m", "normal_a_to_b",
                            "peak_substep_normal_impulse_ns",
                            "peak_substep_index", "rise_normal_impulse_ns",
                            "peak_normal_force_n",
                            "positive_run_impulse_ns",
                            "post_peak_relative_velocity_m_s",
                            "post_peak_relative_angular_velocity_rad_s")),
            self._run_states, self._run_indices,
            *(self._run_arrays[name] for name in kernels.RUN_FIELDS),
            self._drain_arrays["overflowed"],
            self._drain_arrays["dropped_impact_runs"],
        ]
        wp.launch(
            kernels.finish_pair_capture, dim=self.pair_capacity,
            inputs=inputs, outputs=outputs, device=self.device,
        )

    def read_summary(self, time_s=None) -> PairAcousticDrain:
        """Destructively copy summaries to CPU and reset the fixed table."""
        if not self.ready:
            raise RuntimeError("acoustic pair accumulator is not bound")
        _checked_time(time_s)
        staging.check_drain_capture(self.device)
        run_drain.finalize_runs(self)
        views = self._read_buffers()
        count = int(views["substep_count"][0])
        self._checked_occupancy_count(count)
        duration = float(views["duration_s"][0])
        clock = duration if time_s is None else float(time_s)
        summaries = tuple(
            summary(views, i, count) for i in range(self.pair_capacity)
            if int(views["shape0"][i]) >= 0
        )
        sequence = int(views["capture_sequence"][0])
        drain = PairAcousticDrain(
            summaries, count, clock, duration,
            bool(int(views["overflowed"][0])),
            int(views["dropped_contact_rows"][0]),
            sequence - max(count - 1, 0), sequence,
            tuple(impact_run(views, i, duration / max(count, 1))
                  for i in range(int(views["impact_run_count"][0]))),
            int(views["dropped_impact_runs"][0]),
            **invalid_normal(views),
        )
        drain = PairAcousticDrain(**{
            **drain.__dict__, "substep_forces": self._drain_substeps()})
        self.reset()
        return drain

    def _checked_occupancy_count(self, count):
        if count > self.occupancy_substep_capacity:
            self.reset()
            raise ValueError(
                "implicit device clock exceeds occupancy_substep_capacity "
                f"({self.occupancy_substep_capacity}); accumulator reset")

    def read_acoustic_summary(self, time_s=None) -> PairAcousticDrain:
        return self.read_summary(time_s)

    def _read_buffers(self):
        if self._staging is not None:
            return self._staging.drain(
                self._arrays, self._drain_arrays,
                wp.get_stream(self.device), self._run_arrays)
        views = {name: _cpu(array)
                 for name, array in self._drain_arrays.items()}
        views.update({name: _cpu(array)
                      for name, array in self._arrays.items()})
        views.update(run_drain.run_views(self))
        return views

    def reset(self):
        self._reset_buffers()
        self._reset_scratch()
        self._next_substep = None

    def _reset_buffers(self):
        for name, dtype, fill in kernels.DRAIN_SPECS:
            _reset_array(self._drain_arrays[name], dtype, fill)
        for name in INVALID_NORMAL_FIELDS[1:5]:
            _reset_array(self._drain_arrays[name], wp.int32, -1)
        for name, dtype, fill in kernels.PAIR_SPECS:
            _reset_array(self._arrays[name], dtype, fill)
        self.first_row.zero_()
        self.first_positive_row.zero_()
        self.states.zero_()
        self.current_substep.zero_()
        self._substep_impulse.zero_()
        if self.capture_substeps:
            self._reset_substeps()

    def _reset_scratch(self):
        for name, dtype, fill in kernels.RUN_SPECS:
            _reset_array(self._run_arrays[name], dtype, fill)
        for name, dtype, fill in kernels.RUN_SCRATCH_SPECS:
            _reset_array(self._run_scratch[name], dtype, fill)
        self._run_states.zero_()
        self._run_indices.zero_()

    def close(self):
        staging.close_staging(self._staging)
        self._staging = None
        if self.capture_substeps:
            self._close_substeps()
        self.ready = False
