"""Launch the ordered stages of a solved pair capture."""
import warp as wp

from . import newton_contact_accumulator_kernels as kernels
from .newton_contact_accumulator_schema import INVALID_NORMAL_FIELDS
from .newton_contact_inactivity import launch_evidence

_NEXT_DEVICE_SUBSTEP = -1


class CaptureLaunchMixin:
    def _launch_begin(self, contacts, substep_index, dt, evidence):
        view = launch_evidence(
            evidence, self.device, contacts.rigid_contact_max)
        clock = (_NEXT_DEVICE_SUBSTEP
                 if substep_index is None else substep_index)
        wp.launch(
            kernels.begin_pair_capture, dim=self.pair_capacity,
            inputs=[contacts.rigid_contact_max, wp.float64(dt), clock,
                    self._points, contacts.rigid_contact_count,
                    self.first_row, self.first_positive_row,
                    self.pair_capacity, view],
            outputs=[*(self._drain_arrays[name] for name in (
                "substep_count", "capture_sequence", "duration_s")),
                self.current_substep, self._substep_impulse, *self._motion],
            device=self.device,
        )

        return view

    def _launch_rows(self, contacts, state_pre, dt, evidence, post):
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
            self.body_com,
            evidence,
            self._points, post,
        ]
        outputs = [
            arrays["world"], arrays["shape0"], arrays["shape1"],
            *self._motion, self.first_positive_row,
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
            self.mask_words, self._substep_impulse, *self._motion,
        ]
        outputs = [
            arrays["normal_impulse_ns"], arrays["tangential_impulse_ns"],
            arrays["work_j"], arrays["weighted_speeds"],
            arrays["slip_distance_m"],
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
