"""Device-resident acoustic summaries aggregated by canonical shape pair."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterator

import warp as wp

from . import newton_contact_accumulator_kernels as kernels
from . import newton_contact_accumulator_staging as staging

Point = tuple[float, float, float]


@dataclass(frozen=True)
class PairAcousticSummary:
    """One canonical unordered pair accumulated over a control-step batch."""

    world: int
    shape0: int
    shape1: int
    substep_count: int
    occupied_substeps: int
    first_occupied_substep: int
    last_occupied_substep: int
    longest_absent_substeps: int
    normal_impulse_ns: float
    tangential_impulse_ns: Point
    friction_work_j: float
    slip_distance_m: float
    first_closing_speed_m_s: float
    first_midpoint_world_m: Point
    first_normal_a_to_b: Point


@dataclass(frozen=True)
class PairAcousticDrain:
    """Immutable destructive CPU drain, including explicit overflow state.

    Sequence bounds count covered substeps, including sparse gaps.
    """

    summaries: tuple[PairAcousticSummary, ...]
    substep_count: int
    time_s: float
    duration_s: float
    overflowed: bool
    dropped_contact_rows: int
    first_sequence: int
    last_sequence: int

    def __iter__(self) -> Iterator[PairAcousticSummary]:
        return iter(self.summaries)

    def __len__(self) -> int:
        return len(self.summaries)

    def __getitem__(self, index):
        return self.summaries[index]


class PairAcousticAccumulator:
    """Accumulate solved contacts without host work until a summary drain."""

    def __init__(self, device, pair_capacity: int):
        if not isinstance(pair_capacity, int) or pair_capacity <= 0:
            raise ValueError("pair_capacity must be a positive integer")
        self.device = wp.get_device(device)
        self.pair_capacity = pair_capacity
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
            for name, dtype, count in kernels.DRAIN_SPECS
        }
        self._arrays = {
            name: wp.full(
                self.pair_capacity, fill, dtype=dtype, device=self.device)
            for name, dtype, fill in kernels.PAIR_SPECS
        }
        self.first_row = wp.zeros(
            self.pair_capacity, dtype=wp.int32, device=self.device)
        self.states = wp.zeros(
            self.pair_capacity, dtype=wp.int32, device=self.device)
        self.current_substep = wp.zeros(
            1, dtype=wp.int32, device=self.device)
        self._next_substep = None
        self._staging = (
            staging.PinnedPairStaging(self.device, self.pair_capacity)
            if self.device.is_cuda else None
        )

    def capture(self, contacts, state_pre, substep_index, dt):
        """Capture at a strictly increasing sparse index until drain/reset.

        Graph replay advances the captured launch from the device horizon.
        """
        if not self.ready:
            raise RuntimeError("acoustic pair accumulator is not bound")
        _checked_dt(dt)
        _checked_substep_index(substep_index)
        if (self._next_substep is not None
                and substep_index <= self._next_substep):
            raise ValueError(
                "substep_index must strictly increase within a drain; "
                "drain or reset before restarting at zero")
        _checked_contacts(contacts)
        _checked_state(state_pre)
        self._launch_begin(contacts, substep_index, dt)
        self._launch_rows(contacts, state_pre, dt)
        self._launch_finish(contacts, state_pre)
        self._next_substep = substep_index

    def _launch_begin(self, contacts, substep_index, dt):
        wp.launch(
            kernels.begin_pair_capture, dim=self.pair_capacity,
            inputs=[contacts.rigid_contact_max, dt, substep_index,
                    self.first_row],
            outputs=[*(self._drain_arrays[name] for name in (
                "substep_count", "capture_sequence", "duration_s")),
                self.current_substep],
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
        ]
        outputs = [
            arrays["world"], arrays["shape0"], arrays["shape1"],
            arrays["normal_impulse_ns"], arrays["tangential_impulse_ns"],
            arrays["friction_work_j"], arrays["slip_distance_m"],
        ]
        wp.launch(
            kernels.accumulate_pair_rows,
            dim=contacts.rigid_contact_max,
            inputs=inputs, outputs=outputs, device=self.device,
        )

    def _launch_finish(self, contacts, state_pre):
        arrays = self._arrays
        inputs = [
            contacts.rigid_contact_max, self.current_substep,
            contacts.rigid_contact_count, contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1, contacts.rigid_contact_point0,
            contacts.rigid_contact_point1, contacts.rigid_contact_normal,
            contacts.force, self.shape_body, self.shape_world,
            state_pre.body_q, state_pre.body_qd, self.first_row,
        ]
        outputs = [
            arrays["first_occupied"], arrays["last_occupied"],
            arrays["occupied_substeps"], arrays["longest_absent_substeps"],
            arrays["first_closing_speed_m_s"],
            arrays["first_midpoint_world_m"], arrays["first_normal_a_to_b"],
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
        views = self._read_buffers()
        count = int(views["substep_count"][0])
        duration = float(views["duration_s"][0])
        clock = duration if time_s is None else float(time_s)
        summaries = tuple(
            _summary(views, i, count) for i in range(self.pair_capacity)
            if int(views["shape0"][i]) >= 0
        )
        sequence = int(views["capture_sequence"][0])
        drain = PairAcousticDrain(
            summaries, count, clock, duration,
            bool(int(views["overflowed"][0])),
            int(views["dropped_contact_rows"][0]),
            sequence - max(count - 1, 0), sequence,
        )
        self.reset()
        return drain

    def read_acoustic_summary(self, time_s=None) -> PairAcousticDrain:
        """Production-facing alias for the control-step summary drain."""
        return self.read_summary(time_s)

    def _read_buffers(self):
        if self._staging is not None:
            return self._staging.drain(
                self._arrays, self._drain_arrays,
                wp.get_stream(self.device),
            )
        views = {name: _cpu(array)
                 for name, array in self._drain_arrays.items()}
        views.update({name: _cpu(array)
                      for name, array in self._arrays.items()})
        return views

    def reset(self):
        """Clear all device state while retaining fixed allocations."""
        for array in self._drain_arrays.values():
            array.zero_()
        for name, dtype, fill in kernels.PAIR_SPECS:
            _reset_array(self._arrays[name], dtype, fill)
        self.first_row.zero_()
        self.states.zero_()
        self.current_substep.zero_()
        self._next_substep = None

    def close(self):
        """Release pinned staging and mark the accumulator unusable."""
        staging.close_staging(self._staging)
        self._staging = None
        self.ready = False


def _checked_dt(dt):
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("acoustic pair capture needs a positive substep")


def _checked_substep_index(substep_index):
    if not isinstance(substep_index, int) or substep_index < 0:
        raise ValueError("substep_index must be a non-negative integer")


def _checked_contacts(contacts):
    if contacts is None or contacts.force is None:
        raise RuntimeError("acoustic pair capture needs solved contact forces")


def _checked_state(state_pre):
    if state_pre is None or state_pre.body_qd is None:
        raise RuntimeError("acoustic pair capture needs pre-step velocities")


def _checked_time(time_s):
    if time_s is not None and (not math.isfinite(time_s) or time_s < 0.0):
        raise ValueError("time_s must be finite and non-negative")


def _reset_array(array, dtype, fill):
    if dtype is wp.int32 and fill == -1:
        array.fill_(-1)
    else:
        array.zero_()


def _cpu(array):
    return wp.to_torch(array).detach().cpu().numpy()


def _point(values):
    return tuple(float(value) for value in values)


def _summary(views, index, substep_count):
    first = int(views["first_occupied"][index])
    last = int(views["last_occupied"][index])
    longest = max(
        int(views["longest_absent_substeps"][index]), first,
        substep_count - 1 - last,
    )
    return PairAcousticSummary(
        int(views["world"][index]), int(views["shape0"][index]),
        int(views["shape1"][index]), substep_count,
        int(views["occupied_substeps"][index]),
        int(views["first_occupied"][index]),
        last, longest,
        float(views["normal_impulse_ns"][index]),
        _point(views["tangential_impulse_ns"][index]),
        float(views["friction_work_j"][index]),
        float(views["slip_distance_m"][index]),
        float(views["first_closing_speed_m_s"][index]),
        _point(views["first_midpoint_world_m"][index]),
        _point(views["first_normal_a_to_b"][index]),
    )
