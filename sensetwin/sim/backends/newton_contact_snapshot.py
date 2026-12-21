"""Device-resident latest solved contacts, drained at control-step end."""
from __future__ import annotations

import copy

import warp as wp

from sensetwin.sim.upstream import resolve_symbol
from . import newton_contact_snapshot_kernels as snapshot_kernels
from .newton_contact_accumulator import PairAcousticAccumulator
from .newton_contact_inactivity import solver_evidence
from .newton_contact_interval import check_mode
from .newton_contact_snapshot_records import (
    Point, ControlContactSample, ControlBodyPose, ControlContactBatch,
    checked_capture as _checked_capture,
    _checked_clock, _sample, _contact_body_ids, _pose,
)

_CONTACT_SPECS = snapshot_kernels.CONTACT_SPECS
_CONTACT_FIELDS = snapshot_kernels.CONTACT_FIELDS


class LatestContactRecorder:
    """Keep only the latest solved substep until the next CPU drain."""

    def __init__(self, manager=None, event=None, summary_capacity=4096,
                 impact_run_capacity=4096, *, capture_substeps=False,
                 substep_force_capacity=262144, tolerate_invalid=False):
        check_mode(tolerate_invalid, capture_substeps)
        self.tolerate_invalid = tolerate_invalid
        self._manager = manager or resolve_symbol("NewtonManager")[0]
        existing = getattr(self._manager, "automatic_contact_recorder", None)
        if existing is not None:
            raise RuntimeError("contact recorder already installed")
        event = event or resolve_symbol("PhysicsEvent")[0]
        self.summary_capacity = summary_capacity
        self.impact_run_capacity = impact_run_capacity
        self.capture_substeps = capture_substeps
        self.substep_force_capacity = substep_force_capacity
        self.handle = self._manager.register_callback(
            self._ready, event=event.PHYSICS_READY)
        self.ready = False
        self._acoustic_accumulator = None
        self.solved = None
        self._manager.automatic_contact_recorder = self

    def bind_ready(self):
        """Bind once Newton has allocated its solved contact buffer."""
        if self.ready:
            return True
        contacts = getattr(self._manager, "_contacts", None)
        if contacts is None:
            return False
        self.bind(self._manager.get_model(), contacts.rigid_contact_max)
        return True

    def _ready(self, payload=None):
        contacts = getattr(self._manager, "_contacts", None)
        if contacts is not None:
            self.bind(self._manager.get_model(), contacts.rigid_contact_max)

    def bind(self, model, contact_max: int):
        if not isinstance(contact_max, int) or contact_max <= 0:
            raise ValueError("contact_max must be a positive integer")
        self.ready = False
        self.device = wp.get_device(model.device)
        self.capacity = contact_max
        self._bind_identity(model)
        snapshot_kernels.close_staging(getattr(self, "_staging", None))
        self._close_acoustic()
        self._allocate(model.body_count)
        self._acoustic_accumulator = PairAcousticAccumulator(
            self.device, self.summary_capacity,
            impact_run_capacity=self.impact_run_capacity,
            capture_substeps=self.capture_substeps,
            substep_force_capacity=self.substep_force_capacity,
            tolerate_invalid=self.tolerate_invalid)
        self._acoustic_accumulator.bind(
            model, self._manager, latest=self._arrays["shape0"])
        from newton import Contacts
        self.solved = Contacts(
            rigid_contact_max=self.capacity, soft_contact_max=0,
            device=self.device, requested_attributes={"force"},
        )
        self.ready = True
        wp.load_module(module=snapshot_kernels.__name__, device=self.device)

    def _bind_identity(self, model):
        if (model.shape_body is None or model.shape_world is None
                or model.body_world is None):
            raise RuntimeError("contact snapshot needs body/shape maps")
        self.shape_labels = tuple(str(label) for label in model.shape_label)
        self.body_labels = tuple(str(label) for label in model.body_label)
        self.shape_body = model.shape_body
        self.shape_world = model.shape_world
        self.body_world = model.body_world
        self._shape_body_cpu = tuple(map(int, _cpu(self.shape_body)))
        self._shape_world_cpu = tuple(map(int, _cpu(self.shape_world)))
        self._body_world_cpu = tuple(map(int, _cpu(self.body_world)))

    def _allocate(self, body_count: int):
        self._claims = snapshot_kernels.claim_buffer(self)
        self.count = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.capture_sequence = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.contact_body_q = wp.zeros(
            body_count, dtype=wp.transform, device=self.device)
        self.contact_body_qd = wp.zeros(
            body_count, dtype=wp.spatial_vector, device=self.device)
        self._arrays = {
            name: wp.full(self.capacity, fill, dtype=dtype, device=self.device)
            for name, dtype, fill in _CONTACT_SPECS
        }
        self._staging = (
            snapshot_kernels.PinnedContactStaging(
                self.device, self.capacity, body_count)
            if self.device.is_cuda else None
        )
        self._reset_metadata()

    def _reset_metadata(self):
        self.sample_index = 0
        self._pre_step_source = None
        self._pre_step_state = None

    def preserve_pre_step(self, state_pre):
        """Keep pre-solve poses in a persistent graph-safe device buffer."""
        if not self.ready:
            return
        wp.copy(self.contact_body_q, state_pre.body_q)
        wp.copy(self.contact_body_qd, state_pre.body_qd)
        self._pre_step_source = state_pre.body_q
        self._pre_step_state = copy.copy(state_pre)
        self._pre_step_state.body_q = self.contact_body_q
        self._pre_step_state.body_qd = self.contact_body_qd

    def capture(self, contacts, state_pre, dt, **capture_options):
        """Refresh the device snapshot after one solved solver substep."""
        if not self.ready:
            return
        _checked_capture(contacts, state_pre, dt)
        if state_pre.body_q is not self.contact_body_q:
            wp.copy(self.contact_body_q, state_pre.body_q)
            wp.copy(self.contact_body_qd, state_pre.body_qd)
        self._launch(contacts, capture_options.get("evidence"))
        self._acoustic_accumulator.capture(
            contacts, state_pre, None, dt, **capture_options)

    def _launch(self, contacts, evidence):
        inputs = [
            self.capture_sequence,
            contacts.rigid_contact_count, contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1, contacts.rigid_contact_point0,
            contacts.rigid_contact_point1, contacts.rigid_contact_normal,
            contacts.force, self.shape_body, self.shape_world,
            self.contact_body_q, self.count, getattr(evidence, "claims", None),
        ]
        outputs = [self._arrays[name] for name in _CONTACT_FIELDS]
        wp.launch(
            snapshot_kernels.capture_latest_contacts,
            dim=self.capacity, inputs=inputs, outputs=outputs,
            device=self.device,
        )

    def read(self, manager, time_s, duration_s) -> ControlContactBatch:
        """Copy the latest snapshot and sample event poses at control end."""
        if not self.ready:
            raise RuntimeError("contact snapshot recorder is not ready")
        _checked_clock(time_s, duration_s)
        snapshot_kernels.check_drain_capture(self.device)
        count, sequence, poses, event_q, arrays = self._read_buffers(
            self._manager)
        if not 0 <= count <= self.capacity:
            raise RuntimeError("contact snapshot exceeds its capacity")
        samples = tuple(
            _sample(arrays, i) for i in range(self.capacity)
            if int(arrays["shape0"][i]) >= 0
        )
        batch = self._batch(
            samples, sequence, poses, event_q, time_s, duration_s)
        self.sample_index += 1
        return batch

    def read_acoustic_summary(self, time_s):
        """Drain this control interval's pair summary outside CUDA Graph."""
        if not self.ready:
            raise RuntimeError("contact snapshot recorder is not ready")
        return self._acoustic_accumulator.read_acoustic_summary(time_s)

    def seek_acoustic_clock(self, time_s, sample_index):
        """Anchor the next control interval before its first solver substep."""
        if self._acoustic_accumulator is not None:
            self._acoustic_accumulator.seek(time_s, sample_index)

    def _read_buffers(self, manager):
        state = manager.get_state_0()
        if state is None:
            raise RuntimeError("contact snapshot needs control-end body poses")
        if self._staging is not None:
            views = self._staging.drain(
                self.count, self._arrays, self.capture_sequence,
                self.contact_body_q, state.body_q, wp.get_stream(self.device),
            )
            return (
                int(views["count"][0]), int(views["sequence"][0]),
                views["contact_q"], views["event_q"],
                {name: views[name] for name in _CONTACT_FIELDS},
            )
        return (
            int(_cpu(self.count)[0]), int(_cpu(self.capture_sequence)[0]),
            _cpu(self.contact_body_q), _cpu(state.body_q),
            {name: _cpu(array) for name, array in self._arrays.items()},
        )

    def _batch(self, samples, sequence, contact_q, event_q, time_s,
               duration_s):
        body_world = self._body_world_cpu
        body_ids = _contact_body_ids(samples)
        contact_poses = tuple(
            _pose(contact_q, body, body_world) for body in body_ids)
        bodies = range(len(self.body_labels))
        event_poses = tuple(_pose(event_q, b, body_world) for b in bodies)
        return ControlContactBatch(
            self.sample_index, sequence, float(time_s), float(duration_s),
            samples, contact_poses, event_poses, self.shape_labels,
            self.body_labels, self._shape_body_cpu,
            self._shape_world_cpu, body_world,
        )

    def reset(self):
        self.count.zero_()
        self.capture_sequence.zero_()
        self.contact_body_q.zero_()
        self.contact_body_qd.zero_()
        self._reset_metadata()
        if self._acoustic_accumulator is not None:
            self._acoustic_accumulator.reset()
        for name, _, fill in _CONTACT_SPECS:
            self._arrays[name].fill_(fill)

    def close(self):
        self._release_callback()
        self.ready = False
        self.solved = self._claims = None
        self._close_acoustic()
        snapshot_kernels.close_staging(self._staging)
        self._staging = None

    def _release_callback(self):
        if self.handle is not None:
            self.handle.deregister()
            self.handle = None
        if getattr(self._manager, "automatic_contact_recorder", None) is self:
            self._manager.automatic_contact_recorder = None

    def _close_acoustic(self):
        if self._acoustic_accumulator is not None:
            self._acoustic_accumulator.close()
            self._acoustic_accumulator = None


def preserve_solved_contact_pre_step(state_pre):
    """Preserve solver-input poses before an in-place solve, if recording."""
    manager = resolve_symbol("NewtonManager")[0]
    recorder = getattr(manager, "automatic_contact_recorder", None)
    if recorder is not None and getattr(recorder, "ready", True):
        recorder.preserve_pre_step(state_pre)


def capture_solved_contacts(state_pre, dt, *, solver=None, state_post=None):
    """Capture through the active manager's rigid solver, if installed."""
    manager = resolve_symbol("NewtonManager")[0]
    recorder = getattr(manager, "automatic_contact_recorder", None)
    if recorder is None or not getattr(recorder, "ready", True):
        return
    state_pre = _capture_state(recorder, state_pre)
    solver = solver or _rigid_solver(manager)
    solver.update_contacts(recorder.solved, state_pre)
    sequence = getattr(recorder, "capture_sequence", None)
    claims = getattr(recorder, "_claims", None)
    evidence = solver_evidence(solver, sequence, claims)
    recorder.capture(recorder.solved, state_pre, dt, state_post=state_post,
                     evidence=evidence)


def _capture_state(recorder, state_pre):
    source = getattr(recorder, "_pre_step_source", None)
    if source is not None and source is state_pre.body_q:
        return recorder._pre_step_state
    return state_pre


def _rigid_solver(manager):
    entries = getattr(manager, "_entry_solvers", {})
    return entries.get("rigid") or manager._solver


def _cpu(array):
    return wp.to_torch(array).detach().cpu().numpy()
