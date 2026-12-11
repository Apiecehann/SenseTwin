"""Per-substep solved contact wrenches from Newton, kept unaggregated."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import warp as wp

from sensetwin.sim.upstream import resolve_symbol
from . import newton_contact_force_kernels as force_kernels
from .newton_contact_force_kernels import record_contacts

Point = tuple[float, float, float]


@dataclass(frozen=True)
class NewtonContactSample:
    """One solved rigid contact at one solver substep."""

    sequence: int
    step_index: int
    time_s: float
    duration_s: float
    world: int
    shape0: int
    shape1: int
    body0: int
    body1: int
    point0_world_m: Point
    point1_world_m: Point
    midpoint_world_m: Point
    body0_com_world_m: Point
    body1_com_world_m: Point
    normal_a_to_b: Point
    force_on_body0_world_n: Point
    # Legacy field name: Newton/MJWarp supplies contact-point torque.
    torque_on_body0_com_nm: Point
    impulse_on_body0_ns: Point
    torque_impulse_on_body0_nms: Point

    @property
    def torque_on_body0_contact_nm(self) -> Point:
        """Contact-point torque under its correct reference-point name."""
        return self.torque_on_body0_com_nm


@dataclass(frozen=True)
class NewtonContactTrace:
    """An immutable ring-buffer snapshot plus the model's identity maps."""

    samples: tuple[NewtonContactSample, ...]
    shape_labels: tuple[str, ...]
    body_labels: tuple[str, ...]
    substep_count: int
    time_s: float
    dropped_samples: int


class ContactForceMeter:
    """Record each active contact after every solved Newton substep."""

    def __init__(self, history_substeps: int = 40):
        if not isinstance(history_substeps, int) or history_substeps <= 0:
            raise ValueError("history_substeps must be a positive integer")
        self.history_substeps = history_substeps
        self.ready = False
        self.handle = resolve_symbol("NewtonManager")[0].register_callback(
            self._ready, event=resolve_symbol("PhysicsEvent")[0].PHYSICS_READY)
        manager_class().meter = self

    def _ready(self, payload=None):
        self.handle.deregister()
        manager = resolve_symbol("NewtonManager")[0]
        self.bind(manager.get_model(), manager._contacts.rigid_contact_max)

    def bind(self, model, contact_max: int):
        self.device = model.device
        self._bind_identity(model)
        self.capacity = _capacity(contact_max, self.history_substeps)
        self._allocate()
        self.ready = True
        wp.load_module(module=force_kernels.__name__, device=self.device)

    def _bind_identity(self, model):
        self.shape_labels = tuple(model.shape_label)
        self.body_labels = tuple(model.body_label)
        self.shape_body = model.shape_body
        self.shape_world = model.shape_world
        if self.shape_body is None or self.shape_world is None:
            raise RuntimeError("contact force meter needs shape identity maps")

    def _allocate(self):
        size = self.capacity
        self.cursor = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.sequence = wp.zeros(size, dtype=wp.int32, device=self.device)
        self.time = wp.zeros(size, dtype=wp.float32, device=self.device)
        self.dt = wp.zeros(size, dtype=wp.float32, device=self.device)
        self.step = wp.full(size, -1, dtype=wp.int32, device=self.device)
        self.world = wp.zeros(size, dtype=wp.int32, device=self.device)
        self.shape0 = wp.full(size, -1, dtype=wp.int32, device=self.device)
        self.shape1 = wp.full(size, -1, dtype=wp.int32, device=self.device)
        self.body0 = wp.full(size, -1, dtype=wp.int32, device=self.device)
        self.body1 = wp.full(size, -1, dtype=wp.int32, device=self.device)
        self.point0 = wp.zeros(size, dtype=wp.vec3, device=self.device)
        self.point1 = wp.zeros(size, dtype=wp.vec3, device=self.device)
        self.midpoint = wp.zeros(size, dtype=wp.vec3, device=self.device)
        self.com0 = wp.zeros(size, dtype=wp.vec3, device=self.device)
        self.com1 = wp.zeros(size, dtype=wp.vec3, device=self.device)
        self.normal = wp.zeros(size, dtype=wp.vec3, device=self.device)
        self.force = wp.zeros(size, dtype=wp.vec3, device=self.device)
        self.torque = wp.zeros(size, dtype=wp.vec3, device=self.device)
        self.impulse = wp.zeros(size, dtype=wp.vec3, device=self.device)
        self.torque_impulse = wp.zeros(size, dtype=wp.vec3, device=self.device)
        self.time_s = 0.0
        self.substep_count = 0

    def after(self, contacts, state, dt: float):
        _checked_substep(dt, contacts)
        self._launch(contacts, state, dt)
        self.time_s += dt
        self.substep_count += 1

    def _launch(self, contacts, state, dt):
        wp.launch(
            record_contacts,
            dim=contacts.rigid_contact_max,
            inputs=[
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                contacts.rigid_contact_point0,
                contacts.rigid_contact_point1,
                contacts.rigid_contact_offset0,
                contacts.rigid_contact_offset1,
                contacts.rigid_contact_normal,
                contacts.force,
                self.shape_body,
                self.shape_world,
                state.body_q,
                self.cursor,
                self.capacity,
                self.time_s,
                dt,
                self.substep_count,
            ],
            outputs=self._outputs(),
            device=self.device,
        )

    def _outputs(self):
        return [
            self.sequence, self.time, self.dt, self.step, self.world,
            self.shape0, self.shape1, self.body0, self.body1,
            self.point0, self.point1, self.midpoint, self.com0, self.com1,
            self.normal, self.force, self.torque, self.impulse,
            self.torque_impulse,
        ]

    def read(self) -> NewtonContactTrace:
        if not self.ready:
            raise RuntimeError("contact force meter is not ready")
        total = int(wp.to_torch(self.cursor).item())
        lower = max(0, total - self.capacity)
        arrays = [_cpu(item) for item in self._outputs()]
        selected = [i for i, sequence in enumerate(arrays[0])
                    if lower <= sequence < total and arrays[5][i] >= 0]
        selected.sort(key=lambda i: int(arrays[0][i]))
        samples = tuple(_sample(arrays, i) for i in selected)
        return NewtonContactTrace(
            samples, self.shape_labels, self.body_labels,
            self.substep_count, self.time_s, lower)

    def reset(self):
        self.cursor.zero_()
        for array in self._outputs():
            array.zero_()
        self.shape0.fill_(-1)
        self.shape1.fill_(-1)
        self.body0.fill_(-1)
        self.body1.fill_(-1)
        self.step.fill_(-1)
        self.time_s = 0.0
        self.substep_count = 0

    def seek(self, time_s: float):
        if not math.isfinite(time_s) or time_s < 0.0:
            raise ValueError("time_s must be finite and non-negative")
        self.time_s = float(time_s)


def _capacity(contact_max, history_substeps):
    if not isinstance(contact_max, int) or contact_max <= 0:
        raise ValueError("contact_max must be a positive integer")
    return contact_max * history_substeps


def _checked_substep(dt, contacts):
    _checked_dt(dt)
    _checked_contacts(contacts)


def _checked_dt(dt):
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("contact force meter needs a positive substep")


def _checked_contacts(contacts):
    if contacts is None or contacts.force is None:
        raise RuntimeError("contact force meter needs solved contact forces")


def _cpu(array):
    return wp.to_torch(array).detach().cpu().numpy()


def _point(values):
    return tuple(float(value) for value in values)


def _sample(arrays, index):
    return NewtonContactSample(
        int(arrays[0][index]), int(arrays[3][index]),
        float(arrays[1][index]), float(arrays[2][index]),
        int(arrays[4][index]), int(arrays[5][index]),
        int(arrays[6][index]), int(arrays[7][index]),
        int(arrays[8][index]), _point(arrays[9][index]),
        _point(arrays[10][index]), _point(arrays[11][index]),
        _point(arrays[12][index]), _point(arrays[13][index]),
        _point(arrays[14][index]), _point(arrays[15][index]),
        _point(arrays[16][index]), _point(arrays[17][index]),
        _point(arrays[18][index]),
    )


_MANAGER = None


def manager_class():
    global _MANAGER
    if _MANAGER is None:
        resolve_symbol("NewtonManager")
        from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager

        class NewtonContactForceManager(NewtonMJWarpManager):
            meter = None

            @classmethod
            def _initialize_contacts(cls):
                super()._initialize_contacts()
                if cls.meter is not None:
                    from newton import Contacts
                    model = cls.get_model()
                    cls.meter.solved = Contacts(
                        rigid_contact_max=cls._contacts.rigid_contact_max,
                        soft_contact_max=0, device=model.device,
                        requested_attributes={"force"},
                    )

            @classmethod
            def _step_solver(cls, state_0, state_1, control, contacts,
                             substep_dt):
                from sensetwin.sim.backends.newton_contact_snapshot import (
                    capture_solved_contacts,
                    preserve_solved_contact_pre_step,
                )
                preserve_solved_contact_pre_step(state_0)
                super()._step_solver(
                    state_0, state_1, control, contacts, substep_dt)
                meter = cls.meter
                if meter is not None and meter.ready:
                    cls._solver.update_contacts(meter.solved, state_1)
                    meter.after(meter.solved, state_1, substep_dt)
                capture_solved_contacts(state_0, substep_dt)

        _MANAGER = NewtonContactForceManager
        globals()["NewtonContactForceManager"] = _MANAGER
    return _MANAGER


def configure(physics):
    manager_class()
    return replace(physics, class_type=None, solver_cfg=replace(
        physics.solver_cfg,
        class_type=("sensetwin.sim.backends.newton_contact_force:"
                    "NewtonContactForceManager")))
