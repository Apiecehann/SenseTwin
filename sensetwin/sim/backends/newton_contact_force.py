"""Per-substep solved contact wrenches from Newton, kept unaggregated."""
from __future__ import annotations

from dataclasses import dataclass, replace
from importlib import import_module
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
        if not isinstance(contact_max, int) or contact_max <= 0:
            raise ValueError("contact_max must be a positive integer")
        self.device = model.device
        self._bind_identity(model)
        self.capacity = contact_max * self.history_substeps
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
        buffers = {
            "sequence": (wp.int32, 0), "time": (wp.float32, 0.0),
            "dt": (wp.float32, 0.0), "step": (wp.int32, -1),
            "world": (wp.int32, 0), "shape0": (wp.int32, -1),
            "shape1": (wp.int32, -1), "body0": (wp.int32, -1),
            "body1": (wp.int32, -1),
        }
        vectors = ("point0", "point1", "midpoint", "com0", "com1",
                   "normal", "force", "torque", "impulse", "torque_impulse")
        for name in vectors:
            setattr(self, name, wp.zeros(size, dtype=wp.vec3,
                                         device=self.device))
        for name, (dtype, fill) in buffers.items():
            setattr(self, name, wp.full(size, fill, dtype=dtype,
                                        device=self.device))
        self.time_s = 0.0
        self.substep_count = 0

    def after(self, contacts, state, dt: float):
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("contact force meter needs a positive substep")
        if contacts is None or contacts.force is None:
            raise RuntimeError("contact meter needs solved contact forces")
        self._launch(contacts, state, dt)
        self.time_s += dt
        self.substep_count += 1

    def _launch(self, contacts, state, dt):
        wp.launch(
            record_contacts,
            dim=contacts.rigid_contact_max,
            inputs=[
                contacts.rigid_contact_count, contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1, contacts.rigid_contact_point0,
                contacts.rigid_contact_point1, contacts.rigid_contact_offset0,
                contacts.rigid_contact_offset1, contacts.rigid_contact_normal,
                contacts.force, self.shape_body, self.shape_world, state.body_q,
                self.cursor, self.capacity, self.time_s, dt, self.substep_count,
            ],
            outputs=self._outputs(),
            device=self.device,
        )

    def _outputs(self):
        names = ("sequence", "time", "dt", "step", "world", "shape0",
                 "shape1", "body0", "body1", "point0", "point1",
                 "midpoint", "com0", "com1", "normal", "force",
                 "torque", "impulse", "torque_impulse")
        return [getattr(self, name) for name in names]

    def read(self) -> NewtonContactTrace:
        if not self.ready:
            raise RuntimeError("contact force meter is not ready")
        total = int(wp.to_torch(self.cursor).item())
        lower = max(0, total - self.capacity)
        arrays = [wp.to_torch(item).detach().cpu().numpy()
                  for item in self._outputs()]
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
        for name in ("shape0", "shape1", "body0", "body1", "step"):
            getattr(self, name).fill_(-1)
        self.time_s = 0.0
        self.substep_count = 0

    def seek(self, time_s: float):
        if not math.isfinite(time_s) or time_s < 0.0:
            raise ValueError("time_s must be finite and non-negative")
        self.time_s = float(time_s)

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
_COMPOSED: dict[type, str] = {}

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
                capture_solved_contacts(
                    state_0, substep_dt, state_post=state_1)

        _MANAGER = NewtonContactForceManager
        globals()["NewtonContactForceManager"] = _MANAGER
    return _MANAGER

def _configured_manager(value):
    if not isinstance(value, str) or ":" not in value:
        return None
    module, _, name = value.partition(":")
    try:
        return getattr(import_module(module), name, None)
    except (ImportError, AttributeError):
        return None

def _captures_contacts(method) -> bool:
    code = getattr(getattr(method, "__func__", method), "__code__", None)
    return "capture_solved_contacts" in getattr(code, "co_names", ())

def _has_snapshot_hook(manager) -> bool:
    if not isinstance(manager, type):
        return False
    return any(
        _captures_contacts(base.__dict__.get(name))
        for base in manager.__mro__
        for name in ("_step_solver", "_after_coupled_step")
    )

def _composed_manager_type(manager) -> str:
    if manager not in _COMPOSED:
        class NewtonContactForceComposedManager(manager):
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
                capture_solved_contacts(
                    state_0, substep_dt, state_post=state_1)

        name = f"NewtonContactForceComposedManager{len(_COMPOSED)}"
        NewtonContactForceComposedManager.__name__ = name
        NewtonContactForceComposedManager.__module__ = __name__
        globals()[name] = NewtonContactForceComposedManager
        _COMPOSED[manager] = f"{__name__}:{name}"
    return _COMPOSED[manager]

def configure(physics):
    """Install snapshot capture without replacing an existing hook."""
    existing = _configured_manager(
        getattr(physics.solver_cfg, "class_type", None))
    if _has_snapshot_hook(existing):
        return physics
    manager_type = (
        "sensetwin.sim.backends.newton_contact_force:NewtonContactForceManager"
    )
    name = getattr(existing, "__name__", None)
    if name not in (None, "NewtonMJWarpManager"):
        manager_type = _composed_manager_type(existing)
    manager_class()
    return replace(physics, class_type=None, solver_cfg=replace(
        physics.solver_cfg, class_type=manager_type))
