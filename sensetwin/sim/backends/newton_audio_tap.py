"""Substep contact aggregates for the supported tap task (tasks §18)."""

from dataclasses import replace
import numpy as np
import warp as wp
from sensetwin.sim.upstream import resolve_symbol


@wp.func
def _selected_pair(first: wp.array(dtype=int), second: wp.array(dtype=int),
                   a: int, b: int):
    if wp.min(a, b) < 0:
        return False
    return first[a] * second[b] + first[b] * second[a] != 0


@wp.kernel
def sum_pair(count: wp.array(dtype=int), first: wp.array(dtype=int),
             second: wp.array(dtype=int), shapes_a: wp.array(dtype=int),
             shapes_b: wp.array(dtype=int), normals: wp.array(dtype=wp.vec3),
             forces: wp.array(dtype=wp.spatial_vector), load: wp.array(dtype=float)):
    i = wp.tid()
    if i < count[0]:
        a, b = shapes_a[i], shapes_b[i]
        if _selected_pair(first, second, a, b):
            force = forces[i]
            wp.atomic_add(
                load, 0,
                wp.abs(wp.dot(
                    wp.vec3(force[0], force[1], force[2]), normals[i])))


@wp.kernel
def approach(q: wp.array(dtype=wp.transform), qd: wp.array(dtype=wp.spatial_vector),
             striker: int, board: int, speed: wp.array(dtype=float), armed: wp.array(dtype=int)):
    gap = wp.transform_get_translation(q[striker])[2] - wp.transform_get_translation(q[board])[2] - 0.039
    speed[0] = qd[board][2] - qd[striker][2]
    if gap > 0.02:
        armed[0] = 1


@wp.kernel
def accumulate(load: wp.array(dtype=float), speed: wp.array(dtype=float),
               armed: wp.array(dtype=int), dt: float, stats: wp.array(dtype=float)):
    force = load[0]
    stats[0] += force * dt
    stats[1] = wp.max(stats[1], force)
    stats[4] += force * dt
    if force > 0.05:
        stats[2] += dt
        if armed[0] != 0 and speed[0] > 0.015:
            stats[3] = speed[0]
            stats[5] += 1.0
            armed[0] = 0


@wp.kernel
def clear_interval(stats: wp.array(dtype=float)):
    stats[wp.tid()] = 0.0


_MANAGER = None


def manager_class():
    global _MANAGER
    if _MANAGER is None:
        resolve_symbol("NewtonManager")
        from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager

        class NewtonAudioTapManager(NewtonMJWarpManager):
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
                        requested_attributes=model.get_requested_contact_attributes(),
                    )

            @classmethod
            def _step_solver(cls, state_0, state_1, control, contacts, substep_dt):
                from sensetwin.sim.backends.newton_contact_snapshot import (
                    capture_solved_contacts,
                    preserve_solved_contact_pre_step,
                )
                preserve_solved_contact_pre_step(state_0)
                meter = cls.meter
                if meter is not None and meter.ready:
                    meter.before(state_0)
                super()._step_solver(state_0, state_1, control, contacts, substep_dt)
                if meter is not None and meter.ready:
                    # The normal sensor path exports forces only after all
                    # decimated steps. Export this solved substep before summing.
                    # Export into a separate buffer: update_contacts rewrites
                    # geometry too, which must not corrupt the next solver input.
                    cls._solver.update_contacts(meter.solved, state_1)
                    meter.after(meter.solved, substep_dt)
                capture_solved_contacts(
                    state_0, substep_dt, state_post=state_1)

        _MANAGER = NewtonAudioTapManager
        globals()["NewtonAudioTapManager"] = _MANAGER
    return _MANAGER


def configure(physics):
    manager_class()
    return replace(physics, class_type=None, solver_cfg=replace(
        physics.solver_cfg, class_type="sensetwin.sim.backends.newton_audio_tap:NewtonAudioTapManager"))


class TapContactMeter:
    """One world's pair load, summed once after each solved substep."""

    def __init__(self):
        self.ready = False
        self.handle = resolve_symbol("NewtonManager")[0].register_callback(
            self._ready, event=resolve_symbol("PhysicsEvent")[0].PHYSICS_READY)
        manager_class().meter = self

    def _ready(self, payload=None):
        self.handle.deregister()
        model = resolve_symbol("NewtonManager")[0].get_model()
        self.bind(model)

    def bind(self, model):
        self.device = model.device
        self.first = wp.array(np.asarray(["AudioSpecimen" in p for p in model.shape_label], dtype=np.int32), device=self.device)
        self.second = wp.array(np.asarray(["AudioSupport" in p for p in model.shape_label], dtype=np.int32), device=self.device)
        self.striker = self._body(model, "AudioSpecimen")
        self.board = self._body(model, "AudioSupport")
        self.load = wp.zeros(1, device=self.device)
        self.speed = wp.zeros(1, device=self.device)
        self.armed = wp.zeros(1, dtype=int, device=self.device)
        self.stats = wp.zeros(6, device=self.device)
        self.ready = True
        wp.load_module(module=__name__, device=self.device)

    @staticmethod
    def _body(model, name):
        found = [i for i, label in enumerate(model.body_label) if name in label]
        if len(found) != 1:
            raise ValueError(f"expected one {name} body, got {found}")
        return found[0]

    def before(self, state):
        wp.launch(approach, dim=1, inputs=[state.body_q, state.body_qd, self.striker,
                  self.board, self.speed, self.armed], device=self.device)

    def after(self, contacts, dt):
        if contacts is None or contacts.force is None:
            raise RuntimeError("tap meter needs solved external contact forces")
        self.load.zero_()
        wp.launch(sum_pair, dim=contacts.rigid_contact_max, inputs=[contacts.rigid_contact_count,
                  self.first, self.second, contacts.rigid_contact_shape0,
                  contacts.rigid_contact_shape1, contacts.rigid_contact_normal,
                  contacts.force, self.load], device=self.device)
        wp.launch(accumulate, dim=1, inputs=[self.load, self.speed, self.armed, dt, self.stats], device=self.device)

    def read(self):
        values = wp.to_torch(self.stats).clone()
        wp.launch(clear_interval, dim=3, inputs=[self.stats], device=self.device)
        return values

    def reset(self):
        self.stats.zero_()
        self.armed.zero_()
        self.load.zero_()
        self.speed.zero_()
