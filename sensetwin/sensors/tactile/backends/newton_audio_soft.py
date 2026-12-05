"""VBD specimens and reacting manipulation clips (tasks §17.5).

All upstream solver access belongs to this adapter. Clips apply equal and
opposite spring forces; only reset writes a particle position directly.
"""

from __future__ import annotations
from dataclasses import replace
import numpy as np
import warp as wp
from sensetwin.sim.backends._upstream import resolve_symbol
from sensetwin.sim.backends.newton_builder import current_builder
from sensetwin.sensors.tactile.backends.newton_pad_solver import manager_class, soft_body_solver

MAX_PARTICLES = 512
AUDIO_SELF_CONTACT_RADIUS = .0005
CLIP_MODES = ("sheet_fold", "sheet_drag", "soft_stretch", "soft_twist", "peel", "tear")
VOLUME_MODES = ("wipe", "soft_compress", "soft_stretch", "soft_twist", "latch")


@wp.kernel
def attachments(
    ids: wp.array(dtype=int),
    bodies: wp.array(dtype=int),
    anchors: wp.array(dtype=wp.vec3),
    stiffness: wp.array(dtype=float),
    breaking: wp.array(dtype=float),
    active: wp.array(dtype=int),
    q: wp.array(dtype=wp.vec3),
    qd: wp.array(dtype=wp.vec3),
    bq: wp.array(dtype=wp.transform),
    bqd: wp.array(dtype=wp.spatial_vector),
    com: wp.array(dtype=wp.vec3),
    pf: wp.array(dtype=wp.vec3),
    bf: wp.array(dtype=wp.spatial_vector),
):
    i = wp.tid()
    if active[i] == 0:
        return
    p, body = ids[i], bodies[i]
    target = wp.vec3(anchors[i])
    velocity = wp.vec3(0.0)
    arm = wp.vec3(0.0)
    if body >= 0:
        target = wp.transform_point(bq[body], anchors[i])
        arm = target - wp.transform_point(bq[body], com[body])
        v = bqd[body]
        velocity = wp.vec3(v[0], v[1], v[2]) + wp.cross(wp.vec3(v[3], v[4], v[5]), arm)
    elif body < -1:
        target = wp.vec3(q[-body - 2])
        velocity = wp.vec3(qd[-body - 2])
    delta = target - q[p]
    if breaking[i] > 0.0 and wp.length(delta) > breaking[i]:
        active[i] = 0
        return
    force = stiffness[i] * delta + 0.025 * (velocity - qd[p])
    wp.atomic_add(pf, p, force)
    if body >= 0:
        reaction = -force
        torque = wp.cross(arm, reaction)
        wp.atomic_add(
            bf,
            body,
            wp.spatial_vector(
                reaction[0], reaction[1], reaction[2], torque[0], torque[1], torque[2]
            ),
        )
    elif body < -1:
        wp.atomic_add(pf, -body - 2, -force)


_MANAGER = None


@wp.kernel
def integrate_tool_load(
    wrench: wp.array(dtype=wp.spatial_vector),
    body: int,
    dt: float,
    impulse: wp.array(dtype=float),
):
    value = wrench[body]
    wp.atomic_add(impulse, 0, wp.length(wp.vec3(value[0], value[1], value[2])) * dt)


def audio_manager():
    global _MANAGER
    if _MANAGER is None:

        class NewtonCoupledAudioSoftManager(manager_class()):
            audio_binding = None

            @classmethod
            def _apply_attachments(cls, binding, state_in):
                if len(binding.ids):
                    wp.launch(attachments, dim=len(binding.ids), inputs=[
                        binding.ids, binding.bodies, binding.anchors, binding.stiffness,
                        binding.breaking, binding.active, state_in.particle_q, state_in.particle_qd,
                        state_in.body_q, state_in.body_qd, cls._model.body_com,
                        binding.force, state_in.body_f])

            @classmethod
            def _step_two_way(cls, state_in, state_out, control, dt):
                state_in.clear_forces()
                state_out.clear_forces()
                cls._collision_pipeline.collide(state_in, cls._contacts)
                cls._apply_reactions(state_in, state_out, dt)
                binding = cls.audio_binding
                binding.force.zero_()
                cls._apply_attachments(binding, state_in)
                wp.copy(binding.wrench, state_in.body_f)
                wp.launch(
                    integrate_tool_load,
                    dim=1,
                    inputs=[state_in.body_f, binding.clip_body, dt, binding.impulse],
                )
                cls._rigid_step(state_in, state_out, control, dt)
                wp.copy(state_in.particle_f, binding.force)
                cls._soft_solver.step(state_in, state_out, control, cls._contacts, dt)

        _MANAGER = NewtonCoupledAudioSoftManager
        globals()["NewtonCoupledAudioSoftManager"] = _MANAGER
    return _MANAGER


def configure(physics, *, iterations=12, self_contact_radius=AUDIO_SELF_CONTACT_RADIUS):
    audio_manager()
    value = soft_body_solver(physics, iterations=iterations)
    value.solver_cfg.soft_solver_cfg.particle_enable_self_contact = True
    value.solver_cfg.soft_solver_cfg.particle_self_contact_radius = self_contact_radius
    value.solver_cfg.soft_solver_cfg.particle_self_contact_margin = self_contact_radius
    # NewtonCfg derives its outer manager selector in __post_init__. Changing
    # only the nested selector silently runs the old manager without clips.
    return replace(
        value,
        class_type=None,
        solver_cfg=replace(
            value.solver_cfg,
            class_type="sensetwin.sensors.tactile.backends.newton_audio_soft:NewtonCoupledAudioSoftManager",
        ),
    )


class SoftBinding:
    """One explicitly single-world deformable specimen and its attachments."""

    def __init__(self, mode):
        self.mode = mode
        self.count = 0
        self.handles = []
        manager = resolve_symbol("NewtonManager")[0]
        event = resolve_symbol("PhysicsEvent")[0]
        self.handles.append(
            manager.register_callback(self._build, event=event.MODEL_INIT)
        )
        self.handles.append(
            manager.register_callback(self._ready, event=event.PHYSICS_READY)
        )

    def _build(self, _=None):
        self.handles[0].deregister()
        manager = resolve_symbol("NewtonManager")[0]
        builder = current_builder()
        if builder.particle_count:
            raise ValueError(
                "audio soft specimens cannot currently share a model with tactile gel particles"
            )
        saved = builder._current_world
        builder._current_world = 0
        mode = self.mode
        clip = mode in CLIP_MODES
        self.clip_center = np.array((0.5, -0.13, 0.04), dtype=np.float32)
        origin = (0.46, -0.103, 0.024) if clip else (0.46, 0.035, 0.024)
        try:
            if mode in ("wipe", "latch"):
                if mode == "wipe":
                    origin = (0.42, -0.20, 0.003)
                    self.clip_center = np.array((0.45, -0.17, 0.045), dtype=np.float32)
                    dims, cells = (8, 6, 2), (0.0075, 0.01, 0.005)
                else:
                    origin = (0.48, 0.03, 0.06)
                    dims, cells = (4, 12, 2), (0.01, 0.008, 0.004)
                builder.add_soft_grid(
                    pos=wp.vec3(*origin),
                    rot=wp.quat_identity(),
                    vel=wp.vec3(0.0),
                    dim_x=dims[0],
                    dim_y=dims[1],
                    dim_z=dims[2],
                    cell_x=cells[0],
                    cell_y=cells[1],
                    cell_z=cells[2],
                    density=300.0,
                    k_mu=6.0e6 if mode == "latch" else 1800.0,
                    k_lambda=1.2e7 if mode == "latch" else 4000.0,
                    k_damp=2000.0 if mode == "latch" else 2.0,
                    particle_radius=0.0015,
                )
            elif mode in VOLUME_MODES:
                builder.add_soft_grid(
                    pos=wp.vec3(*origin),
                    rot=wp.quat_identity(),
                    vel=wp.vec3(0.0),
                    dim_x=8,
                    dim_y=12,
                    dim_z=3,
                    cell_x=0.01,
                    cell_y=0.016 if clip else 0.008,
                    cell_z=0.006,
                    density=300.0,
                    k_mu=1800.0,
                    k_lambda=4000.0,
                    k_damp=2.0,
                    particle_radius=0.0015,
                )
            elif mode == "sheet_crumple":
                x, y = np.meshgrid(
                    np.linspace(0.42, 0.58, 25),
                    np.linspace(-0.02, 0.196, 19),
                    indexing="ij",
                )
                z = 0.024 + 0.012 * (1 + np.cos(2 * np.pi * (y + 0.02) / 0.054))
                points = np.stack((x, y, z), axis=-1).reshape(-1, 3)
                indices = []
                for i in range(24):
                    for j in range(18):
                        a = i * 19 + j
                        indices.extend((a, a + 19, a + 20, a, a + 20, a + 1))
                builder.add_cloth_mesh(
                    pos=wp.vec3(0.0),
                    rot=wp.quat_identity(),
                    scale=1.0,
                    vel=wp.vec3(0.0),
                    vertices=[wp.vec3(*p) for p in points],
                    indices=indices,
                    density=0.1,
                    tri_ke=600.0,
                    tri_ka=600.0,
                    tri_kd=0.02,
                    edge_ke=0.01,
                    edge_kd=0.0005,
                    particle_radius=0.0015,
                )
            else:
                start = (0.42, -0.103, 0.024) if clip else (0.42, -0.02, 0.024)
                dims = (12, 18) if mode == "tear" else (24, 18)
                for half in range(2 if mode == "tear" else 1):
                    builder.add_cloth_grid(
                        pos=wp.vec3(start[0] + half * 0.081, start[1], start[2]),
                        rot=wp.quat_identity(),
                        vel=wp.vec3(0.0),
                        dim_x=dims[0],
                        dim_y=dims[1],
                        cell_x=0.16 / 24,
                        cell_y=0.012,
                        mass=0.00008,
                        tri_ke=600.0,
                        tri_ka=600.0,
                        tri_kd=0.02,
                        edge_ke=0.002,
                        edge_kd=0.0005,
                        particle_radius=0.0015,
                    )
            q = np.asarray(builder.particle_q, dtype=np.float32)
            if len(q) > MAX_PARTICLES:
                raise ValueError("particle capacity exceeded")
            self.rest, self.count = q.copy(), len(q)
            self.triangles = np.asarray(builder.tri_indices, dtype=np.int32).reshape(
                -1, 3
            )
            clip_body = next(
                (
                    i
                    for i, label in enumerate(builder.body_label)
                    if "AudioSpecimen" in str(label)
                ),
                None,
            )
            if clip_body is None:
                raise ValueError("missing dynamic manipulation clip")
            records = []
            if clip:
                near = np.flatnonzero(q[:, 1] < q[:, 1].min() + 0.002)
                near = near[np.abs(q[near, 0] - self.clip_center[0]) < 0.028]
                if mode == "tear":
                    near = near[q[near, 0] < 0.5]
                for p in near:
                    records.append((p, clip_body, q[p] - self.clip_center, 90.0, 0.0))
            if mode == "wipe":
                for p in np.flatnonzero(q[:, 2] > q[:, 2].max() - 0.001):
                    records.append((p, clip_body, q[p] - self.clip_center, 60.0, 0.0))
            if mode in ("soft_stretch", "soft_twist", "sheet_fold", "latch", "tear"):
                fixed = np.flatnonzero(q[:, 1] > q[:, 1].max() - 0.002)
                if mode == "tear":
                    fixed = np.flatnonzero(q[:, 0] > 0.575)
                for p in fixed:
                    builder.particle_mass[p] = 0.0
            if mode == "peel":
                for p in np.flatnonzero(q[:, 1] > q[:, 1].min() + 0.025):
                    records.append((p, -1, q[p], 25.0, 0.006))
            if mode == "tear":
                left = np.flatnonzero(np.abs(q[:, 0] - 0.5) < 0.0001)
                right = np.flatnonzero(np.abs(q[:, 0] - 0.501) < 0.0001)
                for p, r in zip(left, right):
                    records.append((p, -int(r) - 2, np.zeros(3), 35.0, 0.012))
            self.records = records
            if mode == "sheet_rub":
                sides = (q[:, 0] < q[:, 0].min() + 0.0001) | (
                    q[:, 0] > q[:, 0].max() - 0.0001
                )
                for p in np.flatnonzero(sides):
                    builder.particle_mass[p] = 0.0
            self.clip_body = clip_body
            builder.color(include_bending=True)
        finally:
            builder._current_world = saved

    def _ready(self, _=None):
        self.handles[1].deregister()
        manager = resolve_symbol("NewtonManager")[0]
        model = manager.get_model()
        device = model.device
        rows = self.records
        self.ids = wp.array([r[0] for r in rows], dtype=int, device=device)
        self.bodies = wp.array([r[1] for r in rows], dtype=int, device=device)
        self.anchors = wp.array(
            np.asarray([r[2] for r in rows], dtype=np.float32).reshape(-1, 3),
            dtype=wp.vec3,
            device=device,
        )
        self.stiffness = wp.array([r[3] for r in rows], dtype=float, device=device)
        self.breaking = wp.array([r[4] for r in rows], dtype=float, device=device)
        self.active = wp.ones(len(rows), dtype=int, device=device)
        self.force = wp.zeros(self.count, dtype=wp.vec3, device=device)
        self.wrench = wp.zeros(model.body_count, dtype=wp.spatial_vector, device=device)
        self.impulse = wp.zeros(1, dtype=float, device=device)
        self.initial = wp.array(self.rest, dtype=wp.vec3, device=device)
        model.soft_contact_ke = 2500.0
        model.soft_contact_kd = 10.0
        model.soft_contact_mu = 0.4
        audio_manager().audio_binding = self
        wp.load_module(module=__name__, device=device)

    def reset(self):
        manager = resolve_symbol("NewtonManager")[0]
        for state in (manager.get_state_0(), manager.get_state_1()):
            wp.copy(state.particle_q, self.initial)
            state.particle_qd.zero_()
        self.active.fill_(1)
        self.force.zero_()
        self.impulse.zero_()

    def state(self):
        manager = resolve_symbol("NewtonManager")[0]
        return manager.get_state_0()
