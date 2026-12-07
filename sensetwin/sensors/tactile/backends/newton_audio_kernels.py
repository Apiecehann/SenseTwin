"""The clip-spring, tool-load and momentum-meter kernels a soft specimen launches.

Kernels are parsed against their own module's globals, so they live in one module and are loaded by name from the
binding when the model is ready. The maths is the old audio adapter's, unchanged; what moved is the module, so cloth's
legacy loop and the coupler both launch the same code.
"""

from __future__ import annotations

import warp as wp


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


@wp.kernel
def integrate_tool_load(
    wrench: wp.array(dtype=wp.spatial_vector),
    body: int,
    dt: float,
    impulse: wp.array(dtype=float),
):
    value = wrench[body]
    wp.atomic_add(impulse, 0, wp.length(wp.vec3(value[0], value[1], value[2])) * dt)


@wp.kernel
def tool_load_from_momentum(
    qd_in: wp.array(dtype=wp.spatial_vector),
    qd_out: wp.array(dtype=wp.spatial_vector),
    body: int,
    mass: wp.array(dtype=float),
    gravity: wp.array(dtype=wp.vec3),
    body_world: wp.array(dtype=wp.int32),
    dt: float,
    wrench: wp.array(dtype=wp.spatial_vector),
):
    """The specimen's applied load over one sub-step, from its momentum change [N].

    The old meter read ``body_f`` before the rigid solve, which under the hand-rolled loop held the spring load plus the
    reaction kernel's injection. Under the coupler the contact is resolved inside the soft solve, so the load the tool
    actually received is only visible after it: ``m * (v_after - v_before) / dt`` minus the gravity the solver applied
    is that load, and it is the same quantity the audio envelope was measured against.
    """
    i = wp.tid()
    if i > 0:
        return
    m = mass[body]
    delta = (qd_out[body] - qd_in[body]) / dt
    g = gravity[body_world[body]]
    force = wp.vec3(
        delta[0] * m - g[0] * m,
        delta[1] * m - g[1] * m,
        delta[2] * m - g[2] * m,
    )
    wrench[body] = wp.spatial_vector(
        force[0], force[1], force[2], 0.0, 0.0, 0.0
    )


def launch_attachments(binding, state):
    """Writes one sub-step's clip springs into the binding's force and the state's ``body_f`` [-].

    The same kernel the legacy loop launched, with the same inputs; what moved is *where* it is called from. A coupler
    distributes the top-level state to its entries, so a force written here before that call reaches both the particle
    solver and the rigid one.
    """
    if not len(binding.ids):
        return 0
    wp.launch(
        attachments,
        dim=len(binding.ids),
        inputs=[
            binding.ids,
            binding.bodies,
            binding.anchors,
            binding.stiffness,
            binding.breaking,
            binding.active,
            state.particle_q,
            state.particle_qd,
            state.body_q,
            state.body_qd,
            binding.model.body_com,
            binding.force,
            state.body_f,
        ],
    )
    return int(len(binding.ids))


def apply_attachment_forces(binding, state):
    """Copies the clip springs into ``state.particle_f`` so the particle solver reads them [-].

    Sized to the binding's own population rather than the model's: a specimen is the model's only particle body, and a
    copy that assumed otherwise would write past one buffer or leave the other's tail at a stale value.
    """
    if state.particle_f is None or not len(binding.ids):
        return 0
    wp.copy(state.particle_f, binding.force)
    return int(len(binding.ids))


def launch_legacy_tool_load(binding, state, dt):
    """The legacy meter: the clip body's pre-solve ``body_f`` as its load [-].

    Kept for cloth, whose old loop still states its own two-way reaction; a coupler run uses
    :func:`launch_tool_load` instead, because its contacts are resolved after this point.
    """
    wp.copy(binding.wrench, state.body_f)
    wp.launch(
        integrate_tool_load,
        dim=1,
        inputs=[state.body_f, binding.clip_body, dt, binding.impulse],
    )


def launch_tool_load(binding, state_in, state_out, dt, model):
    """Measures the specimen's applied load after the solve and accumulates the audio impulse [-].

    ``state_in`` is the state the sub-step started from and ``state_out`` the one the coupled solve produced; neither is
    mutated by the coupler, so the difference is one sub-step of the specimen's momentum change.
    """
    wp.launch(
        tool_load_from_momentum,
        dim=1,
        inputs=[
            state_in.body_qd,
            state_out.body_qd,
            binding.clip_body,
            model.body_mass,
            model.gravity,
            model.body_world,
            float(dt),
            binding.wrench,
        ],
    )
    wp.launch(
        integrate_tool_load,
        dim=1,
        inputs=[binding.wrench, binding.clip_body, dt, binding.impulse],
    )
