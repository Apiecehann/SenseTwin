"""The soft-to-rigid reaction, re-stated against the contact signature the declared Newton has.

`isaaclab_contrib`'s coupled law is two-way through one hand-written kernel. `_kernel_body_particle_reaction` asks
Newton's ``evaluate_body_particle_contact`` for the force on a particle, negates it, and adds the result to ``body_f``
as a wrench about the body's centre of mass — and that reaction is the only thing in a coupled sub-step that can hold an
object against gravity (``docs/04-hardware`` §14.7). Newton 1.5 inserted ``shape_margin: wp.array[float]`` between
``contact_normal`` and ``dt``; the vendored kernel still passes twenty arguments where twenty-one are wanted, so the
Warp code generator refuses it at its first launch. Measured: ``WarpCodegenError: Error while parsing function
"_kernel_body_particle_reaction"`` from ``tests/integration/test_tactile_pad.py``, on a scene that builds.

**Why this is a second copy rather than a patch.** The kernel body has to change, and it lives in a package this
repository does not own: ``thrid-party/`` is read-only, and a changed Newton is not this repository's to patch either.
The alternative to a copy is to remove the kernel from the path, which would be a different repair with a different
cost — the reaction is the measured physics of the pad (the press, §14.4), and dropping it would answer "does the cube
move" by changing what carries it. What is copied is small and is the glue rather than the law: Newton's own
``evaluate_body_particle_contact`` is called here, unmodified, and only the argument count and the wrench that follows
are restated.

**And the copy belongs to one coupling rather than to Newton.** The kernel is what a hand-rolled loop calls: a manager
that steps a rigid solver and a particle solver itself and injects one contact's force into ``body_f`` has nowhere else to
compute it. A coupling that resolves the rigid-particle contact *jointly* — by handing a solver both bodies rather than
one force across — does not call it at all. This module is therefore the bridge that keeps the press measurable on the
loop that needs it, and it goes away with the loop. Measured rather than described: a launch counter installed before a
scene is built counts this kernel **ten** times on the coupled route's ten-sub-step capture and **zero** times on the
proxy route's, which harvests the wrench from ``SolverVBD`` instead (`tests/integration/test_tactile_pad.py`).

The seam is :meth:`deps.newton_pad.manager_class`'s subclass: ``_apply_reactions`` is a class method on the vendored
manager, so this framework already owns the call and can launch its own kernel from it.
"""

from __future__ import annotations

from typing import Any

import warp as wp

from sensetwin.sim.backends._upstream import resolve_symbol

evaluate_body_particle_contact = resolve_symbol("evaluate_body_particle_contact")[0]
"""Newton's particle-rigid contact law.

Resolved at import rather than on first use because a Warp kernel body is *parsed* against its own module's globals:
the call below resolves this name through this module's namespace, so it cannot be a local, a parameter or a closure
variable. This module is imported by the coupled manager and by nothing else, so the import is paid by a run that
carries a pad.
"""


@wp.kernel
def body_particle_reaction(
    contact_count: wp.array(dtype=wp.int32),
    contact_particle: wp.array(dtype=wp.int32),
    contact_shape: wp.array(dtype=wp.int32),
    contact_body_pos: wp.array(dtype=wp.vec3),
    contact_body_vel: wp.array(dtype=wp.vec3),
    contact_normal: wp.array(dtype=wp.vec3),
    particle_q: wp.array(dtype=wp.vec3),
    particle_qd: wp.array(dtype=wp.vec3),
    particle_radius: wp.array(dtype=wp.float32),
    body_q: wp.array(dtype=wp.transform),
    body_q_prev: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    shape_body: wp.array(dtype=wp.int32),
    shape_material_mu: wp.array(dtype=wp.float32),
    shape_margin: wp.array(dtype=wp.float32),
    soft_contact_ke: float,
    soft_contact_kd: float,
    soft_contact_mu: float,
    friction_epsilon: float,
    dt: float,
    body_f: wp.array(dtype=wp.spatial_vector),
):
    """Newton's-third-law reaction from soft particles onto rigid bodies, parameter for parameter.

    The vendored kernel's body, with one argument added and handed on. ``shape_margin`` is the argument Newton 1.5
    introduced; it is inserted next to the other per-shape arrays rather than where Newton put it, because this
    signature's order is this module's and its only caller is :func:`launch` below.

    One thread per contact slot; threads beyond the actual contact count early-exit. The "previous" particle position
    the contact model wants is reconstructed from the current velocity rather than read from a stored previous-state
    array, because VBD mutates ``particle_q`` in place during its iteration, so the swapped state's ``particle_q`` is
    no longer a reliable snapshot of the prior sub-step.
    """
    tid = wp.tid()
    if tid >= contact_count[0]:
        return

    p_idx = contact_particle[tid]
    s_idx = contact_shape[tid]
    body_idx = shape_body[s_idx]
    if body_idx < 0:
        return

    p_pos = particle_q[p_idx]
    p_pos_prev = p_pos - particle_qd[p_idx] * dt

    f_on_particle, _ = evaluate_body_particle_contact(
        p_idx,
        p_pos,
        p_pos_prev,
        tid,
        soft_contact_ke,
        soft_contact_kd,
        soft_contact_mu,
        friction_epsilon,
        particle_radius,
        shape_material_mu,
        shape_body,
        body_q,
        body_q_prev,
        body_qd,
        body_com,
        contact_shape,
        contact_body_pos,
        contact_body_vel,
        contact_normal,
        shape_margin,
        dt,
    )

    # Newton's third law: negate particle force -> rigid body wrench
    x_wb = body_q[body_idx]
    bx = wp.transform_point(x_wb, contact_body_pos[tid])
    com_w = wp.transform_point(x_wb, body_com[body_idx])

    reaction = -f_on_particle
    torque = wp.cross(bx - com_w, reaction)

    wp.atomic_add(
        body_f,
        body_idx,
        wp.spatial_vector(
            reaction[0],
            reaction[1],
            reaction[2],
            torque[0],
            torque[1],
            torque[2],
        ),
    )


@wp.kernel
def body_particle_reaction_recorded(
    contact_count: wp.array(dtype=wp.int32),
    contact_particle: wp.array(dtype=wp.int32),
    contact_shape: wp.array(dtype=wp.int32),
    contact_body_pos: wp.array(dtype=wp.vec3),
    contact_body_vel: wp.array(dtype=wp.vec3),
    contact_normal: wp.array(dtype=wp.vec3),
    particle_q: wp.array(dtype=wp.vec3),
    particle_qd: wp.array(dtype=wp.vec3),
    particle_radius: wp.array(dtype=wp.float32),
    body_q: wp.array(dtype=wp.transform),
    body_q_prev: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    shape_body: wp.array(dtype=wp.int32),
    shape_material_mu: wp.array(dtype=wp.float32),
    shape_margin: wp.array(dtype=wp.float32),
    soft_contact_ke: float,
    soft_contact_kd: float,
    soft_contact_mu: float,
    friction_epsilon: float,
    dt: float,
    body_f: wp.array(dtype=wp.spatial_vector),
    particle_contact_f: wp.array(dtype=wp.vec3),
    particle_owner_body: wp.array(dtype=wp.int32),
):
    """Two-way Newton third-law reaction kernel: applies -f to contacted body, +f to pad owner jaw, and records f [N]."""
    tid = wp.tid()
    if tid >= contact_count[0]:
        return

    p_idx = contact_particle[tid]
    s_idx = contact_shape[tid]
    body_idx = shape_body[s_idx]
    if body_idx < 0:
        return

    owner_idx = particle_owner_body[p_idx]
    if owner_idx == body_idx:
        # Internal contact between a pad particle and its own mounting jaw/housing produces zero net external wrench.
        return

    p_pos = particle_q[p_idx]
    p_pos_prev = p_pos - particle_qd[p_idx] * dt

    f_on_particle, _ = evaluate_body_particle_contact(
        p_idx,
        p_pos,
        p_pos_prev,
        tid,
        soft_contact_ke,
        soft_contact_kd,
        soft_contact_mu,
        friction_epsilon,
        particle_radius,
        shape_material_mu,
        shape_body,
        body_q,
        body_q_prev,
        body_qd,
        body_com,
        contact_shape,
        contact_body_pos,
        contact_body_vel,
        contact_normal,
        shape_margin,
        dt,
    )

    x_wb = body_q[body_idx]
    bx = wp.transform_point(x_wb, contact_body_pos[tid])
    com_w = wp.transform_point(x_wb, body_com[body_idx])

    reaction = -f_on_particle
    torque = wp.cross(bx - com_w, reaction)

    wp.atomic_add(
        body_f,
        body_idx,
        wp.spatial_vector(
            reaction[0],
            reaction[1],
            reaction[2],
            torque[0],
            torque[1],
            torque[2],
        ),
    )
    if owner_idx >= 0:
        # Equal-and-opposite reaction transmitted through the glued elastomer pad onto its carrying robot jaw.
        x_wo = body_q[owner_idx]
        owner_com_w = wp.transform_point(x_wo, body_com[owner_idx])
        owner_torque = wp.cross(bx - owner_com_w, f_on_particle)
        wp.atomic_add(
            body_f,
            owner_idx,
            wp.spatial_vector(
                f_on_particle[0],
                f_on_particle[1],
                f_on_particle[2],
                owner_torque[0],
                owner_torque[1],
                owner_torque[2],
            ),
        )
    wp.atomic_add(particle_contact_f, p_idx, f_on_particle)


def launch(manager: Any, state: Any, state_prev: Any, dt: float) -> bool:
    """Injects one sub-step's soft-contact reactions into the rigid bodies' force array.

    The vendored ``_apply_reactions`` with ``model.shape_margin`` added to the inputs, and the same two early-outs: a
    manager with no contacts allocated, and a contact buffer sized for no soft contacts, both mean there is nothing to
    react to.

    Args:
        manager: The coupled manager class, for its ``_model``, ``_contacts`` and ``_soft_solver``.
        state: Current state; its ``particle_q``/``particle_qd`` are the particles' and its ``body_q``/``body_f`` the
            bodies'.
        state_prev: The previous sub-step's state, whose ``body_q`` is the reference pose the contact law's friction
            finite-differences against.
        dt: Sub-step timestep [s].

    Returns:
        Whether a launch happened.
    """
    contacts = manager._contacts  # noqa: SLF001 - the slot the vendored manager documents
    if contacts is None:
        return False
    contact_capacity = int(contacts.soft_contact_particle.shape[0])
    if contact_capacity == 0:
        return False

    model = manager._model  # noqa: SLF001
    base_inputs = [
        contacts.soft_contact_count,
        contacts.soft_contact_particle,
        contacts.soft_contact_shape,
        contacts.soft_contact_body_pos,
        contacts.soft_contact_body_vel,
        contacts.soft_contact_normal,
        state.particle_q,
        state.particle_qd,
        model.particle_radius,
        state.body_q,
        state_prev.body_q,
        state.body_qd,
        model.body_com,
        model.shape_body,
        model.shape_material_mu,
        model.shape_margin,
        float(model.soft_contact_ke),
        float(model.soft_contact_kd),
        float(model.soft_contact_mu),
        float(manager._soft_solver.friction_epsilon),  # noqa: SLF001
        float(dt),
        state.body_f,
    ]
    soft_pf = getattr(manager, "_soft_particle_f", None)
    owner_body = getattr(manager, "_soft_particle_owner_body", None)
    if (
        soft_pf is not None
        and owner_body is not None
        and int(soft_pf.shape[0]) == int(state.particle_q.shape[0])
        and int(owner_body.shape[0]) == int(state.particle_q.shape[0])
        and int(soft_pf.shape[0]) > 0
        and soft_pf.device == state.particle_q.device
        and owner_body.device == state.particle_q.device
    ):
        soft_pf.zero_()
        wp.launch(
            body_particle_reaction_recorded,
            dim=contact_capacity,
            inputs=[*base_inputs, soft_pf, owner_body],
        )
    else:
        wp.launch(
            body_particle_reaction,
            dim=contact_capacity,
            inputs=base_inputs,
        )
    return True
