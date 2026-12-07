"""A run's gel pads: the soft bodies a task declares, added to **its own** Newton model in the ``MODEL_INIT`` window.

A task config can state pads (:class:`sensetwin.sensors.gel.PadSpec`), and a pad is a volumetric soft body — so it is not
a shape of the USD scene and nothing in the scene builder can be told about it. What *is* reachable is the
:class:`newton.ModelBuilder`, in the one window :mod:`deps.newton_contact` and :mod:`deps.newton_sky` already use:
``PhysicsEvent.MODEL_INIT`` fires after the scene has been imported into the builder and before ``finalize()`` turns the
builder into the model the solver is handed. This module is the third user of that window, and the only one that adds
*physics* to it rather than a flag or a decoration.

**What a pad costs the model, and the two things that are not obvious.** One ``add_soft_mesh`` per pad per **world**: the
framework builds one Newton world per environment, so a pad on a finger of every environment is N bodies of 98 particles,
not one. Newton assigns a particle to a world by reading the builder's *current* world at the moment it is added
(``ModelBuilder.add_particle``), and that is ``builder._current_world`` — a name with no public setter, because
``begin_world()`` always opens a *new* world and this callback runs after every world has been closed. So the write is
made here, in the seam that owns upstream names, and it is restored afterwards. Second: VBD reads a per-particle colouring
that ``finalize`` does **not** compute, so :func:`add_pads_to_builder` calls ``builder.color()`` — once, for every pad of
every world, since the colouring graph has no edge between two worlds.

**The solver is named by the task and not by this module.** A gel needs a particle solver, and the coupling upstream
ships is ``isaaclab_contrib``'s named-entry coupler; :func:`pad_solver` turns a task's own ``NewtonCfg`` into a proxy or
ADMM run of it, keeping the rigid block, the sub-step count and the collision pipeline it was measured with. A run that
declares a pad and keeps the MJWarp solver would build particles nothing integrates, which is why
:func:`tasks.cfg.SensorsCfg.pads` and the environment's read-back exist.

**The glue lives on the physics event bus, not on the sensor.** A stick particle has no mass, so nothing integrates it,
and Newton offers VBD no per-particle kinematic target — a pad on a *moving* finger is therefore placed by this module:
:func:`follow_pads` **carries** the whole gel by the rigid increment its frame has covered since the last call and then
writes its stick vertices from the body pose they are glued to, registered as a post-actuator callback so that it runs
inside the same CUDA graph as the physics — once per physics step, before that step's sub-steps, on the state the solver
is about to integrate. Doing it in a sensor's update instead would make the pad's shape depend on whether anything read
it, and carrying the gel rather than pinning its glued face alone is what keeps a pad's reading a function of what it
touches rather than of how fast the arm is moving (``sensetwin.sensors.gel``).

**And a coupling whose contact is resolved *inside* the particle solve cannot be carried that way.** A contact law reads
the particle's step over the sub-step from a snapshot taken after the carry wrote the positions, so a teleported pad has
no step and the contact sees no slip; a *velocity* is not hidden, because the solver's predictor advances the particle
itself. So a manager may declare ``_pads_carry_per_substep``, and then :func:`carry_pads` — called from its own
per-sub-step seam, once per sub-step and inside the graph — gives each pad the frame's velocity over that sub-step
instead, with the same pin after it (``docs/sensors_and_calibration.md``). A run carries a pad by **one** of the two, never both:
a teleport and an advection of the same increment move the gel twice.

**A pad may state a second attachment, and then this module writes neither a carry nor a pin for it.** A
:data:`~sensetwin.sensors.gel.PAD_ATTACHMENT_ANCHORED` pad keeps the mass of its glued face, and
:meth:`sensetwin.sensors.gel_body.GelPad.hold` — one launch, per sub-step, on the same seam — advances the pad's glue
multipliers and writes the anchors they pull toward. The gel's rigid motion is then the *solver's* to produce, which is
the state the pinned attachment cannot be in and the reason the tier carries both (`docs/sensors_and_calibration.md`).

**Where the halves live.** :mod:`deps.newton_pad_builder` holds what a run declares and the writes that attach it
to an unfinalized builder, and :mod:`deps.newton_pad_solver` holds the coupling names, the manager that carries them
and the iteration count a gel converges at. This file keeps the state the attached pads live in — the registry, the
seating and the two carries that read it — because a caller assigns that state by name and every reader of it has to
look the name up in this module's own globals.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from sensetwin.sim.upstream import resolve_symbol
from sensetwin.sim.backends.newton_builder import current_builder
from sensetwin.sensors.tactile.gel import PAD_ATTACHMENT_ANCHORED, GelMaterial, GelPad, PadSpec, add_gel_pad, apply_gel_contacts

if TYPE_CHECKING:  # pragma: no cover - the symbols resolve lazily at call time
    from isaaclab.physics import CallbackHandle

__all__ = [
    "MANAGER_CLASS_NAME",
    "MANAGER_CLASS_TYPE",
    "PAD_COUPLING_COUPLED",
    "PAD_COUPLING_PROXY",
    "PAD_COUPLINGS",
    "PAD_SEAT_TOLERANCE",
    "PAD_SOFT_CONTACT_MARGIN",
    "VBD_ITERATIONS",
    "add_pads_to_builder",
    "bind_pads",
    "body_rows",
    "carry_pads",
    "follow_pads",
    "initial_joints",
    "pad_physics_matches",
    "pad_solver",
    "place_pads",
    "manager_class",
    "pad_material",
    "pads",
    "particle_contact_buffer",
    "soft_body_solver",
]

import sensetwin.sensors.tactile.backends.newton_pad_solver as newton_pad_solver
from sensetwin.sensors.tactile.backends.newton_pad_builder import add_pads_to_builder, body_rows, clear_particle_collision, initial_joints, pad_material
from sensetwin.sensors.tactile.backends.newton_pad_solver import MANAGER_CLASS_NAME, MANAGER_CLASS_TYPE, PAD_COUPLING_COUPLED, PAD_COUPLING_PROXY, PAD_COUPLINGS, PAD_SOFT_CONTACT_MARGIN, SOLVER_PARTICLE_CONTACT_LIST, VBD_ITERATIONS, manager_class, pad_physics_matches, pad_solver, particle_contact_buffer, soft_body_solver

_REGISTRY: dict[str, tuple[GelPad, ...]] = {}
"""Every pad of the last model this process built, keyed by the name its spec states [-].

Module state rather than a return value, because the two halves of a pad's life are on two different events and the
sensor that reads it is built between them: :func:`bind_pads` fills this in the ``MODEL_INIT`` window, and a sensor asks
:func:`pads` for it once the scene exists.
"""

_PLACED: set[tuple[str, int]] = set()
"""``(name, world)`` of every pad whose particles have been placed on its body since the last build [-].

What makes :func:`follow_pads` a placement followed by a carry rather than a repeated placement: a pad that has been
placed must keep the shape the solver gave it, and only the *rigid* increment of its frame is written onto it afterwards.
:func:`place_pads` re-arms this, because a body that has been *teleported* is a body the gel is no longer glued to.
"""

PAD_SEAT_TOLERANCE: float = 1.0e-4
"""How far a pad's centre may sit from where its own frame puts it, immediately after it is seated [m].

A tenth of a millimetre, which is a fifth of the **0.5 mm** particle radius
(:data:`sensetwin.sensors.gel.GEL_PARTICLE_RADIUS`) and twenty times the rounding the model's own float32 particle buffer
carries. A seating is a rigid write of every vertex from the *same* transform a sensor states its rays in, so the two agree to rounding when they agree at all — and when they do not, the
distance is centimetres rather than microns, because what went wrong is a *pose*. So the bound does not need to separate
two nearby cases: it separates "seated" from "the sensor is looking at nothing", and a ray that hits nothing is reported
as a pad at rest rather than as an error.
"""


def pads() -> dict[str, tuple[GelPad, ...]]:
    """Returns the pads the last built model carries, by name, one entry per world.

    The read-back that makes "this run has a pad" a question for the model rather than for the registration, on the
    pattern of :func:`deps.newton_contact.hydroelastic_shape_indices`. A pad that never reached the builder produces no
    error anywhere later — the sensor would simply have nothing to read — so this is the only place the difference is
    visible.
    """
    return dict(_REGISTRY)


def bind_pads(
    specs: Sequence[PadSpec],
    *,
    joint_positions: Mapping[str, float] | None = None,
    coupling: str = PAD_COUPLING_PROXY,
) -> "CallbackHandle":
    """Registers a run's pads on the physics manager's events, **once**.

    Called before the simulation starts — the environment does it at the top of its constructor, which is the last point
    at which nothing has been built yet — for the reason :func:`deps.newton_contact.bind_hydroelastic` is: the builder is
    reachable from nowhere else.

    Two events, because a pad's life has two halves: the **bodies** are added in the ``MODEL_INIT`` window, and the
    particle-against-shape contact and the follow hook are set on the **finalized** model at ``PHYSICS_READY`` — the
    stiffnesses live on the model, and a hook registered after ``finalize`` is still in time for the solver's CUDA graph,
    which is captured after this event.

    One-shot for that function's reason too: callbacks live on the physics *class* and this stack builds more than one
    environment per process, so a permanent registration would put the first environment's pads into every later model.

    Args:
        specs: The pads to add, one per sensor entry, in the run's order.
        joint_positions: The joint positions this run starts from, by name expression [rad or m], or ``None``; see
            :func:`initial_joints` for why a run with pads has to state them.
        coupling: The pad coupling this run states, one of :data:`PAD_COUPLINGS`; the ADMM route needs its pressed
            shapes marked for particle-contact discovery, and the proxy route does not read that flag.

    Returns:
        The handle of the ``MODEL_INIT`` callback, already deregistered once the model has been built.
    """
    NewtonManager = resolve_symbol("NewtonManager")[0]
    PhysicsEvent = resolve_symbol("PhysicsEvent")[0]
    material = pad_material(specs)
    registered: list[Any] = []
    handles: list[Any] = []

    def on_model_init(_payload: Any = None) -> None:
        """States the joints, adds the bodies, then unregisters this half."""
        for handle in registered:
            handle.deregister()
        registered.clear()
        _REGISTRY.clear()
        _PLACED.clear()
        builder = current_builder()
        initial_joints(builder, joint_positions or {})
        _REGISTRY.update(
            add_pads_to_builder(
                builder,
                specs,
                particle_contacts=coupling == PAD_COUPLING_COUPLED,
            )
        )

    def on_physics_ready(_payload: Any = None) -> None:
        """Writes the contact the pads share and starts following their bodies, then unregisters this half."""
        for handle in handles:
            handle.deregister()
        handles.clear()
        model = NewtonManager.get_model()
        if model is None:
            raise RuntimeError("pads: PHYSICS_READY fired with no finalized model")
        apply_gel_contacts(model, material, specs[0].rig().contact_spacing())
        if any(pad.follows for group in _REGISTRY.values() for pad in group):
            NewtonManager.register_post_actuator_callback(follow_pads)
            # Warmed here rather than on the first step: a kernel compiled during CUDA-graph capture is a capture that
            # fails, and the failure is reported as an unrunnable solver rather than as a missing compile. **Seating**
            # rather than pinning, because seating is the kernel the environment's own call launches and because this is
            # the only placement a run that never resets gets: the state here is the model's first one.
            place_pads()

    registered.append(NewtonManager.register_callback(on_model_init, event=PhysicsEvent.MODEL_INIT))
    handles.append(NewtonManager.register_callback(on_physics_ready, event=PhysicsEvent.PHYSICS_READY))
    return registered[0]


def place_pads(*, verify: bool = True) -> int:
    """Seats every registered pad, undeformed, where the body it is glued to **now** carries it [-].

    The half of the attachment that cannot live inside the physics' CUDA graph, and it re-arms the carry as it goes: the
    frame it seats the gel at is the one a later carry measures its increment from
    (:func:`sensetwin.sensors.gel.place_kernel`), so a teleport is one rigid placement and not a step of drag. Which kernel
    a pad needs depends on whether its body has been *teleported* since the pad was last seated, and a captured graph
    replays the kernel it recorded — so the choice is made by whoever owns the robot's pose, and that is the environment,
    straight after the reset that writes it. The in-graph half (:func:`follow_pads`, or :func:`carry_pads` for a manager
    that carries per sub-step) then only ever states the increment that frame covers — as a velocity or as a position —
    and pins its glued face.

    **Why a reset needs this and a step does not.** A reset writes the robot's joints outright, so a pad seated before it
    stays where it was; on the next sub-step its stick vertices are pinned to the new pose and the rest of the gel is
    dragged after them, which is a stretched pad rather than a glued one. Measured on the shipped sheet, with this call
    disabled — which is the state the bug shipped in — the left gel stands **16.66 mm** from the frame its rays are stated
    in, with **1,644 of its 4,096 rays** missing and a plane that saturates the 3 mm clip, and the right gel stands
    **82.84 mm** from its own frame with **every one of its 4,096 rays** missing and a plane of exactly zero. Past the
    **10 mm** a ray travels there is nothing to read, and a missed ray is *reported as a pad at rest*, so the sensor draws
    a black panel and reports no failure at all (`tests/integration/test_tactile_pad.py`).

    Args:
        verify: Whether to read each pad back and refuse one that did not land on its frame.

    Returns:
        How many pads were seated [-]. Zero for a model with no pad, and for a pad the world holds.

    Raises:
        RuntimeError: If a pad's centre is further than :data:`PAD_SEAT_TOLERANCE` from where its own frame puts it. That
            is the kernel and the frame disagreeing about where the pad is, which is a sensor casting rays at nothing:
            read back rather than trusted, on the pattern :func:`tasks.env` reads the pads themselves with.
    """
    import numpy as np

    NewtonManager = resolve_symbol("NewtonManager")[0]
    state = NewtonManager.get_state_0()
    if state is None or state.particle_q is None:
        return 0
    # **A reset writes *joints*; ``body_q`` is what forward kinematics makes of them.** The manager runs that pass at
    # the *start* of the step that follows a reset — its own comment is that "after env resets, joint_q is written but
    # body_q is stale until FK runs" — so a seating done anywhere inside the reset itself reads the pose the *previous*
    # step ended at. Measured on the shipped sheet: the seating then lands the gel **16.66 mm** from the frame its rays
    # are stated in, and the read-back below agrees with it, because both are reading the same stale pose. So the
    # kinematics is run here, where the pose a run steps from is the question being answered. `NewtonManager.forward` is
    # the unmasked `eval_fk` (`docs/learning/recording/README.md`) and integrates nothing, so it costs one pass and changes no state
    # the next step would not have computed anyway.
    NewtonManager.forward()
    seated = 0
    for group in tuple(_REGISTRY.values()):
        for pad in group:
            if not pad.follows or pad.offset + pad.count > int(state.particle_q.shape[0]):
                continue
            if not pad.place(state):
                continue
            _PLACED.add((pad.name, pad.world))
            seated += 1
            if not verify:
                continue
            rest = np.asarray(pad.rig.rest_vertices(), dtype=np.float64).mean(axis=0)
            frame = pad.world_frame(state.body_q.numpy()[pad.body_row])
            expected = (frame @ np.append(rest, 1.0))[:3]
            landed = state.particle_q.numpy()[pad.offset:pad.offset + pad.count].mean(axis=0)
            error = float(np.linalg.norm(np.asarray(landed, dtype=np.float64) - expected))
            if error > PAD_SEAT_TOLERANCE:
                raise RuntimeError(
                    f"pad {pad.name!r} was seated on body row {pad.body_row} and its gel landed {error * 1e3:.3f} mm "
                    f"from where that body's own frame puts it (tolerance {PAD_SEAT_TOLERANCE * 1e3:.3f} mm); a pad whose "
                    f"gel is not on its frame is a sensor whose rays are cast at nothing, which reads as a pad at rest "
                    f"rather than as a failure"
                )
    return seated


def follow_pads() -> int:
    """Carries every registered pad with its body, and pins its glued face [-]; returns how many were written.

    Two jobs, and the first is a **placement per establishment of the run's pose**. Every pad's particles are created by
    the builder at the pose the USD authored, and the model's first state evaluates the joints — between the two a pad is
    somewhere its finger is not (measured on this scene: 0.44 m away, because the builder's jaw at joint zero stands where
    the run's own starting pose does not), so the gel has to be *placed* once, undeformed, before it is ever carried.
    After that it is carried by the rigid increment of its frame each step and its stick vertices are pinned to it — until
    the body is teleported, which is what :func:`place_pads` exists for and why the environment calls it after every reset.

    **Both halves, in that order, and the order is the whole point.** ``place`` and ``follow`` alone leave the rest of the
    gel to the solver, and the solver does not carry it: measured on the shipped sheet, a jaw moving at 0.2775 m/s leaves
    the coat **28.7 mm** behind its own frame, so the pad reads the arm rather than the contact
    (:meth:`sensetwin.sensors.gel.GelPad.carry`). The carry is one transform per pad and one write per vertex; the pin
    after it is then an exactness assertion rather than the mechanism.

    Called from the physics manager's post-actuator hook, so it runs **inside** the simulated step rather than around it:
    once per physics step, after the actuators and before that step's sub-steps, on a state the solver is about to
    integrate. The first call is a warm-up before the CUDA graph is captured (:func:`bind_pads`), which is also what
    compiles the kernels outside the capture.

    **A manager that carries per sub-step places and nothing else** (see the module docstring): its pads are carried by
    :func:`carry_pads` from its own sub-step seam, which runs after this hook and writes a smaller increment than this
    one would. Placing stays here either way, because a placement is per establishment of the run's pose rather than per
    sub-step.

    Returns:
        How many pads were written [-], which is what a caller checks rather than trusting the registration.
    """
    NewtonManager = resolve_symbol("NewtonManager")[0]
    state = NewtonManager.get_state_0()
    if state is None:
        return 0
    per_substep = bool(getattr(NewtonManager, "_pads_carry_per_substep", False))
    particles = int(state.particle_q.shape[0]) if state.particle_q is not None else 0
    written = 0
    for group in tuple(_REGISTRY.values()):
        for pad in group:
            if not pad.follows or pad.offset + pad.count > particles:
                continue
            key = (pad.name, pad.world)
            if key in _PLACED:
                if pad.attach == PAD_ATTACHMENT_ANCHORED:
                    # An anchored pad is held by its own glue, per sub-step, on whichever seam this manager calls —
                    # and by neither a carry nor a pin, which is the whole difference between the two attachments
                    # (`sensetwin.sensors.gel_attachment`).
                    written += int(pad.hold(state))
                elif not per_substep:
                    pad.carry(state)
                    written += int(pad.follow(state))
            else:
                _PLACED.add(key)
                written += int(pad.place(state))
    return written


def carry_pads(state: Any, dt: float) -> int:
    """Gives every seated pad its frame's velocity over one sub-step, then pins its glued face [-].

    The per-sub-step half of the attachment, and what a manager whose contact is resolved **inside** the particle solve
    calls from its own sub-step seam (see the module docstring): the same rigid increment :func:`follow_pads` teleports
    with, stated as a velocity, so that the solver's predictor is what advances the gel and the contact's relative
    translation is the frame's motion rather than zero. The pin follows it, so the glued face is still exactly on the
    frame — a velocity alone would let the gel drift off it by the solver's own error.

    A pad that has not been seated yet is skipped rather than carried: its gel is at the pose the builder put it at, and
    a velocity measured from a frame it is not on is a velocity in the wrong direction. :func:`place_pads` seats it, and
    the placement is what arms ``previous``.

    Args:
        state: The Newton state the sub-step is about to integrate; its ``particle_qd`` is written and its
            ``particle_q`` pinned.
        dt: The sub-step timestep [s]. Zero writes nothing, which is what a reset's own sub-step is.

    Returns:
        How many pads were written [-].
    """
    if state is None or dt <= 0.0 or state.particle_qd is None:
        return 0
    particles = int(state.particle_q.shape[0]) if state.particle_q is not None else 0
    written = 0
    for group in tuple(_REGISTRY.values()):
        for pad in group:
            if not pad.follows or pad.offset + pad.count > particles:
                continue
            if (pad.name, pad.world) not in _PLACED:
                continue
            if pad.attach == PAD_ATTACHMENT_ANCHORED:
                written += int(pad.hold(state))
                continue
            pad.carry_velocity(state, dt)
            written += int(pad.follow(state))
    return written


def __getattr__(name: str) -> Any:
    """Returns the two names :mod:`deps.newton_pad_coupler` creates at run time rather than at import.

    A module ``__getattr__`` rather than a re-export: the manager class does not exist until :func:`manager_class`
    builds it and its cache is rebound each time, so a copied name would be a stale one. A caller reaches them here
    as ``deps.newton_pad.<MANAGER_CLASS_NAME>`` and ``deps.newton_pad._MANAGER``.
    """
    if name in (MANAGER_CLASS_NAME, "_MANAGER"):
        from sensetwin.sensors.tactile.backends import newton_pad_coupler

        return getattr(newton_pad_coupler, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
