"""The pads a run declares, and the writes that attach them to a builder before ``finalize``.

The half of :mod:`deps.newton_pad` that runs in the ``MODEL_INIT`` window and can be tested against a real builder
without an event bus: the material a run's specs share, the body rows a bind names, the articulation a glued pad
stops colliding with, one soft body per pad per world, and the starting joints a padded run has to state.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from sensetwin.sim.upstream import resolve_symbol
from sensetwin.sensors.tactile.gel import GelMaterial, GelPad, PadSpec, add_gel_pad


def pad_material(specs: Sequence[PadSpec]) -> GelMaterial:
    """Returns the material a run's pads share, refusing a set whose contacts disagree.

    ``soft_contact_ke``/``kd``/``mu`` are **model**-level in Newton, so one model carries one particle-against-shape
    contact however many pads it has. Stating two different ones is therefore not a refinement of one pad; it is a
    statement the model cannot hold, and the refusal names both pads rather than silently taking the first.

    The stiffness is compared as the **area** statement it is (:data:`sensetwin.sensors.gel.GEL_CONTACT_PRESSURE`) and
    not as the per-particle number a solver is handed: two pads at two resolutions are the same material, and the model
    is given the one its own gel needs by :func:`apply_gel_contacts`. Two pads whose *spacings* differ are refused as
    well, because that one number cannot be two.

    Raises:
        ValueError: If two specs state different contact numbers, or their pads sample their coats differently.
    """
    if not specs:
        raise ValueError("a run with no pads has no pad material")
    first = specs[0]
    spacing = first.rig().contact_spacing()
    for spec in specs[1:]:
        mine, theirs = spec.material, first.material
        if (mine.soft_contact_pressure, mine.soft_contact_kd, mine.soft_contact_mu) != (
            theirs.soft_contact_pressure,
            theirs.soft_contact_kd,
            theirs.soft_contact_mu,
        ):
            raise ValueError(
                f"pads {first.name!r} and {spec.name!r} state different particle-against-shape contacts "
                f"({theirs.soft_contact_pressure}/{theirs.soft_contact_kd}/{theirs.soft_contact_mu} against "
                f"{mine.soft_contact_pressure}/{mine.soft_contact_kd}/{mine.soft_contact_mu}); Newton keeps that "
                f"contact on the *model*, so a run's pads share one and two are a statement it cannot hold"
            )
        mine_spacing = spec.rig().contact_spacing()
        if abs(mine_spacing - spacing) > 1e-9:
            raise ValueError(
                f"pads {first.name!r} and {spec.name!r} sample their coats {spacing * 1e3:.4f} mm and "
                f"{mine_spacing * 1e3:.4f} mm apart; the contact stiffness Newton is handed is per *particle*, so one "
                f"model cannot carry a gel at two resolutions and the number it would get is the coarser one's"
            )
    return first.material


def body_rows(builder: Any, world: int) -> dict[str, int]:
    """Returns the rows of one world's bodies in the builder's ``body_q``, keyed by body name [-].

    By the **last segment** of the label, because that is the name a task config states a bind with
    (``panda_leftfinger``) while the builder's labels are the prim paths the importer read
    (``/World/envs/env_0/Robot/panda_leftfinger``). The world is taken from ``body_world`` rather than from the label:
    both agree here, and the label is a string that a scene may spell differently, while the world index is what
    :func:`add_pads_to_builder` has to match a pad's particles to.
    """
    rows: dict[str, int] = {}
    labels = list(getattr(builder, "body_label", None) or [])
    worlds = list(getattr(builder, "body_world", None) or [])
    for row, label in enumerate(labels):
        if row < len(worlds) and int(worlds[row]) != world:
            continue
        rows[str(label).rsplit("/", 1)[-1]] = row
    return rows


def clear_particle_collision(builder: Any, body_row: int) -> int:
    """Stops the **articulation** a pad is glued to from colliding with particles [-]; how many shapes it changed.

    **A pad is glued to the finger, and a glued pad does not press against the hand it is glued to.** Newton's per-shape
    ``ShapeFlags.COLLIDE_PARTICLES`` is that statement, and without it the pad and its own hand are two bodies in contact.
    Measured on Taccel's own coarse pad, at the state the first step sees: **77 of its 98 particles** are in soft contact
    with **``.../panda_hand/collisions/collisions``** — the palm's collision mesh, which reaches down between the jaws
    where a gel pad sits — and the run is NaN before its first control step. The count is the mesh's and the collision is
    not: a lattice's particles sit in the same place, forty times as many of them, which is why this is a statement about
    the *articulation* rather than about a pad's resolution.

    The **whole articulation**, not the body the pad is bound to: the contact that was measured is with the palm, two
    links up, and a single-pad run's pad is swept by the *other* jaw, which is a sibling rather than an ancestor. So the
    set is every body of this world whose chain of joints leads to the same root, which is the simulator's own graph: a
    finger, its siblings, the arm and the hand are one, and the cups and the table — separate roots — are not, so a pad
    still collides with everything it is there to touch.

    Args:
        builder: A :class:`newton.ModelBuilder` the scene has already been added to.
        body_row: The body the pad is glued to, its row in the builder [-].

    Returns:
        How many shapes were colliding with particles and are not any more [-].
    """
    ShapeFlags = resolve_symbol("ShapeFlags")[0]
    flag = int(ShapeFlags.COLLIDE_PARTICLES)
    parents: dict[int, int] = {}
    for parent, child in zip(
        list(getattr(builder, "joint_parent", []) or []), list(getattr(builder, "joint_child", []) or [])
    ):
        parents[int(child)] = int(parent)

    def root(node: int) -> int:
        """Returns the body at the top of a chain, or the node itself when it is already there."""
        seen: set[int] = set()
        while node in parents and parents[node] >= 0 and node not in seen:
            seen.add(node)
            node = parents[node]
        return node

    wanted = root(int(body_row))
    worlds = list(getattr(builder, "body_world", []) or [])
    world = int(worlds[int(body_row)]) if int(body_row) < len(worlds) else -1
    related = {
        index
        for index in range(len(worlds))
        if int(worlds[index]) == world and root(index) == wanted
    }
    related.add(int(body_row))
    bodies = list(getattr(builder, "shape_body", []) or [])
    flags = list(getattr(builder, "shape_flags", []) or [])
    changed = 0
    for index, owner in enumerate(bodies):
        if int(owner) not in related or not (int(flags[index]) & flag):
            continue
        builder.shape_flags[index] = int(flags[index]) & ~flag
        changed += 1
    return changed



def _upgrade_box_like_convex_meshes_for_soft_pads(builder: Any) -> None:
    """Replace box-like `AudioSpecimen/adapter` CONVEX_MESH colliders with exact analytic GeoType.BOX.

    Newton's `create_soft_contacts` queries `GeoType.CONVEX_MESH` via `mesh_query_point_sign(max_dist=radius+margin=0.75mm)`,
    so soft-body particles pushing > 0.75 mm into a CONVEX_MESH can lose contact and tunnel. Analytic `GeoType.BOX`
    evaluates exact signed distance at arbitrary depth with zero tunneling while keeping precision prongs untouched.
    """
    import numpy as np
    from newton._src.geometry.types import GeoType

    s_types = getattr(builder, "shape_type", None)
    s_labels = getattr(builder, "shape_label", None)
    s_sources = getattr(builder, "shape_source", None)
    s_scales = getattr(builder, "shape_scale", None)
    if not (s_types and s_labels and s_sources and s_scales):
        return
    for idx, lbl in enumerate(s_labels):
        if not str(lbl).endswith("/AudioSpecimen/adapter"):
            continue
        if int(s_types[idx]) not in (int(GeoType.MESH), int(GeoType.CONVEX_MESH)):
            continue
        mesh = s_sources[idx]
        pts = getattr(mesh, "vertices", None)
        if pts is None or len(pts) < 8:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        sc = np.asarray(s_scales[idx], dtype=np.float64)
        lo = arr.min(axis=0) * sc
        hi = arr.max(axis=0) * sc
        half = 0.5 * (hi - lo)
        center = 0.5 * (hi + lo)
        if np.all(half > 1e-4):
            import warp as wp
            xf = builder.shape_transform[idx]
            offset_local = wp.quat_rotate(xf.q, wp.vec3(float(center[0]), float(center[1]), float(center[2])))
            builder.shape_transform[idx] = wp.transform(xf.p + offset_local, xf.q)
            s_types[idx] = int(GeoType.BOX)
            s_scales[idx] = (float(half[0]), float(half[1]), float(half[2]))
            s_sources[idx] = None
            print(f"[VBD-PAD] Upgraded {lbl} -> analytic GeoType.BOX half={half.round(5).tolist()} center={center.round(5).tolist()}", flush=True)


def _enable_particle_collision(builder: Any) -> int:
    """Marks every colliding shape as a particle contact partner; returns how many it changed [-].

    ``SolverCoupledADMM`` discovers rigid-particle contacts by filtering on ``ShapeFlags.COLLIDE_PARTICLES``, and a
    USD-imported scene sets only ``COLLIDE_SHAPES``. Without this the ADMM route builds, steps and never couples the
    pad: a grasp that silently does nothing. The pad's own articulation is exempted *after* this call by
    :func:`clear_particle_collision`, which is why this runs before the per-pad loop.
    """
    ShapeFlags = resolve_symbol("ShapeFlags")[0]
    collide = int(ShapeFlags.COLLIDE_SHAPES)
    particles = int(ShapeFlags.COLLIDE_PARTICLES)
    changed = 0
    flags = list(getattr(builder, "shape_flags", []) or [])
    for index, value in enumerate(flags):
        if int(value) & collide and not int(value) & particles:
            builder.shape_flags[index] = int(value) | particles
            changed += 1
    return changed


def add_pads_to_builder(
    builder: Any,
    specs: Sequence[PadSpec],
    *,
    device: str | None = None,
    particle_contacts: bool = False,
) -> dict[str, tuple[GelPad, ...]]:
    """Adds one soft body per pad per world to a **populated, unfinalized** builder.

    The pure half of :func:`bind_pads`: everything that has to happen between a scene being imported and ``finalize``
    being called, as a function of a builder and a list of specs, so that it can be tested against a real builder
    without the event bus or a simulated environment.

    Args:
        builder: A :class:`newton.ModelBuilder` the scene has already been added to.
        specs: The pads to add, one per sensor entry, in the run's order.
        device: The warp device the pieces that follow a body are uploaded to; ``None`` for the physics manager's own.
        particle_contacts: Whether the shapes a pad meets must be marked for ADMM's particle-contact discovery; see
            :func:`_enable_particle_collision`. The proxy route does not read the flag, so only the ADMM route states it.

    Returns:
        The pads by name, one tuple per world, in world order.

    Raises:
        RuntimeError: If a pad names a body the built scene does not carry. A pad nothing holds is a soft body that
            falls through the table for the rest of the episode, which is a picture rather than an error, so the
            mismatch is refused here where the name is still the only thing that is wrong.
    """
    import warp as wp

    if particle_contacts:
        _enable_particle_collision(builder)

    target = device if device is not None else resolve_symbol("PhysicsManager")[0].get_device()
    worlds = tuple(range(int(builder.world_count))) or (-1,)
    registry: dict[str, list[GelPad]] = {spec.name: [] for spec in specs}
    for world in worlds:
        rows = body_rows(builder, world)
        for spec in specs:
            row = -1
            if spec.bind:
                row = rows.get(spec.bind, -1)
                if row < 0:
                    raise RuntimeError(
                        f"pad {spec.name!r} is glued to body {spec.bind!r}, and world {world} of the built scene has "
                        f"no such body (it has {sorted(rows)}); a bind is a body name and not a prim path"
                    )
            placement = (spec.pos, spec.rot) if row >= 0 else None
            if row >= 0:
                # Asked of the model rather than assumed: the pad is glued to this body, so its shapes stop colliding
                # with particles before the particles exist (see `clear_particle_collision`).
                clear_particle_collision(builder, row)
            # The two poses are the same matrix composition and different frames: `spec.frame` places the pad in the
            # *body*, and what the builder is handed is where the pad lands in the **world**, because `add_soft_mesh`
            # places absolute vertices. Composed in warp rather than on the host: it is the same arithmetic and it keeps
            # one convention.
            world_frame = (
                wp.transform_multiply(builder.body_q[row], wp.transform(wp.vec3(*spec.pos), wp.quat(*spec.rot)))
                if row >= 0
                else wp.transform(wp.vec3(*spec.pos), wp.quat(*spec.rot))
            )
            builder._current_world = world  # noqa: SLF001 - see the module docstring: there is no setter
            try:
                pad = add_gel_pad(
                    builder,
                    spec.rig(),
                    pos=(float(world_frame.p[0]), float(world_frame.p[1]), float(world_frame.p[2])),
                    rot=(float(world_frame.q[0]), float(world_frame.q[1]), float(world_frame.q[2]), float(world_frame.q[3])),
                    material=spec.material,
                    name=spec.name,
                    world=world,
                    bind=spec.bind,
                    body_row=row,
                    placement=placement,
                    attachment=spec.attachment,
                    device=target,
                )
            finally:
                builder._current_world = -1
            registry[spec.name].append(pad)
    if builder.particle_count:
        # VBD reads a per-particle colouring and `finalize` does not compute one. Once for every world: the colouring
        # graph has no edge between two worlds, so one pass over all of them is the same colouring as one pass each.
        _upgrade_box_like_convex_meshes_for_soft_pads(builder)
    builder.color()
    return {name: tuple(added) for name, added in registry.items()}


def initial_joints(builder: Any, joint_positions: Mapping[str, float]) -> int:
    """Writes a run's own starting joint positions into an unfinalized builder [-]; returns how many joints it set.

    **Why a run with pads has to state where its joints start.** A pad is an elastomer slab glued to a jaw, so it is
    thicker than the gap two closed jaws leave — measured on this framework's Franka, a shipped pad stands 6.93 mm off
    its finger's face while the two faces are **0.26 mm** apart at joint zero. The builder reaches ``finalize`` and the
    solver takes one step *before* any task reset, so a padded run whose model starts at joint zero has one jaw's pad
    inside the other jaw; the first sub-step pushes the gel out by centimetres and the run is NaN before its first control
    step. The state the run means to start in is its own reset pose — ``grasp_ready_joint_pos``, which the asset config
    already carries and which nothing else writes to the *builder* — so this is where it is written.

    Joints are matched by **name expression** against the last segment of the builder's own joint labels
    (``panda_finger_joint.*``), with the semantics ``ArticulationCfg``'s own ``joint_pos`` is read with — a **regular
    expression matched at the start of the name** (``isaaclab.utils.string.resolve_matching_names_values``), not a glob:
    the framework's expressions are written that way and ``panda_finger.*`` is what matches
    ``panda_finger_joint1``. A pattern that matches nothing is not an error here — a scene without that joint is a scene
    this statement is not about — and the return value is what a caller checks.

    Args:
        builder: A :class:`newton.ModelBuilder` the scene has already been added to.
        joint_positions: Joint coordinate [rad or m] by name expression, i.e. ``ArticulationCfg``'s initial joint state.

    Returns:
        How many joints were written [-].
    """
    import re

    if not joint_positions:
        return 0
    starts = list(getattr(builder, "joint_q_start", []) or [])
    labels = list(getattr(builder, "joint_label", []) or [])
    written = 0
    for index, label in enumerate(labels):
        name = str(label).rsplit("/", 1)[-1]
        for expression, value in joint_positions.items():
            if re.match(str(expression), name) is None:
                continue
            start = int(starts[index])
            end = int(starts[index + 1]) if index + 1 < len(starts) else len(builder.joint_q)
            for slot in range(start, end):
                builder.joint_q[slot] = float(value)
            written += 1
            break
    return written
