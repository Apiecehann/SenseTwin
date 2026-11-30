"""`deps/newton_pad.py`: the pads a run declares, the solver they need, and the three writes that attach them.

Everything here is a **real** Newton builder, model or config and nothing is simulated: the pads are added, the model is
finalized, and the assertions are about what the model carries and about the arithmetic of the kernels. The scene a pad
is attached to is `tests/integration/test_tactile_pad.py`'s.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

import newton  # noqa: E402

from deps.newton_pad import (  # noqa: E402
    MANAGER_CLASS_NAME,
    MANAGER_CLASS_TYPE,
    PAD_SEAT_TOLERANCE,
    PAD_SOFT_CONTACT_MARGIN,
    add_pads_to_builder,
    body_rows,
    carry_pads,
    clear_particle_collision,
    follow_pads,
    initial_joints,
    manager_class,
    pad_material,
    particle_contact_buffer,
    place_pads,
    soft_body_solver,
)
from hardware.sensors.gel import (  # noqa: E402
    GEL_PARTICLE_RADIUS,
    PAD_ATTACHMENT_PINNED,
    GelMaterial,
    GelPad,
    PadSpec,
    pad_frame,
)
from hardware.sensors.pad import read_pad  # noqa: E402
from tasks.move_cup.cfg import MoveCupCfg  # noqa: E402

PAD = "franka_pad_1e-05"
Q = 0.7071067811865476
STANDOFF = 0.0069253


def _spec(name: str = "pad_left", bind: str = "panda_leftfinger", **rest) -> PadSpec:
    """Returns a pad spec at the shipped placement, at the pad's own centre along the jaw.

    Pinned rather than left to the tier's own, because what these tests are about is the *model* a pad becomes — names,
    worlds, offsets and contact capacity — and an anchored pad adds a particle per stick vertex to it, which would move
    every count below for a reason that is not this module's subject.
    """
    fields = {
        "name": name,
        "pad": PAD,
        "bind": bind,
        "pos": (0.0, -STANDOFF, 0.027),
        "rot": (-Q, 0.0, 0.0, Q),
        "attachment": PAD_ATTACHMENT_PINNED,
    }
    return PadSpec(**{**fields, **rest})


def _world(builder: newton.ModelBuilder, *, worlds: int = 1, bodies: int = 1) -> None:
    """Adds ``worlds`` worlds, each with a jaw-shaped body named ``panda_leftfinger`` at the origin."""
    for _ in range(worlds):
        builder.begin_world()
        for _ in range(bodies):
            builder.add_body(
                xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
                label="panda_leftfinger",
            )
        builder.end_world()


# ------------------------------------------------------------------------------------------------------------
# The material and the specs a run states.
# ------------------------------------------------------------------------------------------------------------


def test_the_solver_a_pad_needs_is_stated_once_however_many_callers_state_it() -> None:
    """Idempotent, because two callers make the statement: a task variant and a config that derives it.

    Wrapping a wrapped block would make the *coupled* config the rigid sub-solver of another coupled pair, which is a
    solver that builds and then integrates nothing correctly — so "already coupled" is a no-op rather than a re-wrap.
    """
    physics = MoveCupCfg().sim.physics
    once = soft_body_solver(physics)
    twice = soft_body_solver(once)
    assert twice is once, "a second statement is the same statement"


def test_pads_that_disagree_about_their_contact_are_refused_and_named() -> None:
    """Newton keeps the particle-against-shape contact on the **model**, so two pads cannot state two of them."""
    same = (_spec("a"), _spec("b"))
    assert pad_material(same) == GelMaterial()

    different = (_spec("a"), _spec("b", material=GelMaterial(soft_contact_pressure=5.0e7)))
    with pytest.raises(ValueError) as refused:
        pad_material(different)
    assert "'a'" in str(refused.value) and "'b'" in str(refused.value)
    assert "model" in str(refused.value), "the refusal says why one number cannot be two"

    with pytest.raises(ValueError):
        pad_material(())


def test_the_solver_a_pad_needs_keeps_the_rigid_half_the_task_measured() -> None:
    """The coupled manager replaces the *soft* half: the rigid sub-solver is the task's own object, unchanged."""
    physics = MoveCupCfg().sim.physics
    coupled = soft_body_solver(physics)
    assert type(coupled).__name__ == "NewtonCfg"
    assert coupled.class_type == MANAGER_CLASS_TYPE
    assert manager_class().__name__ == MANAGER_CLASS_NAME, "the string names the class the helper builds"
    assert coupled.solver_cfg.rigid_solver_cfg.to_dict() == physics.solver_cfg.to_dict(), (
        "compared by value: a configclass deep-copies the nested blocks it is handed, so the object is a copy"
    )
    assert coupled.num_substeps == physics.num_substeps
    assert coupled.use_cuda_graph == physics.use_cuda_graph
    assert coupled.solver_cfg.coupling_mode == "two_way", "one-way leaves the finger unable to feel the gel"
    assert not physics.collision_cfg.soft_contact_margin == PAD_SOFT_CONTACT_MARGIN, "the task's own block is untouched"
    assert coupled.collision_cfg.soft_contact_margin == pytest.approx(PAD_SOFT_CONTACT_MARGIN)
    assert PAD_SOFT_CONTACT_MARGIN < GEL_PARTICLE_RADIUS, (
        "a gel's contact reach is its particle radius plus the margin, and a pad is glued a millimetre from its finger"
    )


# ------------------------------------------------------------------------------------------------------------
# The builder writes.
# ------------------------------------------------------------------------------------------------------------


def test_initial_joints_are_matched_by_expression_and_written_per_joint() -> None:
    """A pattern the framework writes (``panda_finger_joint.*``) is a **regular** expression, not a glob."""
    def _builder() -> newton.ModelBuilder:
        """Returns a one-joint builder: a fixed base carrying a prismatic finger."""
        builder = newton.ModelBuilder()
        base = builder.add_body(xform=wp.transform(), label="panda_hand")
        finger = builder.add_body(xform=wp.transform(), label="finger")
        builder.add_joint_prismatic(
            parent=base,
            child=finger,
            axis=wp.vec3(0.0, 1.0, 0.0),
            limit_lower=0.0,
            limit_upper=0.04,
            label="panda_finger_joint1",
        )
        return builder

    builder = _builder()
    before = list(builder.joint_q)
    assert initial_joints(builder, {"panda_finger_joint.*": 0.04}) == 1
    assert builder.joint_q != before
    assert builder.joint_q[-1] == pytest.approx(0.04)

    other = _builder()
    assert initial_joints(other, {"some_other_joint": 0.04}) == 0, "a pattern that matches nothing is not an error"
    assert initial_joints(other, {}) == 0


def test_one_pad_per_world_is_added_and_the_worlds_particles_are_contiguous() -> None:
    """The whole point of the ``MODEL_INIT`` write: N worlds are N bodies, and each world owns its own slice."""
    builder = newton.ModelBuilder()
    _world(builder, worlds=3)
    registry = add_pads_to_builder(builder, [_spec()], device="cpu")
    model = builder.finalize(device="cpu")

    assert model.world_count == 3
    assert model.particle_count == 3 * 98
    starts = [int(value) for value in model.particle_world_start.numpy()]
    assert starts[:4] == [0, 98, 196, 294], "each world's particles begin where the previous world's end"
    pads = registry["pad_left"]
    assert [pad.world for pad in pads] == [0, 1, 2]
    assert [pad.offset for pad in pads] == [0, 98, 196]
    assert all(pad.count == 98 for pad in pads)
    assert all(pad.body_row >= 0 for pad in pads)
    assert int(model.particle_colors.numpy().max()) >= 0, "VBD reads a colouring and finalize does not compute one"


def test_a_pad_whose_body_is_not_in_the_scene_is_refused() -> None:
    """A pad glued to nothing is a soft body that falls through the table for the rest of the episode."""
    builder = newton.ModelBuilder()
    _world(builder, worlds=1)
    with pytest.raises(RuntimeError) as refused:
        add_pads_to_builder(builder, [_spec(bind="panda_rightfinger")], device="cpu")
    assert "panda_rightfinger" in str(refused.value)
    assert "panda_leftfinger" in str(refused.value), "the refusal names the bodies the scene does have"


def test_the_contact_list_a_gel_needs_is_the_models_own_particle_count() -> None:
    """**The capacity `SolverVBD` will not grow**, sized from the model it is about to be handed.

    It allocates one particle-contact list *per rigid body* and says so out loud when a body fills it ("Per-body particle
    contact buffer overflowed 2712 > 256"), so a gel at a soft body's resolution overflows the default by an order of
    magnitude on the first press it is given. The cap is the model's particle count, which is the most one body can reach
    without being told how many pads share its world; a model with no particles keeps the solver's own default.
    """
    builder = newton.ModelBuilder()
    _world(builder, worlds=3)
    add_pads_to_builder(builder, [_spec()], device="cpu")
    model = builder.finalize(device="cpu")
    assert model.particle_count == 3 * 98
    assert particle_contact_buffer(model) == model.particle_count, "more than the solver's own 256, and not less"

    empty = newton.ModelBuilder().finalize(device="cpu")
    assert empty.particle_count == 0
    assert particle_contact_buffer(empty) == 256, "a model with no gel keeps SolverVBD's own default"


def test_a_glued_pad_stops_colliding_with_the_hand_it_is_glued_to() -> None:
    """``COLLIDE_PARTICLES`` on the whole articulation, which is what a gel glued to a finger means."""
    builder = newton.ModelBuilder()
    builder.begin_world()
    hand = builder.add_body(xform=wp.transform(), label="panda_hand")
    finger = builder.add_body(xform=wp.transform(), label="panda_leftfinger")
    builder.add_joint_fixed(parent=hand, child=finger, label="panda_finger_joint1")
    builder.add_shape_box(body=hand, hx=0.01, hy=0.01, hz=0.01)
    builder.add_shape_box(body=finger, hx=0.01, hy=0.01, hz=0.01)
    other = builder.add_body(xform=wp.transform(), label="cup")
    builder.add_shape_box(body=other, hx=0.03, hy=0.03, hz=0.03)
    builder.end_world()

    rows = body_rows(builder, 0)
    changed = clear_particle_collision(builder, rows["panda_leftfinger"])
    assert changed == 2, "the hand and its finger, and not the cup"

    flags = [int(flag) for flag in builder.shape_flags]
    collide = int(newton.ShapeFlags.COLLIDE_PARTICLES)
    assert not flags[0] & collide and not flags[1] & collide
    assert flags[2] & collide, "a cup a pad is there to touch keeps colliding with particles"
    assert all(flag & int(newton.ShapeFlags.COLLIDE_SHAPES) for flag in flags), (
        "the finger still collides with shapes: it is the gel that took over the contact, not the jaw that stopped"
    )


# ------------------------------------------------------------------------------------------------------------
# The seating: the one placement, and the read-back that says it happened.
# ------------------------------------------------------------------------------------------------------------


class _Manager:
    """The physics manager as :func:`place_pads` sees it: the state, and the kinematics pass it runs before seating."""

    def __init__(self, state: object) -> None:
        """Holds the state the pads are seated in and counts the forward-kinematics passes."""
        self._state_0 = state
        self.forwards = 0

    def forward(self) -> None:
        """Counts a pass; the test writes ``body_q`` itself, which is what a real pass would compute."""
        self.forwards += 1


def _seatable(monkeypatch, *, poses: list[wp.transform] | None = None) -> tuple[object, dict, object, _Manager]:
    """Builds a one-world, one-body model with a pad on it, and points :func:`place_pads` at that model.

    The manager is a stub because the seating reads exactly two things off it — ``_state_0`` and the kinematics pass it
    runs first — and no physics manager is needed to answer *where the kernel put the gel*, which is the whole question
    here.

    Returns:
        ``(state, registry, pad, manager)``.
    """
    builder = newton.ModelBuilder()
    builder.begin_world()
    builder.add_body(xform=wp.transform(), label="panda_leftfinger")
    builder.end_world()
    registry = add_pads_to_builder(builder, [_spec()], device="cpu")
    model = builder.finalize(device="cpu")
    state = model.state()
    manager = _Manager(state)
    import deps.newton_pad as module

    monkeypatch.setattr(module, "_REGISTRY", registry)
    monkeypatch.setattr(module, "_PLACED", set())
    monkeypatch.setattr(module, "resolve_symbol", lambda name: (manager,))
    return state, registry, registry["pad_left"][0], manager


def test_place_pads_seats_every_pad_on_the_pose_its_body_has_now(monkeypatch) -> None:
    """**The reset case**, which is the one a one-shot placement at ``PHYSICS_READY`` cannot answer.

    A reset writes the robot's joints outright, so a gel seated before it is left where the body used to be; the stick
    vertices are then pinned to the new pose on the next sub-step and the rest of the pad is dragged after them. Measured
    on the shipped scene, that leaves the right-hand gel **82.84 mm** from the frame its rays are stated in, where every
    one of 4096 rays misses and the sensor reads a pad at rest (`tests/integration/test_tactile_pad.py`).

    So: build, move the body, seat, and read the particles — against the *new* pose and against the old one.
    """
    state, _, pad, manager = _seatable(monkeypatch)
    rig = pad.rig
    stale = rig.mesh.vertices @ pad.placement[:3, :3].T + pad.placement[:3, 3]

    quat = wp.quat(0.0, 0.0, Q, Q)
    moved = np.array([[0.1, 0.2, 0.3, quat[0], quat[1], quat[2], quat[3]]], dtype=np.float32)
    state.body_q.assign(moved)
    before = np.linalg.norm(state.particle_q.numpy() - stale, axis=1)
    assert before.min() < 1e-5, "the build put the pad on the body's *old* pose, which is what the seating fixes"

    assert place_pads() == 1
    assert manager.forwards == 1, (
        "the kinematics runs first: a reset writes joints and body_q is stale until FK, so a seating that read it "
        "directly would seat the gel on the pose the previous step ended at"
    )
    landed = state.particle_q.numpy()[pad.offset:pad.offset + pad.count]
    frame = pad.world_frame(state.body_q.numpy()[pad.body_row])
    expected = rig.mesh.vertices @ frame[:3, :3].T + frame[:3, 3]
    assert np.allclose(landed, expected, atol=1e-5), "every vertex is on the frame the sensor's rays are stated in"
    assert np.linalg.norm(landed - stale, axis=1).min() > 0.1, "and the body carried it 0.37 m away from the old pose"

    import deps.newton_pad as module

    assert (pad.name, pad.world) in module._PLACED, "the seating is what re-arms the pin, so `follow_pads` pins from here"
    assert PAD_SEAT_TOLERANCE < GEL_PARTICLE_RADIUS, "the bound is a fraction of a particle: a seating is rigid or wrong"


def test_a_pad_that_did_not_land_on_its_frame_is_refused_and_named(monkeypatch) -> None:
    """The read-back, and the failure it exists for: **a ray that hits nothing reads as a pad at rest**.

    Nothing downstream can see this one. A gel 82 mm off its frame casts every ray past its own coat, a missed ray is
    reported as ``ray_start_level - RAY_MAX_DISTANCE`` clipped to zero, and a pad at rest reads zero as well — so a
    mis-seated pad is a *black panel* and not a failure, which is exactly how it survived a full test suite. The seating
    therefore reads its own work back, and a kernel that did not write is what this makes it say.
    """
    state, _, pad, _ = _seatable(monkeypatch)
    quat = wp.quat(0.0, 0.0, Q, Q)
    state.body_q.assign(np.array([[0.1, 0.2, 0.3, quat[0], quat[1], quat[2], quat[3]]], dtype=np.float32))

    # The write a kernel does when it does not run: the launch returns, and the particles are where they were.
    monkeypatch.setattr(GelPad, "place", lambda self, state: True)
    with pytest.raises(RuntimeError) as refused:
        place_pads()
    message = str(refused.value)
    assert pad.name in message and "rays" in message, "the refusal names the pad and says what a miss reads as"
    assert "mm" in message, "and how far off it landed, which is the number that says which half was wrong"

    assert place_pads(verify=False) == 1, "a caller may seat without the read-back, which is one device round trip"




def _pressed(*, placement: np.ndarray, pose: wp.transform, move: float) -> tuple[np.ndarray, np.ndarray]:
    """Builds one pad at ``pose``, places it, moves the body by ``move`` along x, follows, and returns the two states.

    Args:
        placement: ``(4, 4)`` where the pad sits in the body's frame [-].
        pose: The body's pose [-].
        move: How far the body is carried before the follow [m].

    Returns:
        ``(placed, followed)``, each ``(98, 3)`` float32 [m].
    """
    builder = newton.ModelBuilder()
    builder.begin_world()
    builder.add_body(xform=pose, label="panda_leftfinger")
    builder.end_world()
    rig = read_pad(PAD)
    registry = add_pads_to_builder(
        builder,
        [_spec(bind="panda_leftfinger")],
        device="cpu",
    )
    model = builder.finalize(device="cpu")
    state = model.state()
    pad = registry["pad_left"][0]
    assert pad.place(state)
    placed = state.particle_q.numpy().copy()

    moved = wp.transform(wp.vec3(pose.p[0] + move, pose.p[1], pose.p[2]), pose.q)
    state.body_q.assign(np.array([[moved.p[0], moved.p[1], moved.p[2], moved.q[0], moved.q[1], moved.q[2], moved.q[3]]]))
    assert pad.follow(state)
    followed = state.particle_q.numpy().copy()
    assert rig.mesh.n_vertices == 98
    return placed, followed


def test_place_carries_the_whole_pad_and_follow_pins_only_the_stick_face() -> None:
    """The difference between a build and a step: the first places an undeformed gel, the second pins its mounting face.

    ``rigid`` is the point of the pair — after a body has moved, every *non-stick* vertex must still be where the solver
    left it, or the glue would be a rigid attachment rather than a gel glued at one face.
    """
    pose = wp.transform(wp.vec3(0.1, 0.2, 0.3), wp.quat_identity())
    placement = pad_frame((0.0, -STANDOFF, 0.027), (-Q, 0.0, 0.0, Q))
    placed, followed = _pressed(placement=placement, pose=pose, move=0.02)

    stick = np.flatnonzero(read_pad(PAD).fabrication.stick)
    moved = np.linalg.norm(followed - placed, axis=1)
    assert np.allclose(moved[stick], 0.02, atol=1e-5), "every stick vertex was carried the whole way"
    assert np.all(moved[~np.isin(np.arange(98), stick)] == 0.0), "and no other vertex was touched"


def test_carry_moves_the_whole_pad_with_its_frame_and_the_pin_alone_leaves_the_coat() -> None:
    """**The half a moving finger needs**, and the difference from the pin: the gel is carried, not dragged.

    ``follow`` writes the glued face and leaves the coat to the solver; on a boundary that moves *continuously* the solver
    does not carry it — measured on the shipped scene, a jaw at 0.2775 m/s leaves the coat **28.68 mm** behind its own
    frame, five times the gel's own 5.93 mm thickness, so the sensor reads the arm and not the contact
    (``tests/integration/test_tactile_pad.py``). ``carry`` moves every vertex by the frame's own rigid increment instead,
    which is what keeps a pad in free space the shape it had.

    The body is moved 0.14 m and turned a quarter about ``z``, which is a placement no pin could imitate, and then the
    *same* move is made again with the pin alone — the state the bug shipped in, where the coat stays where it was.
    """
    builder = newton.ModelBuilder()
    builder.begin_world()
    builder.add_body(xform=wp.transform(wp.vec3(0.1, 0.2, 0.3), wp.quat_identity()), label="panda_leftfinger")
    builder.end_world()
    registry = add_pads_to_builder(builder, [_spec(bind="panda_leftfinger")], device="cpu")
    model = builder.finalize(device="cpu")
    state = model.state()
    pad = registry["pad_left"][0]
    rig = pad.rig

    assert pad.place(state)
    before = state.particle_q.numpy().copy()
    turn = wp.quat(0.0, 0.0, Q, Q)
    state.body_q.assign(np.array([[0.2, 0.1, 0.25, turn[0], turn[1], turn[2], turn[3]]], dtype=np.float32))
    assert pad.carry(state)
    after = state.particle_q.numpy().copy()

    frame = pad.world_frame(state.body_q.numpy()[pad.body_row])
    expected = rig.mesh.vertices @ frame[:3, :3].T + frame[:3, 3]
    assert np.allclose(after, expected, atol=1e-5), "every vertex is on the frame the sensor's rays are stated in"
    assert np.linalg.norm(after - before, axis=1).min() > 0.05, "the coat and the glued face were carried alike"

    state.particle_q.assign(before)
    assert pad.follow(state)
    pinned = state.particle_q.numpy()
    coat = rig.fabrication.coat
    assert np.allclose(pinned[coat], before[coat], atol=1e-6), "and the pin alone touches nothing but the glued face"
    assert np.linalg.norm(pinned - expected, axis=1).max() > 0.05, "so the coat is left tens of millimetres behind"


def test_a_carrying_manager_is_given_a_velocity_and_the_hook_stops_at_the_seating(monkeypatch) -> None:
    """**The sub-step route**, and the flag that selects it: the same rigid increment, stated as a velocity.

    A manager that declares ``_pads_carry_per_substep`` is carried by :func:`carry_pads` from its own sub-step seam, so
    the per-step hook seats and stops. That is not a convenience: a teleport and an advection of the *same* increment is
    a gel that moves twice, and a contact law reads the particle's step over the sub-step from a snapshot taken after a
    teleport wrote it — so a teleported pad has no step to oppose and the per-step hook is the one write that cannot
    work. Measured on the shipped sheet, the pair dies inside its first deep press where the velocity alone lifts the
    object **134.6 mm** of the tool's **150 mm** (``docs/04-hardware`` §14.7, `tests/integration/test_tactile_pad.py`).
    """
    import deps.newton_pad as module
    from deps.newton_pad import carry_pads, follow_pads

    state, _, pad, manager = _seatable(monkeypatch)
    assert place_pads() == 1
    seated = state.particle_q.numpy().copy()
    coat = pad.rig.fabrication.coat
    dt = 1.0 / 600.0

    manager._pads_carry_per_substep = True
    state.body_q.assign(np.array([[0.004, -0.002, 0.001, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
    assert follow_pads() == 0, "a carrying manager's pads are not carried by the per-step hook"
    assert np.array_equal(state.particle_q.numpy(), seated), "so nothing has moved yet"
    assert not state.particle_qd.numpy().any(), "and no velocity has been written"

    assert carry_pads(state, dt) == 1
    velocity = state.particle_qd.numpy()[pad.slice]
    # The bound is float32's own rounding and not the kernel's: the increment is a ``wp.transform`` and the divide is
    # in the particle buffer's dtype, so 0.001 / (1/600) reads 0.5999923 where the arithmetic says 0.6.
    assert velocity == pytest.approx(np.tile(np.array([0.004, -0.002, 0.001]) / dt, (pad.count, 1)), rel=1e-4)
    assert np.array_equal(state.particle_q.numpy()[coat], seated[coat]), (
        "the velocity carry leaves the coat to the solver, which is what makes the contact see the pad slide"
    )
    stick = np.flatnonzero(pad.rig.fabrication.stick)
    assert not np.allclose(state.particle_q.numpy()[stick], seated[stick]), "and the glued face is still pinned"
    assert carry_pads(state, 0.0) == 0, "a velocity is per unit time, so a reset's own zero sub-step writes nothing"

    manager._pads_carry_per_substep = False
    assert follow_pads() == 1, "a manager that does not declare it is carried by the hook, as it always was"
    assert module._REGISTRY["pad_left"][0] is pad


def test_the_pad_lands_where_its_placement_says_in_the_bodys_frame() -> None:
    """The arithmetic of a placement, read off the particles rather than off the config."""
    pose = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
    placement = pad_frame((0.0, -STANDOFF, 0.027), (-Q, 0.0, 0.0, Q))
    placed, _ = _pressed(placement=placement, pose=pose, move=0.0)
    rig = read_pad(PAD)
    expected = rig.mesh.vertices @ placement[:3, :3].T + placement[:3, 3]
    assert np.allclose(placed, expected, atol=1e-5)

    thickness = float(rig.mesh.vertices[:, 2].max())
    assert thickness == pytest.approx(0.0059253, abs=1e-7)
    assert placed[:, 1].max() == pytest.approx(-STANDOFF + thickness, abs=1e-5), (
        "the mounting face sits on the finger's own face plane, which is what makes the standoff the pad's thickness"
    )
