"""The material and the pad it is built into: the conversion, the builder's own statements, the pair and friction.

The light cases of the gel tier, with no solver anywhere in the file: what a Young's modulus becomes, what a pad
becomes, which attachment a pad states and reads, and the two contact numbers a padded model must and must not
restate."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import newton

from hardware.sensors.gel import (
    GEL_ANCHOR_RADIUS,
    GEL_ATTACHMENT_PRESSURE,
    GEL_PARTICLE_RADIUS,
    GEL_YOUNG,
    PAD_ATTACHMENT_ANCHORED,
    PAD_ATTACHMENT_PINNED,
    GelMaterial,
    GelPad,
    add_gel_pad,
    apply_gel_contacts,
    lame_from_young,
)
from hardware.sensors.pad import read_pad

from _gel_scene import LATTICE, PAD


def test_the_material_is_a_conversion_and_not_the_pair_it_came_from() -> None:
    """``E`` and ``nu`` become the two Lamé parameters, and the two are a factor of three apart from their source."""
    k_mu, k_lambda = lame_from_young(GEL_YOUNG, 0.4)
    assert k_mu == pytest.approx(1.785714e5, rel=1e-6)
    assert k_lambda == pytest.approx(7.142857e5, rel=1e-6)
    assert k_mu != GEL_YOUNG and k_lambda != 0.4
    assert lame_from_young(1.0e5, 0.0) == pytest.approx((5.0e4, 0.0)), "nu = 0 has no second parameter at all"
    with pytest.raises(ValueError) as refused:
        lame_from_young(1.0e5, 0.5)
    assert "diverges" in str(refused.value)
    assert GelMaterial.from_young(2.0e5, 0.25).k_mu == pytest.approx(8.0e4)
    assert GelMaterial.from_young().k_lambda == pytest.approx(lame_from_young(GEL_YOUNG, 0.4)[1])


@pytest.mark.slow
def test_a_pad_becomes_one_soft_body_at_the_assets_own_vertex_count(rig) -> None:
    """The builder call and the slice it hands back, on a model that is only a pad."""
    builder = newton.ModelBuilder()
    pad = add_gel_pad(builder, rig, pos=(0.0, 0.0, 0.0))
    assert builder.particle_count == rig.mesh.n_vertices
    assert builder.tet_count == rig.mesh.n_tets
    assert pad.offset == 0 and pad.count == rig.mesh.n_vertices
    assert pad.slice == slice(0, rig.mesh.n_vertices)
    assert pad.name == PAD and pad.young == GEL_YOUNG

    masses = np.asarray(builder.particle_mass, dtype=np.float64)
    stuck = np.asarray(rig.fabrication.stick, dtype=bool)
    assert np.all(np.asarray(masses)[stuck] == 0.0), "a stick particle is a static one: that is the attachment"
    assert np.all(masses[~stuck] > 0.0), "and every other particle carries the elastomer's mass"

    builder.color()
    model = builder.finalize()
    assert model.particle_count == rig.mesh.n_vertices
    assert model.tet_count == rig.mesh.n_tets
    assert model.particle_q.numpy().shape == (rig.mesh.n_vertices, 3)



@pytest.mark.slow
def test_a_pad_states_which_attachment_holds_it(rig) -> None:
    """The builder half of the two attachments, and the one thing that differs: the glued face's mass.

    A pinned pad's stick particles are massless and it has no anchors; an anchored pad keeps the mass its mesh gave it,
    has one massless particle per stick vertex, and one spring each whose rest length is **zero** — which is the whole
    mechanism, because ``add_spring`` would otherwise state the distance the builder happened to place them at. And an
    anchor is a **point**: it is given a collision radius of zero rather than the builder's own default, because the two
    facts that keep it clear of the hand say nothing about the object the pad is for. Which of the two a pad gets when it
    states neither is the last thing here, and it is answered by whether the pad has a frame rather than declared once.
    """
    pinned = newton.ModelBuilder()
    pinned_pad = add_gel_pad(pinned, rig, pos=(0.0, 0.0, 0.0))
    masses = np.asarray(pinned.particle_mass, dtype=np.float64)
    stuck = np.asarray(rig.fabrication.stick, dtype=bool)
    assert pinned_pad.attach == PAD_ATTACHMENT_PINNED and pinned_pad.anchors is None
    assert pinned.particle_count == rig.mesh.n_vertices and pinned.spring_count == 0
    assert np.all(masses[stuck] == 0.0), "a pinned pad's glued face is not integrated"

    builder = newton.ModelBuilder()
    jaw = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), is_kinematic=True)
    pad = add_gel_pad(
        builder,
        rig,
        pos=(0.0, 0.0, 0.0),
        bind="finger",
        body_row=jaw,
        placement=(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])),
        attachment=PAD_ATTACHMENT_ANCHORED,
    )
    count = int(np.count_nonzero(rig.fabrication.stick))
    assert pad.attach == PAD_ATTACHMENT_ANCHORED and pad.anchors is not None
    assert builder.particle_count == rig.mesh.n_vertices + count, "one anchor per stick vertex"
    assert builder.spring_count == count, "one tie per anchor"
    assert np.all(np.asarray(builder.spring_rest_length, dtype=np.float64) == 0.0)
    assert pad.glue_ke == pytest.approx(GEL_ATTACHMENT_PRESSURE * rig.contact_spacing() ** 2)
    added = np.asarray(builder.particle_mass, dtype=np.float64)
    assert np.all(added[pad.slice][stuck] > 0.0), (
        "an anchored pad's glued face is a body of the gel: that is the state the pinned one cannot be in"
    )
    assert np.all(added[pad.count:] == 0.0), (
        "and its anchors are the kinematic particles Newton documents as 'not subject to dynamics'"
    )
    # **And they are points rather than bodies, which `mass=0.0` alone does not say.** `add_particle` sizes a particle for
    # collision from its own `radius` argument, and that argument's default is the builder's `default_particle_radius`:
    # 0.1 m, two hundred times the gel's own 0.5 mm. An anchor left at it is not a glue endpoint but a hundred-millimetre
    # sphere sitting on the mounting face, and the finger's cleared `COLLIDE_PARTICLES` flag and the solver's
    # `particle_enable_self_contact=False` between them say nothing about the object the pad exists to touch -- which is
    # what `tests/integration/test_tactile_pad_carry.py` reads as a pad that never registers a press.
    radii = np.asarray(builder.particle_radius, dtype=np.float64)
    anchors = np.asarray(pad.anchors.numpy(), dtype=np.int64)
    assert GEL_ANCHOR_RADIUS == 0.0 and np.all(radii[anchors] == 0.0), (
        f"{PAD_ATTACHMENT_ANCHORED}'s anchors are a point each, so they take no part in any contact; at the builder's own "
        f"default of {builder.default_particle_radius} m each of these {len(anchors)} is a "
        f"{builder.default_particle_radius * 1e3:.0f} mm sphere, which is "
        f"{builder.default_particle_radius / GEL_PARTICLE_RADIUS:.0f} times the {GEL_PARTICLE_RADIUS * 1e3:.1f} mm "
        f"particle the rest of the gel is, and it holds an object off the coat before the coat can be touched"
    )
    assert np.all(radii[pad.slice] == pytest.approx(GEL_PARTICLE_RADIUS)), (
        "the contrast is the measurement: the gel's own particles are the material's radius, so the anchors being zero is "
        "a statement about the glue rather than about a model no particle sized"
    )

    # **And what a pad that states neither gets**, which is the tier's own and is a question about the pad rather than
    # about the file (`hardware.sensors.gel_attachment.pad_attachment`). The two pads above state their attachment; these
    # two state none, and the difference between them is the whole rule: only one of them has a frame for an anchor.
    default = newton.ModelBuilder()
    other_jaw = default.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), is_kinematic=True)
    on_a_finger = add_gel_pad(
        default,
        rig,
        bind="finger",
        body_row=other_jaw,
        placement=(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])),
    )
    assert pinned_pad.attach == PAD_ATTACHMENT_PINNED, (
        "a pad the world holds states no attachment and is the one pad an anchor cannot hold, because "
        "`hold_kernel` writes it from a frame this pad has none of"
    )
    assert on_a_finger.attach == PAD_ATTACHMENT_ANCHORED, (
        "and a pad glued to a body and stating no attachment is the tier's own, which is the anchored glue"
    )


@pytest.mark.slow
def test_a_pad_added_twice_is_two_slices_of_one_model(rig) -> None:
    """Two pads in one model — what a two-finger gripper is — are two offsets, and each reads its own particles.

    A pad is a *slice*, so a reader that forgot the offset would hand a renderer the other finger's gel; this is the
    assertion that makes that a failure instead of a plausible picture.
    """
    builder = newton.ModelBuilder()
    first = add_gel_pad(builder, rig, pos=(-0.03, 0.0, 0.0))
    second = add_gel_pad(builder, rig, pos=(0.03, 0.0, 0.0))
    assert isinstance(first, GelPad) and isinstance(second, GelPad)
    assert first.offset == 0 and second.offset == rig.mesh.n_vertices
    assert builder.particle_count == 2 * rig.mesh.n_vertices
    assert first.slice != second.slice

    builder.color()
    model = builder.finalize()
    particles = model.particle_q.numpy()
    left = first.pad_state(particles, np.eye(4))
    right = second.pad_state(particles, np.eye(4))
    assert left.vertices[:, 0].mean() == pytest.approx(rig.mesh.vertices[:, 0].mean() - 0.03, abs=1e-5)
    assert right.vertices[:, 0].mean() == pytest.approx(rig.mesh.vertices[:, 0].mean() + 0.03, abs=1e-5)
    assert not np.allclose(left.vertices, right.vertices)


@pytest.mark.slow
def test_a_slice_that_is_not_the_pad_is_refused(rig) -> None:
    """A particle buffer shorter than the pad says so, rather than gathering a body out of another one's particles."""
    builder = newton.ModelBuilder()
    pad = add_gel_pad(builder, rig)
    builder.color()
    model = builder.finalize()
    with pytest.raises(ValueError) as refused:
        pad.pad_state(model.particle_q.numpy()[:-1], np.eye(4))
    assert "only" in str(refused.value)


@pytest.mark.slow
def test_the_pair_a_gel_meets_is_the_materials_own_number() -> None:
    """**The number the solve integrates is a *mean of two*, so stating one half states nothing.**

    VBD builds a particle-against-shape coefficient as ``0.5 * (soft_contact_ke + shape_material_ke[shape])``
    (``init_body_particle_contacts``, arithmetic for ``ke``/``kd`` and geometric for ``mu``), so the model's scalar is
    only half of the law and the other half is each rigid shape's own number — which on this stack is Newton's own
    ``ShapeConfig.ke`` = **2.5e3 N/m** and ``ShapeConfig.kd`` = **100 N s/m**, a *rigid* contact's numbers, which know
    nothing about a pad's resolution. This is the measurement that says what that costs, and it is the one the *lattice*
    made visible: the per-area statement makes the gel's own spring smaller as the coat is refined, while the shape's
    constant does not move, so the mean stops following the material at all.

    Measured on the two meshes of the same pad, the mean a bare shape would give against the material's own statement:

    ==========================  ==========  ===========  ==========  =========
    coat                        statement   pair, bare   mean/stated  damping
    ==========================  ==========  ===========  ==========  =========
    Taccel (5.8067 mm)          1000.3 N/m  1750.2 N/m   **1.75x**   **5.50x**
    shipped lattice (2.8571 mm)  242.2 N/m  1371.1 N/m   **5.66x**  **21.15x**
    ==========================  ==========  ===========  ==========  =========

    so the finer body is the *stiffer* contact by nearly six times where the material asks for four times softer, and the
    discrepancy has no bound. What `apply_gel_contacts` writes onto the shapes is what makes the mean the material, and
    this case is what fails if that write goes away.
    """
    default = newton.ModelBuilder.ShapeConfig()
    read: dict[str, tuple[float, float, float, float]] = {}
    for name in (PAD, LATTICE):
        rig = read_pad(name)
        material = GelMaterial.from_young()
        builder = newton.ModelBuilder()
        add_gel_pad(builder, rig, material=material)
        finger = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.006), wp.quat_identity()), is_kinematic=True)
        # A shape nobody states a contact material for, which is every shape a scene imports: it lands on Newton's own.
        builder.add_shape_box(body=finger, hx=0.008, hy=0.008, hz=0.004)
        builder.color()
        model = builder.finalize()
        assert float(np.asarray(model.shape_material_ke.numpy())[0]) == pytest.approx(default.ke), (
            "the shape starts on Newton's own contact stiffness, which is the half of the pair this case is about"
        )
        apply_gel_contacts(model, material, rig.contact_spacing())
        stated = float(material.contact_ke(rig.contact_spacing()))
        shape_ke = float(np.asarray(model.shape_material_ke.numpy())[0])
        shape_kd = float(np.asarray(model.shape_material_kd.numpy())[0])
        read[name] = (
            0.5 * (float(model.soft_contact_ke) + shape_ke) / stated,
            0.5 * (stated + default.ke) / stated,
            0.5 * (stated * material.soft_contact_kd + default.kd) / (stated * material.soft_contact_kd),
            shape_ke / stated,
        )
    print(
        "[pair] the coefficient a bare shape would give, over the material's own: "
        + ", ".join(
            f"{name} {bare:.2f}x stiffness and {damp:.2f}x damping ({shape:.4f}x the shape's own)"
            for name, (_, bare, damp, shape) in read.items()
        )
    )
    for name, (with_fix, bare, _, _) in read.items():
        assert with_fix == pytest.approx(1.0, rel=1e-5), (
            f"{name}: the contact the solve integrates is {with_fix:.3f}x the material's own number, so the gel the "
            f"model states is not the gel a particle meets"
        )
        assert bare > 1.5, (
            f"{name}: a shape left on Newton's own stiffness puts the pair at only {bare:.3f}x the material, so this "
            f"case cannot show what writing the shapes is for"
        )
    # And the two meshes are the point rather than either one: the same material is 1.75x wrong on a coarse coat and
    # 5.66x wrong on a fine one, which is a resolution in the *contact* that a per-area statement exists to remove.
    assert read[LATTICE][1] / read[PAD][1] > 2.5, (
        f"the lattice's bare-shape ratio is {read[LATTICE][1]:.2f}x against the coarse mesh's {read[PAD][1]:.2f}x, so "
        f"refining a coat does not move what a shape's own number does to the pair"
    )


OBJECT_MU = 3.0
"""What a *scene* states for the friction of the objects a pad grasps [-].

`tasks.kit.CONTACT_FRICTION`, and the number that makes this case's contrast a real one: it is not Newton's own default
of **1.0**, so a shape carrying it is a shape whose friction somebody stated.
"""


@pytest.mark.slow
def test_a_padded_model_does_not_restate_the_scenes_friction() -> None:
    """**Two of the gel's three contact numbers are the model's to state, and the third belongs to the object.**

    ``ke`` and ``kd`` mix as an **arithmetic mean** and the model's scalar is one half of it, so the shapes a pad can
    touch have to carry the gel's own numbers or the pair is the gel against a rigid contact's default. ``mu`` does not:
    Newton mixes it as a **geometric mean**, ``sqrt(soft_contact_mu * shape_material_mu[shape])``
    (``_average_contact_material``; the rigid-side wrapper ``evaluate_body_particle_contact`` mixes the same way), so
    the shape's number is the *object's* own friction rather than the half the model cannot state. Writing the gel's
    over it does not complete the pair — it replaces it with the gel against itself.

    **Measured, and it reached further than the gel.** A shape stating ``3.0`` read **0.5** — the gel's own number —
    after the three-array write, so a gel met that object at 0.5 where the mixing law gives **1.2247**; and
    ``shape_material_mu`` is what the MuJoCo solver reads as each geom's sliding friction
    (``newton/_src/solvers/mujoco/kernels.py``, ``geom_friction = wp.vec3f(shape_mu[shape], ..)``), so the same write
    reached the *rigid* contacts of a padded run: on the coupled play cycle **every** shape in the scene — the one shape
    that scene states 3.0 for included — read the gel's 0.5.

    The two arithmetic halves are still written, which the case beside this one is the measurement of; what this one
    holds is that the third array is left where the scene put it.
    """
    material = GelMaterial.from_young()
    rig = read_pad(PAD)
    builder = newton.ModelBuilder()
    add_gel_pad(builder, rig, material=material)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.03), wp.quat_identity()))
    builder.add_shape_box(
        body=body,
        hx=0.02,
        hy=0.02,
        hz=0.02,
        cfg=newton.ModelBuilder.ShapeConfig(mu=OBJECT_MU),
    )
    builder.color()
    model = builder.finalize()
    stated = float(np.asarray(model.shape_material_mu.numpy())[0])
    assert stated == pytest.approx(OBJECT_MU), (
        f"the object's shape reads {stated:.4f} where the scene stated {OBJECT_MU}: this case needs a shape whose own "
        f"friction somebody set, and Newton's own default of 1.0 would make the contrast a coincidence"
    )
    stiffness_before = float(np.asarray(model.shape_material_ke.numpy())[0])

    apply_gel_contacts(model, material, rig.contact_spacing())

    after = float(np.asarray(model.shape_material_mu.numpy())[0])
    assert after == pytest.approx(OBJECT_MU), (
        f"the object's own friction is {after:.4f} after a pad's contacts were applied, against the {OBJECT_MU} the "
        f"scene states: `mu` is mixed as a geometric mean, so the shape's number is the object's material and the gel's "
        f"belongs on the model alone"
    )
    assert float(model.soft_contact_mu) == pytest.approx(material.soft_contact_mu), (
        "the model's own `soft_contact_mu` is the gel's half of the pair and has to be stated"
    )
    assert float(np.asarray(model.shape_material_ke.numpy())[0]) != pytest.approx(stiffness_before), (
        "the stiffness was not written either, so this case cannot tell a missing friction write from a missing model"
    )
    pair = float(np.sqrt(float(model.soft_contact_mu) * after))
    assert pair > float(model.soft_contact_mu), (
        f"the pair a gel meets this object at is {pair:.4f}, which is not above the gel's own "
        f"{float(model.soft_contact_mu):.4f}: the coefficient the contact is limited by is a mixture of two materials "
        f"and an object with more friction than the gel has to raise it"
    )
