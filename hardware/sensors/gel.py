"""The gel pad a run puts in a Newton model: what a run states, and the one call that adds it.

A pad asset (:mod:`hardware.sensors.pad`) is a mesh and three index sets. This is what turns that into something a Newton
model can integrate: one soft body per pad per world, a Neo-Hookean material, and the **stick** mask becoming the
attachment that keeps the pad on the finger while the contact face deforms.

**What a pad is, in a model.** :class:`PadSpec` is how a run states one — an asset, the body it is glued to, and where it
sits in that body's frame — and :class:`GelPad` is what it became: a slice of the model's particle buffer, the body row
it follows, and the two arrays that make following a kernel launch rather than a host-side transform.
:func:`add_gel_pad` is the one call that makes both, from the asset and the material.

**Three files beside this one own what this one states**, because the subject is longer than one file should be:
:mod:`hardware.sensors.gel_material` is the elastomer and the three numbers a rigid shape reads of it,
:mod:`hardware.sensors.gel_attachment` is the placement arithmetic and the five kernels that write a pad into a state, and
:mod:`hardware.sensors.gel_body` is :class:`GelPad` itself, the handle those writes are made through. **Their names are
re-stated here**, so that ``hardware.sensors.gel.X`` is the tier's own spelling for every one of them and a caller does not
have to know which file a name landed in (`docs/04-hardware` §14.1, §14.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

# The three files beside this one, re-stated so that `hardware.sensors.gel.X` is the tier's own spelling of every
# name it publishes: a caller reading a docstring, a config or a test does not have to know which file a name
# landed in. Each module's docstring says what it owns.
from hardware.sensors.gel_attachment import (
    GEL_ANCHOR_RADIUS,
    GEL_ATTACHMENT_ASCENT,
    GEL_ATTACHMENT_PRESSURE,
    PAD_ATTACHMENTS,
    PAD_ATTACHMENT_ANCHORED,
    PAD_ATTACHMENT_PINNED,
    carry_frame_kernel,
    carry_kernel,
    carry_velocity_kernel,
    follow_kernel,
    hold_kernel,
    pad_attachment,
    pad_frame,
    place_kernel,
    pose_matrix,
)
from hardware.sensors.gel_body import GelPad
from hardware.sensors.gel_material import (
    GEL_CONTACT_PRESSURE,
    GEL_DENSITY,
    GEL_PARTICLE_RADIUS,
    GEL_POISSON,
    GEL_RELAXATION,
    GEL_SOFT_CONTACT_KD,
    GEL_SOFT_CONTACT_MU,
    GEL_VISCOSITY,
    GEL_YOUNG,
    GelMaterial,
    apply_gel_contacts,
    lame_from_young,
)
from hardware.sensors.pad import PadRig, read_pad

__all__ = [
    "GEL_ANCHOR_RADIUS",
    "GEL_ATTACHMENT_ASCENT",
    "GEL_ATTACHMENT_PRESSURE",
    "GEL_CONTACT_PRESSURE",
    "GEL_DENSITY",
    "GEL_PARTICLE_RADIUS",
    "GEL_POISSON",
    "GEL_RELAXATION",
    "GEL_SOFT_CONTACT_KD",
    "GEL_SOFT_CONTACT_MU",
    "GEL_VISCOSITY",
    "GEL_YOUNG",
    "PAD_ATTACHMENTS",
    "PAD_ATTACHMENT_ANCHORED",
    "PAD_ATTACHMENT_PINNED",
    "GelMaterial",
    "GelPad",
    "PadSpec",
    "add_gel_pad",
    "apply_gel_contacts",
    "carry_frame_kernel",
    "carry_kernel",
    "carry_velocity_kernel",
    "follow_kernel",
    "hold_kernel",
    "lame_from_young",
    "pad_attachment",
    "pad_frame",
    "place_kernel",
    "pose_matrix",
]

@dataclass(frozen=True, slots=True)
class PadSpec:
    """One gel pad as a run states it: an asset, the body it is glued to, and where in that body's frame.

    The body is named the way every other body-named statement in this framework is (``panda_leftfinger``), and the
    placement is in **that body's** frame, which is the frame a link's own geometry is authored in. What the placement
    decides is where the pad's own frame — ``z = 0`` the contact face, ``+z`` into the finger — lands on the link, so a
    sheet changing it is a sheet moving the sensor.

    Attributes:
        name: The pad's own name [-]: what a sensor entry is called and what a run's registry is keyed by.
        pad: The pad asset, by name in ``assets/pads`` or by path.
        bind: The body the pad is glued to, by name, or ``""`` for a pad the world holds (which is what
            :mod:`tools.diag_tactile` builds).
        pos: The pad's origin in the body's frame [m].
        rot: The pad's orientation in the body's frame, as ``(x, y, z, w)`` [-].
        material: The elastomer and how it behaves against a rigid shape.
        attachment: How the pad is held to that body [-], one of
            :data:`~hardware.sensors.gel_attachment.PAD_ATTACHMENTS`, or ``""`` for the tier's own — which
            :func:`~hardware.sensors.gel_attachment.pad_attachment` answers by what the pad is glued to. See that module
            for what each costs.
    """

    name: str
    pad: str
    bind: str = ""
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    material: GelMaterial = GelMaterial()
    attachment: str = ""

    def rig(self) -> PadRig:
        """Returns the asset this spec names, read from disk."""
        return read_pad(self.pad)

    @property
    def frame(self) -> np.ndarray:
        """Returns the placement as a 4x4 transform [-], which is what composes with a body pose."""
        return pad_frame(self.pos, self.rot)


def add_gel_pad(
    builder: Any,
    rig: PadRig,
    *,
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    material: GelMaterial | None = None,
    young: float = GEL_YOUNG,
    poisson: float = GEL_POISSON,
    name: str = "",
    world: int = 0,
    bind: str = "",
    body_row: int = -1,
    placement: np.ndarray | None = None,
    attachment: str = "",
    attachment_pressure: float = GEL_ATTACHMENT_PRESSURE,
    attachment_ascent: float = GEL_ATTACHMENT_ASCENT,
    device: str | None = None,
) -> GelPad:
    """Adds one gel pad to a Newton ``ModelBuilder`` and returns its slice of the model.

    The body arrives at ``pos``/``rot`` in the pad's own frame — ``z = 0`` is the contact face and ``+z`` runs into the
    finger — which is the frame every mask in the asset is stated in, so the pose here is what makes an attachment or a
    contact face land where a task means it to.

    Three things are set on the model rather than on the builder, and all three are the *contact*: a pad's deformation
    is mostly decided by how hard the thing pressed into it is against the gel, and Newton keeps those stiffnesses on the
    model. They are written from the material given, so one call states a pad's whole mechanical behaviour.

    Args:
        builder: A :class:`newton.ModelBuilder`.
        rig: The pad asset.
        pos: Where the pad's own origin goes [m], in the world.
        rot: The pad's orientation as a quaternion ``(x, y, z, w)`` [-], in the world.
        material: The material, or ``None`` for one built from ``young``/``poisson``.
        young: Young's modulus [Pa], read only when ``material`` is ``None``.
        poisson: Poisson ratio [-], read only when ``material`` is ``None``.
        name: The pad's own name [-]; the asset's, when nothing states one.
        world: The Newton world the pad's particles belong to [-]. The caller owns that assignment, because Newton
            reads it off the builder's *current* world rather than off an argument.
        bind: The body the pad follows, by name [-], or ``""`` for a pad the world holds.
        body_row: That body's row in the model's ``body_q`` [-], or ``-1``.
        placement: Where the pad sits in the body's frame, as ``(pos, rot)`` — a placement in the body's own axes — or
            ``None`` for a pad that does not follow. It is not derivable from ``pos``/``rot``: those are the body's pose
            in the world, this is the pad's pose in the body.
        attachment: How the pad is held to that body [-], one of
            :data:`~hardware.sensors.gel_attachment.PAD_ATTACHMENTS`, or ``""`` for the tier's own — which
            :func:`~hardware.sensors.gel_attachment.pad_attachment` answers by whether the pad has a frame, so a pad the
            world holds states none and is pinned. See that module for what each costs.
        attachment_pressure: How stiff that glue is per unit area of the mounting face [N/m^3], read only by
            :data:`PAD_ATTACHMENT_ANCHORED`; see :data:`~hardware.sensors.gel_attachment.GEL_ATTACHMENT_PRESSURE`.
        attachment_ascent: How much of one sub-step's constraint residual its multiplier takes up [-], read only by
            :data:`PAD_ATTACHMENT_ANCHORED`; see :data:`~hardware.sensors.gel_attachment.GEL_ATTACHMENT_ASCENT`.
        device: The warp device for the two arrays that make following a launch; ``None`` for warp's current one.

    Returns:
        The pad's handle, whose ``offset`` is where its particles begin.

    Raises:
        ValueError: If the material does not leave the builder with one particle per asset vertex, which would mean the
            slice is not the pad. Or if the attachment is not one this tier carries, or is :data:`PAD_ATTACHMENT_ANCHORED`
            on a pad that follows no body — an anchor is written *from* a frame, so a pad the world holds has none to
            hang from.
    """
    import warp as wp

    if attachment and attachment not in PAD_ATTACHMENTS:
        raise ValueError(
            f"a pad's attachment is one of {list(PAD_ATTACHMENTS)} or '' for the tier's own, and {attachment!r} is none "
            f"of them; a name this tier does not carry is a glue nothing writes, which reads as a gel that falls off its "
            f"finger"
        )
    attachment = pad_attachment(attachment, glued=placement is not None)
    anchored = attachment == PAD_ATTACHMENT_ANCHORED
    stated_material = material is not None
    material = material if material is not None else GelMaterial.from_young(young, poisson)
    before = int(builder.particle_count)
    builder.add_soft_mesh(
        pos=wp.vec3(*pos),
        rot=wp.quat(*rot),
        scale=1.0,
        vel=wp.vec3(0.0, 0.0, 0.0),
        vertices=[wp.vec3(*vertex) for vertex in rig.mesh.vertices.astype(np.float32)],
        indices=[int(index) for index in rig.mesh.tets.astype(np.int32).ravel()],
        density=material.density,
        k_mu=material.k_mu,
        k_lambda=material.k_lambda,
        k_damp=material.k_damp,
        particle_radius=material.particle_radius,
    )
    added = int(builder.particle_count) - before
    if added != rig.mesh.n_vertices:
        raise ValueError(
            f"a pad of {rig.mesh.n_vertices} vertices became {added} particles, so a slice of the model is not this "
            f"pad; `add_soft_mesh` adds one particle per vertex"
        )
    # The stick mask is the attachment: zero mass is what Newton's own `fix_*` flags do, and what VBD reads as a
    # particle that is not integrated. A pad glued to a *moving* finger is those same particles placed by
    # `GelPad.follow`, from the rest positions computed here. **An anchored pad keeps the mass it was added with**,
    # because the whole difference between the two is whether the glued face is a body of the gel or a boundary of it.
    if not anchored:
        for index in np.flatnonzero(rig.fabrication.stick):
            builder.particle_mass[before + int(index)] = 0.0
    rest: Any = None
    stick: Any = None
    previous: Any = None
    delta: Any = None
    anchors: Any = None
    glue: Any = None
    glue_ke: float = 0.0
    if placement is not None:
        frame = pad_frame(*placement)
        vertices = np.asarray(rig.mesh.vertices, dtype=np.float32)
        rest = wp.array(np.ascontiguousarray(vertices), dtype=wp.vec3, device=device)
        stick = wp.array(
            np.flatnonzero(rig.fabrication.stick).astype(np.int32), dtype=wp.int32, device=device
        )
        # The pad's frame as of its last placement or carry, and the increment a carry applies. On the device because
        # the carry runs inside the physics' CUDA graph, where a host pose is not reachable; identity until `place` or
        # `carry` writes them, which is also what makes a pad that is never placed read as "already there".
        previous = wp.array([wp.transform_identity()], dtype=wp.transform, device=device)
        delta = wp.array([wp.transform_identity()], dtype=wp.transform, device=device)
        placement_matrix = frame
        placement_tf = wp.transform(
            wp.vec3(float(frame[0, 3]), float(frame[1, 3]), float(frame[2, 3])),
            wp.quat(*[float(v) for v in placement[1]]),
        )
        if anchored:
            # One massless particle and one **zero-rest-length** spring per stick vertex. The anchor is where the
            # frame puts the vertex, which `hold_kernel` writes every sub-step; the rest length is zero because a
            # spring with none is `force = -ke (x - a)` and `hessian = ke I` — cubically nothing, quadratically the
            # soft position constraint a glued elastomer is held with, and *linear* only in x, which is the whole
            # reason one number per vertex can stand for a glue.
            anchors, glue_ke = _add_anchors(builder, rig, before, device, pressure=float(attachment_pressure))
            glue = wp.zeros(int(stick.shape[0]), dtype=wp.vec3, device=device)
    elif anchored:
        raise ValueError(
            f"pad {name or rig.name!r} states the {PAD_ATTACHMENT_ANCHORED!r} attachment and follows no body; an anchor "
            f"is the point a glue pulls its vertex toward, so it is written from the frame of the body the pad is glued "
            f"to — a pad the world holds has the world's frame, which does not move"
        )
    else:
        placement_matrix = None
        placement_tf = None
    return GelPad(
        name=name or rig.name,
        rig=rig,
        offset=before,
        count=added,
        world=int(world),
        bind=bind,
        body_row=int(body_row),
        placement=placement_matrix,
        placement_tf=placement_tf,
        frame0=pad_frame(pos, rot),
        rest=rest,
        stick=stick,
        previous=previous,
        delta=delta,
        young=None if stated_material else young,
        poisson=None if stated_material else poisson,
        attach=str(attachment),
        anchors=anchors,
        glue=glue,
        glue_ke=float(glue_ke),
        glue_ascent=float(attachment_ascent),
    )


def _add_anchors(
    builder: Any,
    rig: PadRig,
    before: int,
    device: str | None,
    *,
    pressure: float = GEL_ATTACHMENT_PRESSURE,
) -> tuple[Any, float]:
    """Adds one massless anchor and one zero-rest-length spring per stick vertex [-]; returns them and the stiffness.

    The two halves of :data:`~hardware.sensors.gel_attachment.PAD_ATTACHMENT_ANCHORED` that have to be in the builder:
    a particle with **zero mass**, which Newton's own words for are "a 'kinematic' particle that is not subject to
    dynamics" (``ModelBuilder.add_particle``) and which VBD skips in its predictor *and* in its local solve — the same two
    places a pinned stick vertex is skipped — and the spring that ties the glued vertex to it.

    **A zero rest length is stated rather than computed**, because ``add_spring`` derives it from the distance the two
    particles were added at, and that distance is an accident of where the builder put them: the tie that
    :func:`~hardware.sensors.gel_attachment.hold_kernel` writes is ``force = -ke (x - a)`` with ``hessian = ke I``, which
    is the rest length *zero* and nothing else.

    **Three things keep the anchors out of every contact, and the third is this function's own.** The articulation they
    hang from does not collide with particles at all (:func:`deps.newton_pad.clear_particle_collision`, which clears
    ``ShapeFlags.COLLIDE_PARTICLES`` on the whole chain), and the tier's own solver states
    ``particle_enable_self_contact=False`` — without which two of these would be coincident particles, one of them on the
    face that is about to be pressed. **Neither has anything to say about the object the pad is for**, and an anchor left
    at ``add_particle``'s own default radius is not a spring's fixed end but a hundred-millimetre sphere on the mounting
    face — so the radius is stated here, at :data:`~hardware.sensors.gel_attachment.GEL_ANCHOR_RADIUS`, because a
    ``ParticleFlags`` bit for "does not collide" does not exist to be set.

    Args:
        builder: The :class:`newton.ModelBuilder` the pad's own particles were just added to.
        rig: The pad asset.
        before: The pad's first particle in the builder [-].
        device: The warp device for the anchor index array; ``None`` for warp's current one.
        pressure: How stiff the glue is per unit area of the mounting face [N/m^3].

    Returns:
        ``(anchors, ke)``: the anchors' particle indices as a warp array [-], and one spring's stiffness [N/m].
    """
    import warp as wp

    stick = np.flatnonzero(rig.fabrication.stick).astype(np.int64)
    stiffness = pressure * float(rig.contact_spacing()) ** 2
    placed = [
        int(
            builder.add_particle(
                pos=tuple(float(value) for value in builder.particle_q[before + int(index)]),
                vel=(0.0, 0.0, 0.0),
                mass=0.0,
                radius=GEL_ANCHOR_RADIUS,
            )
        )
        for index in stick
    ]
    for anchor, index in zip(placed, stick):
        spring = len(builder.spring_rest_length)
        builder.add_spring(int(anchor), before + int(index), ke=stiffness, kd=0.0, control=0.0)
        builder.spring_rest_length[spring] = 0.0
    return wp.array(np.asarray(placed, dtype=np.int32), dtype=wp.int32, device=device), stiffness
