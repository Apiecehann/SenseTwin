"""The procedural objects a manipulation scene is built from, and the numbers they are sized by.

These are the kit's *measured* constants — the cube's edge, the die's, the bar's, the density and friction every
object is spawned with — together with the spawner each of them is built from. They are separate from :mod:`tasks.kit`
because a task family reads them without reading a scene, and because every number here is quoted by ``docs/`` and
belongs in one place; the geometry derived from these numbers is :mod:`tasks.kit_geometry`'s.
"""

from __future__ import annotations

from sensetwin.sim.backends import ColouredCuboidCfg, UsdPhysicsCollisionCfg, MassCfg, RigidBodyMaterialBaseCfg, UsdPhysicsRigidBodyCfg, RigidObjectCfg


OBJECT_DENSITY: float = 1000.0
"""Density given to every procedural object [kg/m^3].

The reference project spawns its cups with this density, so masses match across the two frameworks. It is the
*procedural* objects' density and not a physical claim about wood or ceramic: it is chosen so the numbers in
:mod:`control.scripted` are stated against objects of a known mass — a 60 mm cube is 0.216 kg.
"""

CONTACT_FRICTION: float = 3.0
"""Static and dynamic friction of every object and of the table [-].

Ported from the reference task, which sets its scene material's friction to 3.0 for ``move_cup`` (and 2.0-2.5 for its
other contact-rich tasks). It is the number a parallel-jaw grasp rests on: the jaws can only resist the object's weight
and any lateral push through friction, and the whole point of commanding the jaws *past* the object's surface is to load
that friction with a bounded normal force.

**Why this is a constant in the asset module and not ``SimulationCfg.physics_material``.** Newton resolves a contact's
friction as the **maximum** of the two shapes' values — ``newton/_src/solvers/mujoco/kernels.py``, the equal-priority
branch: ``resolved_friction = wp.max(geom_friction[g1], geom_friction[g2])``. So setting it on the *objects* is enough
to make every object-object, object-table and object-jaw contact resolve to ``max(3.0, 1.0) = 3.0``, and the robot's own
USD needs no edit. The field the reference uses, ``SimulationCfg.physics_material``, is **ignored entirely on the Newton
path** — ``isaaclab_newton`` never reads it — so binding a material to the shapes is not a stylistic preference here, it
is the only mechanism that reaches the solver.

Two earlier attempts to fix a grasp with friction produced null results, and both were null for the same reason:
Newton's ``ModelBuilder.ShapeConfig.mu`` defaults to **1.0**, so setting friction *to 1.0* measured the default against
itself, and the reading that followed — "friction is not the limit" — was an artefact of that. ``tools/diag_friction.py``
reads the friction off the built model rather than trusting the config, which is what finally caught it.
"""

CUBE_SIDE: float = 0.060
"""Edge length of the cube object [m], centred on its origin like a proxy cylinder.

Sized by the hand rather than by taste. The fingers' closed range is **0-40 mm per jaw**, so a 60 mm object is grasped at
30 mm — two thirds of the range, with room on both sides; the pads are **21 mm tall**, so their whole contact face fits
inside a 60 mm wall instead of overhanging the top edge; and at :data:`OBJECT_DENSITY` the cube weighs **0.216 kg**
(2.1 N), which is the same order as the proxy cylinder every force argument in :mod:`control.scripted` was written
against, and five times the reference cup's 0.43 N.

**Why a cube at all.** The reference cup is hollow with a **2.283 mm** wall at the shipped grasp height, which caps the
commanded press at **0.783 mm** per side, while the tool's own repeatability puts it **1.5-2 mm** off the object's axis:
the press is smaller than the error, so one pad carries the squeeze and the object is pushed out sideways rather than
held. The cup is also a **cone that widens upward**, so a symmetric squeeze acquires a downward normal
and a downward slip makes the local radius smaller — and therefore the grip weaker — which is a runaway. A cube removes
both: its faces are **vertical and parallel**, so there is no wall to stay inside of and no wedge, and the grasp force
is set by the controller's own force criterion rather than by the object's shell.
"""

CUBE_SIZE: tuple[float, float, float] = (CUBE_SIDE, CUBE_SIDE, CUBE_SIDE)
"""The cube's own ``(x, y, z)`` edge lengths [m]: the default every box helper in this module takes.

Stated as a tuple because that is what the helpers are generalised over — see :func:`cube_origin_to_top` — and because a
spawner wants the three together.
"""

DIE_SIDE: float = 0.025
"""Edge length of the **die** [m]: the cube at the size a pad's gel face still lands on it whole.

**A pad's picture cannot hold an object, and no size of object changes that.** Every pad in this tier reads a picture
narrower than its own gel face — the GelSight Mini **18.88 mm** of 20 mm
(:data:`~sensetwin.sensors.presets.calibration.PAD_FACE_WIDTH_M`), the XenseWS **16.16 mm** of 20.75 mm, and the 40 mm
reference pad **31.67 mm** of 40 mm — so a frame carries a patch of the contact, and whatever is small enough to sit
inside one is smaller than the gel pressing it, which wraps its edges. The die is therefore sized by the gel's own face:

* **wider than the 20 mm gel face** and **taller than its 24 mm face**, so the press lands on a face rather than wrapping
  an edge. At 25 mm the die clears them by 5 mm and 1 mm.
* **taller than the gel's overhang**, which is what the *table* turns on: at the grasp height the gel's lower edge reaches
  **13.05 mm** below the object's centre, so an object whose half-height is under that stands the gel past its own bottom.
  At 25 mm the die's 12.5 mm leaves the gel **0.55 mm** below it — the marginal case, measured at **0.44 mm** of table
  clearance once the descend settles. A 20 mm cube is 3.05 mm under, which is why the cube-in-plate family's object is
  30 mm (:data:`tasks.cube_plate.assets.CUBE_SIDE`).

**And the picture does not carry the object's boundary either, which is measured rather than assumed.** On the simplest
press a pad can be given — a flat **16 mm** square indenter, square on a pinned pad, whose own edge is the only boundary
in the plane — the plane's **0.0444 mm** peak is stepped across that edge by **0.000485 mm**, *less* than the
**0.000514 mm** it steps anywhere, while the press's extent is the object's own (**23.36 %** of pixels above half the peak
against a **25.52 %** footprint). What a picture carries is the object's *print* (`tools.diag_tactile`, measured on the
40 mm reference pad; `docs/sensors_and_calibration.md` has the numbers).

**Why a die and not just a smaller cube.** Both are named objects with their own grasp, and two different things size
them: :data:`CUBE_SIDE` is sized by the *hand* — the fingers' 40 mm range, the gel's standoff inside it — while the die is
the same solid at 25 mm, where the gel's whole face still lands on one face of it.
"""

BAR_SIZE: tuple[float, float, float] = (DIE_SIDE, DIE_SIDE, CUBE_SIDE)
"""The **bar's** own ``(x, y, z)`` edge lengths [m]: 25 mm across the closing axis, 25 mm deep, 60 mm tall.

The bar is the same solid as the die stretched until the gel's face has an object under all of it, and its three numbers
are three separate requirements rather than a size:

* **25 mm across the closing axis**, which is where the radius the jaws close around comes from, and it is above the
  gel's 20 mm face so the press stays on the object rather than wrapping its edge.
* **60 mm tall**, and the height is what keeps the gel's face on the bar: a pad's gel is 24 mm tall and its lower edge
  reaches 13.05 mm below the grasp point, so an object shorter than that has the gel pressed on its top and bottom edges
  and standing past its bottom (the die's 25 mm sits 0.55 mm inside that bound — :data:`DIE_SIDE`). A 60 mm bar has both
  edges clear: its own top is 19.05 mm above the gel's upper edge and its bottom 16.95 mm below the gel's lower one.
* **25 mm deep**, the dimension across the other horizontal axis, which keeps the object square under the pads.

Its edges are **not** in a picture, and no size puts them there: every pad here reads a window narrower than its own gel
face, so a frame carries the bar's *print* (:data:`DIE_SIDE` carries the measurement, and the 40 mm reference pad's
16 mm indenter press is where it comes from).
"""

CUBE_COLOUR: tuple[float, float, float] = (0.35, 0.18, 0.07)
"""The cube object's paint, as **linear** RGB [-].

Linear, because that is the convention the primvar it is authored into (``primvars:displayColor``) is read in. Measured
end to end: the model's colour row for the mesh comes out ``(0.6262, 0.4614, 0.2934)`` — the sRGB encoding of exactly
these three numbers — and a rendered frame reads the object's top face as ``rgb 124, 91, 60``, the same colour under one
light factor (0.775) from both cameras at different distances (``tools/diag_camera.py``). A mid wood brown that still
takes shading; a saturated brown at full value clips its highlights flat and reads as a silhouette.

**It is a ``displayColor`` and not a visual material, and that is a measurement rather than a preference.** A shape's
colour reaches the ray tracer through Newton's per-shape colours, which Isaac Lab fills from the USD: a shape with an
**OmniPBR** material takes that material's ``diffuse_color_constant``, a shape with **no bound material** takes
``primvars:displayColor`` (or a neutral 18 % grey), and any other material is ignored. Measured on this cube,
``CuboidCfg.visual_material`` creates a ``UsdPreviewSurface`` prim that is **never bound** to the mesh, so the object was
not "another material" — it was no material, and it rendered the same grey with the material as without it (the model's
colour row for the mesh was ``0.4614`` grey, the sRGB encoding of 0.18; ``tests/deps/test_visual.py`` pins the rule).

**It is a visual property only.** The object's ``physics_material`` (friction) is a separate slot on the same spawner
and is untouched, so the paint cannot move a contact number. Objects stay distinguishable by slot index and by position,
which is what a task and its observations use, and not by their tint. Asserted where it shows rather than where it is
configured: `tests/integration/test_camera_render.py` reads the colour off a rendered frame and requires the channels to
be one light level of this albedo.
"""

CUBE_GRASP_CLEARANCE: float = 0.02373
"""Height of the tool point above a **solid** object's top face at the grasp [m] — 23.73 mm, not the die's 32.45.

The cube's own clearance, and separate from the reference cup's because the two objects constrain the height
differently — the numbers are measured rather than preferred. Two facts fix the cube's, and the second is what the value
comes from:

* **The palm's underside is 7.57 mm *below* the tool point.** That is the collision mesh's own lowest vertex in the
  grasp pose, measured, and it is why the constant is not a clearance: at a 10 mm tool
  height the tool sat 40.9 mm above the cube's centre and the palm cleared the cube's top face by **2.43 mm**. This
  height gives **16.16 mm**, so at the cube's size the palm is not the binding constraint.
* **The pads' flat inner face is 36.17-53.73 mm below the tool point** — 17.56 mm tall, the measured 17.4 x 17.6 mm
  face, at the *tip* of the finger rather than beside it. The tool height is nothing but where that window lands on the
  cube, and the rule is **the window clears the object's centre of mass**: 53.73 mm above the cube's origin puts the
  window's *lower edge* on the mass, so the whole loaded face is above it and the cube hangs from the grip instead of
  balancing on it.

**The rule is a measurement, and what it measures is where the window lands.** Swept over the coupled tactile play cycle —
the carry `tests/integration/test_tactile_pad.py` runs — the tool height above the cube's origin against the object's motion
in the hand's frame over the first 60 steps of the lift reads **19.73 / 15.68 / 10.63 / 6.72 / 6.38 / 6.79 / 6.07 mm** of
slide at **40.5 / 44.5 / 48.2 / 52.2 / 53.9 / 56.2 / 60.1 mm** — but only at the viscosity the *material* states. At
**29.76 Pa s**, the number a sheet that carries an object gives its pads, the same seven heights read
**1.03 / 0.89 / 0.69 / 1.18 / 0.71 / 0.62 / 0.68 mm** and turn no more than **1.43 deg** at any of them, which is one run's
own sampling rather than a trend. 53.73 mm is the lowest height whose window clears the mass —
:func:`hardware.robots.franka.top_grasp_patch` answers that directly — and the old 48 mm put its lower edge 5.73 mm
*below* the mass with the face's centre 3.05 mm above it.

**So the height is a geometry, and the slide it appeared to explain was the coat's.** A window across the mass is what
loads a coat that cannot follow its frame — at the material's own viscosity the slide falls monotonically below the
crossing and saturates at **6.1-6.8 mm** above it — and a coat that *can* follow its frame reads the same at either
height: **0.69 mm** at 48.2 mm against **0.71 mm** at 53.9 mm in the sweep above. The rotation follows the same rule,
read by the recording tool's
own overlay (`tools/render_video.py`, the maximum over the carry): **1.07 deg** whole at this height with **0.06** of it
across the closing axis, against **4.51 / 0.10** at this height and **5.31 / 1.40** at 48 mm, both at the material's own.
The height is therefore the lever for *where the pads hold the object*, and the spin about the free axis is the gel's.

**Cost: none measurable to the task.** On the paired sixteen-layout design the shipped height scores **16/16**, and the
cylinder scores **16/16** both at its own height and at the 55 mm it used to grasp at: the score is saturated and blind
to the carry, so it is not the measurement either height is chosen on.

**What it moves besides the palm.** For a top grasp the controller builds the release height from the same
``grasp_z_offset`` (``control/scripted.py``, and the side branch there says so explicitly), so raising the grasp raises
the release by the same 5.73 mm — which is an identity rather than a cost, because the place waypoints are ``goal +
grasp_z_offset``: the object's origin lands on the goal at any height. Separating the two roles for a top grasp is what
:attr:`tasks.cfg`'s place waypoint height now does.

**And it does not transfer to a shorter object**, which is what :data:`DIE_GRASP_CLEARANCE` is: the pads' face is a fixed
window below the tool point, so a rule about where that window lands only holds while the object is tall enough to meet
it. A 25 mm die grasped where this rule puts a cube has the window's lower **5.0 mm** through the table, which is what
the die's own rule avoids.
"""

DIE_GRASP_CLEARANCE: float = 0.03245
"""Height of the tool point above the **die's** top face at the grasp [m] — 32.45 mm, not the cube's 23.73.

A top grasp does not contact the object wherever the tool happens to stand: the pads' flat inner face is a fixed window
**36.17-53.73 mm** below the tool point (:data:`hardware.robots.franka.FRANKA_PAD_FACE_BELOW_TOOL`), 17.56 mm tall, and
it is that window which has to land on the object. The cube is 60 mm, so its :data:`CUBE_GRASP_CLEARANCE` can be read
either as "23.73 mm above the top face" or as "the window's lower edge on the object's middle" — both give **53.73 mm**,
and the agreement is a coincidence of the cube's size rather than a rule.

**The two objects take opposite readings of the same window, and it is their heights that decide which.** The window is
36 % of a cube's face, so a cube can be grasped with the whole of it *above* the mass; it is 70 % of a die's, so a die
cannot — putting a die's window there leaves its lower **5.0 mm** below the die's own bottom, inside the table. A die's
height therefore comes from the reading a short object can take, and it is the *other* one: the window's **midpoint on
the die's own middle**, `FRANKA_PAD_FACE_MID` = **44.95 mm** above the die's origin, i.e. 32.45 mm above its top, which
is also the number the task *releases* at. Measured, a 25 mm die squeezed between two 40 mm pads with one edge loaded
**tilts** instead of pressing flat — one pad then reads the upper half of its own face and the other the lower half, with
no edge of the die in either picture.
"""

BAR_GRASP_CLEARANCE: float = 0.01495
"""Height of the tool point above the **bar's** top face at the grasp [m] — 14.95 mm, by the die's own rule.

That rule is "the window's midpoint on the object's own middle": ``0.04495 - height / 2``, which is **32.45 mm** for a
die's 25 mm and **14.95 mm** for a bar's 60 mm. A bar is the cube's height and does not take the cube's rule: what
decides that one is where the window's *lower edge* lands on a solid **box**, and a bar's own width is the die's bound
rather than the window's (see the bar's own case in `tests/tasks/test_move_cup_objects.py`).
"""

ROD_GRASP_CLEARANCE: float = 0.01495
"""Height of the tool point above the **rod's** top face at the grasp [m] — 14.95 mm, the bar's own number.

The same rule at the same height, and the coincidence is the point rather than a copy: what the rule reads is the
distance from the tool point to the object's *middle*, so two objects 60 mm tall are grasped at the same height whether
the pads land on a **face** or on a **line**. What the rod changes is which of the two they do
(:data:`tasks.move_cup.assets.ROD_RADIUS`); where the pads land on it does not move.
"""

GRASP_INTERFERENCE_SOLID: float = 0.002
"""Commanded penetration of each jaw past a **solid** object's surface at the grasp [m].

The cube's counterpart of a shell object's press, and the reason the cube is worth having. For a hollow reference cup
the press is not a choice: the wall at the shipped grasp height is **2.283 mm**, so the press is
``min(4 mm, wall - margin)`` = **0.783 mm** per side — smaller than the **1.5-2 mm** the tool arrives off the object's
axis, which is why one pad carried the whole squeeze and the cup was pushed out sideways rather than held. A solid
object has no wall to stay inside of, so the press is set by the force it produces instead.

Two millimetres, from two measurements. The five-press contact law puts a **15 N** grip — the controller's own criterion
— at **~1.3 mm** of interference, so 2 mm is past it with margin; and the one measured point on the other side is
**4 mm -> 376 N**, which is the vice the press must stay short of. The close walks toward this endpoint at
:data:`~control.scripted.GRIPPER_PRESS_STEP`, so reaching 1.3 mm takes ~26 control steps inside the close's 60-step
budget, and the controller's criterion stops the press there and holds that width.
"""

SIDE_GRASP_TABLE_MARGIN: float = 0.005
"""How far a side grasp's palm must clear the table [m].

A side grasp's palm hangs ``FRANKA_PALM_LOWEST_BELOW_TOOL_SIDE`` = 32 mm below the tool point, so the tool's height
above the table is what keeps the palm out of it. The bound is real and measured: at 30 mm above a cup's base — 2 mm of
penetration — the palm's contact sensor reads **613 N**, which is the table and not the object. 5 mm is that
measurement's own margin, expressed so a *derived* height can respect it.
"""


def contact_material(friction: float = CONTACT_FRICTION) -> RigidBodyMaterialBaseCfg:
    """Returns the physics material bound to every object and to the table.

    Args:
        friction: Static and dynamic friction coefficient [-]. Applied to both, so the object neither slides nor
            creeps under the jaws.

    Returns:
        A rigid-body material config. Its other fields are left at their defaults, and in particular it carries no
        density, so binding it does not disturb the mass the mass-properties API already sets.
    """
    return RigidBodyMaterialBaseCfg(static_friction=friction, dynamic_friction=friction)


def cube_spawn_cfg(
    display_color: tuple[float, float, float] | None = CUBE_COLOUR,
    size: tuple[float, float, float] = CUBE_SIZE,
) -> ColouredCuboidCfg:
    """Returns the cube's spawner.

    Args:
        display_color: The paint to author as ``primvars:displayColor``, or ``None`` to author nothing; see
            :data:`CUBE_COLOUR`.
        size: The box's own ``(x, y, z)`` edge lengths [m]; see :func:`cube_origin_to_top`.

    Returns:
        The configured :class:`~deps.ColouredCuboidCfg`.
    """
    return ColouredCuboidCfg(
        size=size,
        rigid_props=UsdPhysicsRigidBodyCfg(),
        collision_props=UsdPhysicsCollisionCfg(),
        mass_props=MassCfg(density=OBJECT_DENSITY),
        physics_material=contact_material(),
        display_color=display_color,
    )


def cube_object_cfg(
    prim_path: str,
    position: tuple[float, float, float],
    display_color: tuple[float, float, float] | None = CUBE_COLOUR,
    size: tuple[float, float, float] = CUBE_SIZE,
) -> RigidObjectCfg:
    """Returns a whole cube rigid-object config, ready to be a scene field.

    Args:
        prim_path: Prim path of the object, e.g. ``"{ENV_REGEX_NS}/Cube"``.
        position: World position of the cube's origin at spawn [m].
        display_color: The paint to author; see :func:`cube_spawn_cfg`.
        size: The box's own ``(x, y, z)`` edge lengths [m]; see :func:`cube_origin_to_top`.

    Returns:
        The object's config.
    """
    return RigidObjectCfg(prim_path=prim_path, spawn=cube_spawn_cfg(display_color, size), init_state=RigidObjectCfg.InitialStateCfg(pos=position))
