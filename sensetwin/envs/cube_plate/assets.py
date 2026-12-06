"""Assets for the cube-in-plate task: the plate, and the cube the scene kit already defines.

The cube is :mod:`tasks.kit`'s — a 60 mm procedural box, the object every grasp in this project is written against — so
this module adds the *plate* and the two objects' placement on the table. The plate is procedural too, so the task needs
no asset in the cache and is runnable (and testable) with an empty one.

**The plate is a disc, not a dish, and that is a limitation worth stating.** A plate with a raised rim — the shape the
word means — is a **concave** body, and every spawner this scene has builds a convex primitive: a cylinder's collider is
its silhouette, so a modelled rim would be a mesh whose *collision* is its convex hull, and the cube would come to rest
on the rim's plane, floating above the floor of the dish. Authoring a real dish means a mesh asset with a decomposition
or an SDF, which is a piece of work with its own measurements. What ships is therefore a **flat disc** whose *footprint*
is the containment condition: the cube has to be picked up, carried, and set down with its whole footprint over the
plate, which is the task as a policy sees it — the plate is the region, and the region is round.

**Sizes, and where they come from.** A 150 mm plate beside a 60 mm cube on a table 1.2 m long: the cube's centre may be
up to ``PLATE_RADIUS - half diagonal`` from the plate's axis for its *whole footprint* to be over the plate, which is
33.0 mm of placement tolerance — three times the 10 mm the "beside the reference cup" task allows, deliberately, because
this task's difficulty is the carry and the set-down rather than a millimetre of alignment. The plate is 8 mm thick,
which is the number that makes "on the plate" distinguishable from "on the table" at all
(:func:`plate_usable_radius`, :data:`~tasks.cube_plate.success.place_on_plate_success`'s height test), and it is spawned
with its origin at its centre like every other centred primitive, which is why the goal height is a *sum*
(:func:`place_z_offset`) rather than the plate's own pose.
"""

from __future__ import annotations

import math
from typing import Any

from sensetwin.sim.backends import UsdPhysicsCollisionCfg, ColouredCylinderCfg, MassCfg, UsdPhysicsRigidBodyCfg, RigidObjectCfg, configclass
from sensetwin.sensors.tactile.contact import FINGER_BODIES
from sensetwin.envs.kit import CUBE_SIDE, TABLE_BODY, TABLE_HEIGHT, TaskSceneCfg, contact_material, cube_object_cfg

__all__ = [
    "CONTACT_DIMENSION_BODIES",
    "CUBE_BASE_XY",
    "CUBE_HALF_HEIGHT",
    "HYDROELASTIC_BODIES",
    "OBJECT_NAMES",
    "PLATE_COLOUR",
    "PLATE_DENSITY",
    "PLATE_OFFSET_Y",
    "PLATE_RADIUS",
    "PLATE_THICKNESS",
    "CubePlateSceneCfg",
    "build_objects",
    "cube_half_height",
    "place_z_offset",
    "plate_object_cfg",
    "plate_origin_to_top",
    "plate_spawn_z",
    "plate_top_height",
    "plate_usable_radius",
]

OBJECT_NAMES: tuple[str, ...] = ("cube", "plate")
"""The scene's objects, in **slot order**: slot ``0`` is the object that moves, slot ``1`` the object it moves onto.

The slot order is the contract, not the names: the MDP's ``target_slot`` and ``reference_slot`` arrays hold ``0`` and
``1`` for every environment, and every observation, reward and kernel reads the object it is about through one of them.
"""

CUBE_BASE_XY: tuple[float, float] = (0.48, 0.00)
"""Where the cube spawns: the centre of the table's working area [m], in the robot base frame.

The same point the cup family's middle cup occupies, and the point the arm's own reach is centred on: the reference
layout's three cups sit at 0.36, **0.48** and 0.60 m with the goal beside them, so this is the middle of the region the
task's measurements were taken in.
"""

PLATE_RADIUS: float = 0.0594
"""Outer radius of the plate [m] — a 12 cm plate, 0.66x the 18 cm one this task shipped first.

**The size is the task's placement tolerance, and that is what it is chosen for.** Only the plate's *footprint* matters
to the success predicate: the usable radius is ``PLATE_RADIUS - 0.0424`` (the cube's half diagonal, so the cube's whole
body has to be over the plate), which is **17.0 mm** here against 32.6 mm at 0.075 m and 47.6 mm at 0.090 m. The
scripted expert's set-down error is spread over that scale, so its success rate follows the size — measured at 32
layouts per sample (``docs/02-tasks`` §9):

=================================  =========================  ==========================================
plate radius [m] / diameter           usable footprint [mm]      expert's placements
=================================  =========================  ==========================================
0.075 (15 cm)                        32.6                       22/32  (68.8%)
0.090 (18 cm)                        47.6                       31/32  (96.9%), and 20/20 in three collections
**0.0594 (12 cm), shipped**          **17.0**                   **69/96 over three seeds (71.9%)**
=================================  =========================  ==========================================

The grasp is *not* what moves with the size: with the plate parked 35 cm away, or pinned to one side, the expert still
lifted the cube in **32 of 32** layouts. Every failure is the set-down, and a set-down that misses is a cube left beside
the plate rather than on it.
"""

PLATE_THICKNESS: float = 0.008
"""Thickness of the plate [m].

Not a cosmetic number, and **not scaled with the radius**: it is what separates "on the plate" from "on the table
beside it", and the success predicate's height tolerance has to be smaller than it (see
:mod:`tasks.cube_plate.success`). At the shipped 8 mm the margin is 4 mm and the two states are 8 mm apart; a plate
scaled to 0.66x in *every* dimension would be 5.3 mm thick and the separation would be 1.3 mm.
"""

PLATE_OFFSET_Y: float = 0.17
"""How far to the side of the cube the plate spawns [m].

Far enough that the plate's rim clears the cube's own footprint by 6.8 cm at the nearest offset, so the carry is a real
traverse rather than a nudge; and inside the region the arm's measurements cover (the cup family places goals up to
10 cm to the side at the same ``x``, and the arm reaches 0.52 m from its base here against a 0.85 m span).
"""

PLATE_COLOUR: tuple[float, float, float] = (0.78, 0.77, 0.74)
"""The plate's paint, as **linear** RGB [-]: a ceramic off-white.

Painted for the same reason the cube is, and with one more: the table is a neutral 18 % grey and so is an unpainted
primitive, so a plate left unpainted would be a *low-contrast* disc under a camera — the one observation a camera
conditioned policy has, made ambiguous by the scene rather than by the task. See
:data:`tasks.kit.CUBE_COLOUR` for why this is a ``primvars:displayColor`` and not a visual material.
"""

PLATE_DENSITY: float = 2500.0
"""The plate's density [kg/m^3] — stoneware, the same material at every size.

At the shipped 12 cm the plate is **0.222 kg** against the cube's 0.216 kg — about as heavy as the object placed on it,
where an 18 cm plate was 0.353 kg. That is a real consequence of the smaller plate and not a setting: the material is
the material, and a plate that weighs what the cube weighs is one the placement can nudge, so the *measured* rate in
``docs/02-tasks`` §9 is the number to read rather than this ratio.
"""

CUBE_HALF_HEIGHT: float = 0.5 * CUBE_SIDE
"""How far the cube's bottom sits below its origin [m]; the cube is centred on its origin."""

HYDROELASTIC_BODIES: tuple[str, ...] = (*FINGER_BODIES, *OBJECT_NAMES, TABLE_BODY)
"""The bodies whose colliders take Newton's hydroelastic contact model, as body-label substrings.

The two pads, both objects **and the table**. Newton takes the hydroelastic path only for a pair whose *both* shapes are
flagged, so this list is a list of contact pairs: pad-cube (the grasp), and cube-table and plate-table (the support).

**The table is the entry this list was missing, and the symptom was the plate flying off a table nothing touched.**
A point contact cannot carry a moment, which the grasp half of this docstring has always said; what was not noticed is
that it cannot carry the *disc* either. The plate is a **cylinder** (*GeoType.CYLINDER*, this scene's only non-box
collider), and a cylinder's narrow phase against the table's box returns the single deepest point per step — measured
on the built model, one contact carrying **0.00 N** while the plate sat at exactly its spawn height, against the four
the cube's box gets. A disc balanced on one point is a knife edge: the same binary, the same seed and the same
``PYTHONHASHSEED`` ran the plate to **4.000 mm for 100 steps** in one process and to **2.12 mm at step 60, 168.6 mm at
step 80** in another, while the cube's own trace agreed to **0.01 mm** in both. Once the plate leaves, the wandering
contact stops being generated at all and it falls through the 50 mm table at **-45 m/s**. The counterfactual fixes the
diagnosis and not the symptom: spawning the plate as a box makes it stable (**2.9-3.1 mm** over 300 steps) but deletes
the cylinder, and a world that cannot rest a cylinder on a table is not a simulation of this one.

With the table flagged, the same 300-step episode reads the plate at **4.000 mm and 0.000 m/s for every step**, and the
cube resting at **30.00 mm** instead of sagging 0.35-2 mm, because its 2.1 N now goes into a pressure manifold rather
than into four points of a 2500 N/m spring. The grasp improves for the same reason: the pads' press rises from
**0.41-0.68 mm** of the commanded 2 mm to **1.05-1.89 mm**, since the cube no longer sinks away from the close.

**What moves out of the point-contact path, and what it costs.** :attr:`~tasks.cfg.ManipulationTaskCfg.contact_ke` and
``contact_kd`` were the support's spring and are now inert for object-table and plate-table in this family (they still
carry object-object, object-arm and pad-table). Object-object is untouched: only the pairs this list names get the
model, and the table's presence does not put two objects in it.
"""

CONTACT_DIMENSION_BODIES: tuple[str, ...] = OBJECT_NAMES
"""The bodies whose colliders get a full contact dimension (``condim=6``), as body-label substrings.

Both objects — the cube because a grip is what rotates it, and the plate because the placed cube settles on it and
MuJoCo reads ``friction[1]`` (the torsional lever) only at ``condim >= 4``. Newton resolves a pair's dimension as the
**maximum** of the two shapes', so flagging the objects covers object-object and object-table contacts while the pads
keep MuJoCo's default of 3.
"""


def cube_half_height() -> float:
    """Returns how far the cube's bottom is below its origin [m]; see :data:`CUBE_HALF_HEIGHT`."""
    return CUBE_HALF_HEIGHT


def plate_origin_to_top() -> float:
    """Returns the height of the plate's top surface above its own origin [m].

    The plate is a cylinder, which the spawner centres on its origin, so its top is half its thickness up. This is the
    offset the success kernel and the pure predicate both add to the plate's live pose.
    """
    return 0.5 * PLATE_THICKNESS


def plate_spawn_z() -> float:
    """Returns the height of the plate's origin at spawn [m]: centred, so half its thickness above the surface."""
    return TABLE_HEIGHT + 0.5 * PLATE_THICKNESS


def plate_top_height() -> float:
    """Returns the height of the plate's top surface above the **table** [m]."""
    return TABLE_HEIGHT + PLATE_THICKNESS


def plate_usable_radius() -> float:
    """Returns how far the cube's centre may be from the plate's axis with its whole footprint still over the plate [m].

    ``PLATE_RADIUS`` less the cube's **half diagonal** (42.4 mm), because it is the corner of the footprint that leaves
    the disc first, not the face: a cube rotated 45 degrees about its vertical axis needs its diagonal to fit. That is
    the strictest form of "on the plate" and the one the task's success uses; a looser test — the cube's *centre* inside
    the radius — would call a placement successful while a third of the object hung over the edge.
    """
    return PLATE_RADIUS - math.sqrt(2.0) * 0.5 * CUBE_SIDE


def place_z_offset() -> float:
    """Returns how far above the **plate's origin** the cube's origin belongs, once it is on the plate [m].

    The number that turns "put it on the plate" into the controller's and the reward's goal point: the plate's top
    surface, plus half the cube (its origin is its centre), less the plate's own origin height — 8 + 30 - 4 = **34 mm**.

    It is a *height above the reference object's origin* because that is what a placement goal is: the cup family's
    equivalent is 0, since it puts its object at the reference cup's height on the table, and this task puts its object
    one plate-thickness-plus-half-a-cube higher. ``control.scripted`` reads it as ``place_z_offset``.
    """
    return plate_top_height() + CUBE_HALF_HEIGHT - plate_spawn_z()


def plate_object_cfg(position: tuple[float, float, float]) -> RigidObjectCfg:
    """Returns the plate's rigid-object config.

    Args:
        position: World position of the plate's origin at spawn [m].

    Returns:
        The plate's config.
    """
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Plate",
        spawn=ColouredCylinderCfg(
            radius=PLATE_RADIUS,
            height=PLATE_THICKNESS,
            rigid_props=UsdPhysicsRigidBodyCfg(),
            collision_props=UsdPhysicsCollisionCfg(),
            mass_props=MassCfg(density=PLATE_DENSITY),
            physics_material=contact_material(),
            display_color=PLATE_COLOUR,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=position),
    )


def build_objects() -> dict[str, RigidObjectCfg]:
    """Builds the scene's object configs, keyed by scene asset name, in :data:`OBJECT_NAMES` order.

    The default poses are the deterministic ones — cube at the centre, plate on the left — which is what a config
    carries before any reset has drawn a side; the environment resamples both at every reset
    (:mod:`tasks.cube_plate.reset`).

    Returns:
        Asset name (``"cube"``, ``"plate"``) to config.
    """
    return {
        "cube": cube_object_cfg("{ENV_REGEX_NS}/Cube", (*CUBE_BASE_XY, 0.5 * CUBE_SIDE)),
        "plate": plate_object_cfg((CUBE_BASE_XY[0], PLATE_OFFSET_Y, plate_spawn_z())),
    }


@configclass
class CubePlateSceneCfg(TaskSceneCfg):
    """Scene: the shared manipulation kit plus a cube and a plate.

    The robot, table, light, gripper sensors and camera fields are :class:`tasks.kit.TaskSceneCfg`'s; this class adds the
    two objects, at their deterministic poses. Which object each *slot* holds is :data:`OBJECT_NAMES` and is the task's
    contract rather than a scene fact.
    """

    cube: RigidObjectCfg = build_objects()["cube"]
    plate: RigidObjectCfg = build_objects()["plate"]

    def objects(self) -> dict[str, RigidObjectCfg]:
        """Returns this scene's objects by asset name, in :data:`OBJECT_NAMES` order.

        Returns:
            Asset name to config.
        """
        return {name: getattr(self, name) for name in OBJECT_NAMES}


def _assert_scene_has_objects() -> None:
    """Fails at import time if the scene's fields and :data:`OBJECT_NAMES` have drifted apart."""
    fields = set(CubePlateSceneCfg.__dataclass_fields__)
    missing = [name for name in OBJECT_NAMES if name not in fields]
    if missing:
        raise RuntimeError(f"CubePlateSceneCfg has no field for {missing}; OBJECT_NAMES is {OBJECT_NAMES}")


_assert_scene_has_objects()
