"""The cup family's objects: which shape the three ``cup_<colour>`` slots hold, and the cup's own geometry.

The robot, the table, the contact material, the gripper's sensors, the cameras and the **cube** are :mod:`tasks.kit`'s.
They are the same whatever the task is — a 60 mm cube is grasped the same way whether it is being put beside a cup or
into a plate — and a second task family is what made that visible; what lives here is the part that is about *cups*:

* **The object choice.** The three slots hold, in order of preference, a **cube** (:attr:`CupSpawnMode.CUBE`), a
  procedural cylinder proxy (:attr:`CupSpawnMode.PROXY`) or the reference project's cup (:attr:`CupSpawnMode.USD`). The
  cube is the object the *grasp* wants and the cup is the object the *task* came with, and the difference is not
  cosmetic: the cup's wall is **2.283 mm** at the shipped grasp height, which caps the press at **0.783 mm** per side,
  while the tool arrives **1.5-2 mm** off the object's axis — so the press is smaller than the error and one pad carries
  the whole squeeze. It is also a cone that **widens upward**, which turns a symmetric squeeze into a downward force and
  makes a downward slip self-reinforcing. A cube has neither problem: **vertical, parallel, flat faces**, so the press is
  set by the force the controller's criterion stops at rather than by a wall, and the only wedge is the one the corner
  provides. ``PROXY`` needs no asset at all, so the task is runnable (and testable) with an empty cache.
  ``CupSpawnMode.USD`` switches to the reference project's 9.25 cm truncated-cone cups from the local cache, spawned
  through the committed rigid-body wrapper that gives them the schema their own layer lacks (see
  :func:`assets.registry.cup_rigid_usd_path`).
* **The cup's profile**, measured off the collision mesh rather than ported from the reference source:
  :func:`reference_cup_radius_at`, :func:`reference_cup_inner_radius_at` and
  :func:`reference_cup_wall_thickness_at`. The wall is what the grip may press on, so these are the numbers the task's
  grip is derived from rather than a description of a prop.
* **The origin conventions**, which is what most of the ``cup_*`` helpers are: a cup's origin is at its base and a
  centred primitive's is its middle, so "half the object's height" means the top of a cube and the middle of a cup (see
  :func:`cup_origin_to_top`).

**One asset per cup, not a collection.** Upstream's Newton ``RigidObjectCollection`` cannot be constructed (see
``docs/02-tasks`` §7c), so each cup is its own ``RigidObject``, named ``cup_<colour>``, with the colour order
of :data:`CUP_COLORS` defining the *slot* indices the MDP uses.

**What lives where.** This file is the face of a split, and every name it re-exports is still importable from here. The
three bullets above are the three siblings: :mod:`tasks.move_cup.assets_modes` holds the object choice and the size
helpers it needs, :mod:`tasks.move_cup.assets_profile` the reference cup's measured profile and the grip bounds read off
it, :mod:`tasks.move_cup.assets_geometry` the origin conventions, and the paragraph below :mod:`tasks.move_cup.assets_scene`
the one asset per cup. A re-exported name is a copy, so a constant a caller assigns at runtime must be assigned on the
module whose code reads it.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from assets.registry import cup_rigid_usd_path
from deps import (
    CollisionPropertiesCfg,
    CylinderCfg,
    MassPropertiesCfg,
    RigidBodyPropertiesCfg,
    RigidObjectCfg,
    UsdFileCfg,
    configclass,
)
from hardware.sensors.contact import FINGER_BODIES
from tasks.kit import (
    BAR_SIZE,
    CONTACT_FRICTION,
    CUBE_COLOUR,
    CUBE_SIDE,
    CUBE_SIZE,
    DIE_SIDE,
    OBJECT_DENSITY,
    SIDE_GRASP_TABLE_MARGIN,
    TABLE_HEIGHT,
    TaskSceneCfg,
    bind_asset_paths,
    bind_sensors,
    contact_material,
    cube_com_height_above_origin,
    cube_grasp_height,
    cube_origin_to_top,
    cube_spawn_cfg,
    cube_spawn_z,
    cube_top_grasp_straddles_mass,
    franka_cfg,
    side_grasp_height,
)

from tasks.move_cup.assets_geometry import (
    CUP_BASE_Z,
    cup_com_height_above_origin,
    cup_grasp_height,
    cup_origin_to_top,
    cup_side_grasp_height,
    cup_spawn_z,
    top_grasp_straddles_mass,
)
from tasks.move_cup.assets_modes import (
    BOX_MODES,
    CONTACT_DIMENSION_BODIES,
    CUP_ASSET_NAMES,
    CUP_BASE_XY,
    CUP_COLORS,
    CUP_DENSITY,
    CUP_HEIGHT,
    CUP_RADIUS,
    HYDROELASTIC_BODIES,
    ROD_HEIGHT,
    ROD_RADIUS,
    SOLID_MODES,
    CupSpawnMode,
    as_spawn_mode,
    cup_box_size,
    cup_rod_size,
)
from tasks.move_cup.assets_profile import (
    GRASP_INTERFERENCE,
    GRASP_WALL_MARGIN,
    REFERENCE_CUP_BASE_RADIUS,
    REFERENCE_CUP_COM_HEIGHT,
    REFERENCE_CUP_FLOOR_INNER_RADIUS,
    REFERENCE_CUP_FLOOR_INNER_Z,
    REFERENCE_CUP_HEIGHT,
    REFERENCE_CUP_LIP_INNER_RADIUS,
    REFERENCE_CUP_LIP_Z,
    REFERENCE_CUP_MATERIAL_VOLUME,
    REFERENCE_CUP_RIM_RADIUS,
    REFERENCE_CUP_SIDE_GRASP_HEIGHT,
    REFERENCE_CUP_TAPER_END_RADIUS,
    reference_cup_inner_radius_at,
    reference_cup_radius_at,
    reference_cup_wall_thickness_at,
)
from tasks.move_cup.assets_scene import MoveCupSceneCfg, build_cup_objects, cup_object_cfg

__all__ = [
    "CONTACT_DIMENSION_BODIES",
    "CONTACT_FRICTION",
    "BOX_MODES",
    "CUBE_SIDE",
    "CUBE_COLOUR",
    "CUP_ASSET_NAMES",
    "CUP_BASE_XY",
    "CUP_BASE_Z",
    "CUP_COLORS",
    "CUP_DENSITY",
    "CUP_HEIGHT",
    "CUP_RADIUS",
    "GRASP_INTERFERENCE",
    "GRASP_WALL_MARGIN",
    "HYDROELASTIC_BODIES",
    "OBJECT_DENSITY",
    "REFERENCE_CUP_BASE_RADIUS",
    "REFERENCE_CUP_COM_HEIGHT",
    "REFERENCE_CUP_FLOOR_INNER_RADIUS",
    "REFERENCE_CUP_FLOOR_INNER_Z",
    "REFERENCE_CUP_HEIGHT",
    "REFERENCE_CUP_LIP_INNER_RADIUS",
    "REFERENCE_CUP_LIP_Z",
    "REFERENCE_CUP_MATERIAL_VOLUME",
    "REFERENCE_CUP_SIDE_GRASP_HEIGHT",
    "REFERENCE_CUP_RIM_RADIUS",
    "REFERENCE_CUP_TAPER_END_RADIUS",
    "ROD_HEIGHT",
    "ROD_RADIUS",
    "SIDE_GRASP_TABLE_MARGIN",
    "SOLID_MODES",
    "TABLE_HEIGHT",
    "TaskSceneCfg",
    "CupSpawnMode",
    "MoveCupSceneCfg",
    "as_spawn_mode",
    "bind_asset_paths",
    "bind_sensors",
    "build_cup_objects",
    "contact_material",
    "cup_box_size",
    "cup_com_height_above_origin",
    "cup_grasp_height",
    "cup_object_cfg",
    "cup_origin_to_top",
    "cup_rod_size",
    "cup_side_grasp_height",
    "cup_spawn_z",
    "top_grasp_straddles_mass",
    "franka_cfg",
    "reference_cup_inner_radius_at",
    "reference_cup_radius_at",
    "reference_cup_wall_thickness_at",
]
