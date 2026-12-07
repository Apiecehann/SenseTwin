"""The manipulation-scene kit every task family builds on.

Asset provenance is resolved by **Module 03**: every model file comes from the local cache
(:mod:`assets.registry`), never from a ``https://`` URL, and never with an implicit download. A missing asset raises
:class:`assets.AssetCacheError` naming the command that fixes it, at environment-construction time rather than as a
confusing spawn failure mid-scene.

This module is the part of a manipulation scene that does **not** depend on which task is being run, and it exists
because a second task family made the difference visible. What lives here:

* **the robot** is upstream's Franka Panda, pointed at the cached ``franka_panda.usda`` and composed with
  :data:`sensetwin.robots.franka.FRANKA_SPAWN_VARIANTS`. It is the one asset a task cannot synthesise, so it must be
  fetched once: ``python -m assets fetch franka_panda``.
* **the table** is a kinematic cuboid. It is deliberately given explicit collision properties: the spawner defaults
  every schema to ``None``, which means "do not add the API" — with ``None`` the table has no collider and the objects
  fall straight through it.
* **the cube** (:data:`CUBE_SIDE`) is the procedural object the grasps in this project are written against, and it needs
  no asset at all. Its geometry helpers are here rather than in a task because *which object is graspable* is a fact
  about the hand and the object, not about the task: a 60 mm cube is grasped at 30 mm per jaw, its pads' 21 mm face fits
  inside a 60 mm wall, and at :data:`OBJECT_DENSITY` it weighs 0.216 kg. A task that wants a cup, a plate or a box
  reads the same helpers and adds its own shape.
* **the contact material** (:func:`contact_material`) is bound to every body rather than set on the simulation, because
  on the Newton path that is the *only* mechanism that reaches the solver — ``SimulationCfg.physics_material`` is never
  read (`docs/envs/README.md`).
* **no sensor at all.** A sensor is data: the task config's ``sensors`` block declares one per entry and
  :func:`bind_sensors` writes the scene field its kind names (`docs/envs/README.md`), so what a scene carries is exactly
  what the sheet states and this module names no camera and no contact sensor. The jaw channels are the only signal that
  tells a grasp from a near miss and the palm needs its own because the jaw channels are blind to it, which is why the
  shipped sheets state both — as entries, not as fields here.

**One asset per object, not a collection.** Upstream's Newton ``RigidObjectCollection`` cannot be constructed (see
``docs/envs/README.md``), so every object is its own ``RigidObject`` and its index in a family's object-name tuple is
the *slot* the MDP addresses it by. That is the whole of the naming convention this kit assumes.

Which file holds what: :mod:`tasks.kit_objects` holds the procedural objects and the measured numbers they are
sized by, :mod:`tasks.kit_geometry` the geometry derived from those numbers, :mod:`tasks.kit_scene` the table
and the painted object a scene carries, and :mod:`tasks.kit_binding` the appearance, sensor and frame binders.
This module keeps the scene class, the plant a run is named by and the bind that resolves the asset cache,
because the builder the plant's config calls is patched on *this* module (``tools/diag_robot_plant.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Mapping

import torch

from sensetwin.assets.registry import franka_usd_path, vase_rigid_usd_path
from sensetwin.sim.backends import AssetBaseCfg, ColouredCuboidCfg, UsdPhysicsCollisionCfg, CuboidCfg, DomeLightCfg, InteractiveSceneCfg, MassCfg, RigidBodyMaterialBaseCfg, UsdPhysicsRigidBodyCfg, RigidObjectCfg, SensorBaseCfg, UsdFileCfg, configclass
from sensetwin.robots.franka import franka_panda_cfg, franka_panda_scripted_cfg
from sensetwin.sensors.vision.camera import BIND_WORLD, CAMERA_ENTITY_PREFIX, ROBOT_PRIM_NAME, bind_segments
from sensetwin.sensors.vision.renderers import APPEARANCE_STAGE, RENDERERS, RENDERER_NEWTON_WARP, RendererSpec
from sensetwin.sensors.vision.stage_appearance import STAGE_RIG_FIELD_PREFIX, rig_fields
from sensetwin.envs.kit_binding import ENV_NAMESPACE, _relative_prim_path, bind_appearance, bind_entity, bind_sensors, frame_position, scene_entity_names, scene_frames
from sensetwin.envs.kit_geometry import PAD_STANDOFF_AXIS, cube_com_height_above_origin, cube_contact_height, cube_contact_radius, cube_grasp_height, cube_grasp_interference, cube_grasp_width, cube_origin_to_top, cube_side_grasp_height, cube_spawn_z, cube_top_grasp_straddles_mass, pad_standoff, side_grasp_height
from sensetwin.envs.kit_objects import BAR_GRASP_CLEARANCE, BAR_SIZE, CONTACT_FRICTION, CUBE_COLOUR, CUBE_GRASP_CLEARANCE, CUBE_SIDE, CUBE_SIZE, DIE_GRASP_CLEARANCE, DIE_SIDE, GRASP_INTERFERENCE_SOLID, OBJECT_DENSITY, ROD_GRASP_CLEARANCE, SIDE_GRASP_TABLE_MARGIN, contact_material, cube_object_cfg, cube_spawn_cfg
from sensetwin.envs.kit_scene import TABLE_BODY, TABLE_CENTRE, TABLE_HEIGHT, TABLE_SIZE, VASE_BODY, VASE_HEIGHT, VASE_POSITION, identity_quat_xyzw, table_cfg, vase_object_cfg

__all__ = [
    "CONTACT_FRICTION",
    "CUBE_COLOUR",
    "CUBE_GRASP_CLEARANCE",
    "CUBE_SIDE",
    "CUBE_SIZE",
    "BAR_GRASP_CLEARANCE",
    "ROD_GRASP_CLEARANCE",
    "BAR_SIZE",
    "DIE_GRASP_CLEARANCE",
    "DIE_SIDE",
    "GRASP_INTERFERENCE_SOLID",
    "OBJECT_DENSITY",
    "PAD_STANDOFF_AXIS",
    "SIDE_GRASP_TABLE_MARGIN",
    "TABLE_CENTRE",
    "TABLE_BODY",
    "TABLE_HEIGHT",
    "TABLE_SIZE",
    "TaskSceneCfg",
    "VASE_BODY",
    "VASE_HEIGHT",
    "VASE_POSITION",
    "bind_appearance",
    "bind_asset_paths",
    "bind_sensors",
    "bind_entity",
    "contact_material",
    "cube_com_height_above_origin",
    "cube_contact_height",
    "cube_contact_radius",
    "cube_grasp_height",
    "cube_grasp_interference",
    "cube_grasp_width",
    "cube_object_cfg",
    "cube_origin_to_top",
    "cube_side_grasp_height",
    "cube_spawn_cfg",
    "cube_spawn_z",
    "cube_top_grasp_straddles_mass",
    "frame_position",
    "franka_cfg",
    "identity_quat_xyzw",
    "pad_standoff",
    "scene_entity_names",
    "scene_frames",
    "side_grasp_height",
    "table_cfg",
    "vase_object_cfg",
]


def franka_cfg(
    prim_path: str = f"{{ENV_REGEX_NS}}/{ROBOT_PRIM_NAME}",
    usd_path: str | None = None,
    scripted: bool = False,
    joint_pos: dict[str, float] | None = None,
    gravity_compensated: bool = False,
):
    """Returns the task's Franka config.

    Thin re-export of Module 04's robot builders, kept as a module-local name so a task reads as one file per concern.

    The two arguments are the two halves of the arm a task declares: which **gains** it runs (``scripted``: upstream's
    ``FRANKA_PANDA_HIGH_PD_CFG``, 400/80; otherwise upstream's 80/4) and whether the plant **cancels the arm's own
    weight** (``gravity_compensated``). The task ships 400/80 with the weight kept — see
    :attr:`tasks.cfg.ManipulationTaskCfg.robot_high_pd` for the measurement — and the other three combinations are
    reachable so that a diagnostic can put an arm beside it.

    Args:
        prim_path: Prim path of the robot.
        usd_path: Local USD path to use. ``None`` keeps upstream's declared path.
        scripted: Use the stiff, differential-IK arm (stiffness 400 N·m/rad, damping 80) instead of upstream's 80/4.
            See :func:`hardware.robots.franka.franka_panda_scripted_cfg`.
        joint_pos: Initial joint state.
        gravity_compensated: Cancel the arm's own weight in the plant, i.e. run it weightless; see
            :func:`hardware.robots.franka.franka_panda_scripted_cfg` and
            :data:`hardware.robots.franka.FRANKA_SCRIPTED_GRAVCOMP`.

    Returns:
        The articulation config with the task's initial joint state.
    """
    if scripted:
        return franka_panda_scripted_cfg(
            prim_path=prim_path,
            usd_path=usd_path,
            joint_pos=joint_pos,
            disable_gravity=gravity_compensated,
        )
    return franka_panda_cfg(
        prim_path=prim_path, usd_path=usd_path, joint_pos=joint_pos, disable_gravity=gravity_compensated
    )


def plant_name(*, scripted: bool, gravity_compensated: bool) -> str:
    """Returns the arm a config declares as one word, for a run's own record.

    A run's record has to name its arm, because **the task spec hash does not cover the plant**: two collections of one
    task on two arms hash the same, so a reader of a dataset or a checkpoint would otherwise have no way to tell which
    plant it came from — and an arm's command carries its gains and its load, which is exactly what makes the two
    datasets different. See `docs/learning/policies/README.md` for what that cost.

    Args:
        scripted: Whether the config asks for the stiff differential-IK gains.
        gravity_compensated: Whether the config cancels the arm's own weight in the plant.

    Returns:
        ``high-pd``, ``upstream``, ``high-pd-weightless`` or ``upstream-weightless``.
    """
    arm = "high-pd" if scripted else "upstream"
    return f"{arm}-weightless" if gravity_compensated else arm


@configclass
class TaskSceneCfg(InteractiveSceneCfg):
    """The scene every manipulation task starts from: the robot, the table, the light and the objects.

    A task family subclasses this and adds its own objects. **This class declares no sensor**: a scene field *is* an
    entity, a sensor entry's kind names the field it becomes, and :func:`bind_sensors` writes one per entry — so a sensor
    a scene carries is exactly what the task config's block declares (`docs/envs/README.md`), and a reader that wants to
    know whether a run has one asks the block (:meth:`tasks.cfg.SensorsCfg.entry`) rather than looking for a field that
    may not exist. The fields below are the scene's own: the robot it commands, the table and the light it stands in, and
    the objects a family adds.
    """

    robot: Any = franka_cfg()
    table: RigidObjectCfg = table_cfg()
    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=1500.0),
    )
    """The scene's declared light: a grey dome over the room, which **no camera draws**.

    Kept because it is the scene's own statement of what lights it, and because a USD-reading backend would use it — but
    the renderer this stack carries does not. Newton's Warp ray tracer shades a frame from its own light arrays, and the
    renderer fills them with **one directional light of its own** (``create_default_light``, ``docs/envs/scenes.md``):
    read back off the built scene, the arrays hold ``[DIRECTIONAL]`` pointing from ``(-1, 1, -1)`` and nothing of this
    prim (``tests/integration/test_appearance_render.py``). What a run varies about the lighting is the **rig** in
    :attr:`~tasks.cfg.ManipulationTaskCfg.appearance`, which replaces that light, and not this prim.
    """
    vase: RigidObjectCfg | bool | None = None
    """The scene's painted object, or ``None`` for a scene that carries none — which is every scene by default.

    The one object whose surface is a texture map (:func:`vase_object_cfg`), and therefore the object a run's texture
    draw acts on. ``None`` rather than a spawner because a scene field *is* an entity: a task that did not ask for the
    object must not carry one, and an entity nobody asked for is a shape in the model and a row in the colour array.

    ``True`` is how a **config file** asks for the object — ``scene: {vase: true}`` — because the file cannot call the
    function that builds it: what the object is, is a path into the local asset cache, and a file does not carry one.
    The flag is spent by :func:`bind_asset_paths`, which the environment calls right before the scene is built, and
    ``False`` is normalised to ``None`` there so that no entity is spawned for a flag. A ``RigidObjectCfg`` — what the
    two become, and what a Python config sets directly — is the third thing this field holds.
    """


def bind_asset_paths(
    scene: TaskSceneCfg,
    *,
    robot: str = "franka_panda",
    scripted: bool = False,
    gravity_compensated: bool = False,
    joint_pos: dict[str, float] | None = None,
) -> TaskSceneCfg:
    """Points a scene config at the local asset cache: the robot, and the painted object when a flag asked for it.

    Called by the environment right before the scene is built, so that building a *config* stays free of asset I/O
    while building an *environment* fails immediately and actionably if the cache is empty. That split is why the
    painted object is stated as a flag: the object *is* a cache path, so a file states ``vase: true`` and the path is
    resolved here, at the first moment the cache may be touched.

    **Only the path is rewritten.** Which physics payload and which colliders the asset is composed with is the
    articulation config's own statement (:data:`sensetwin.robots.franka.FRANKA_SPAWN_VARIANTS`), so resolving the
    cache can never silently change what a run simulates.

    Args:
        scene: The scene config to rewrite in place.
        scripted: Rebuild the robot with the stiff differential-IK gains
            (``hardware.robots.franka.franka_panda_scripted_cfg``); the task ships them, so this is the common case.
        gravity_compensated: Rebuild the robot with the arm's own weight cancelled in the plant.
        joint_pos: Initial joint state for the robot.

    Returns:
        The same scene config.

    Raises:
        assets.AssetCacheError: If the robot asset, or the painted object's, has not been fetched into the local cache.
    """
    if scene.vase is True:
        scene.vase = vase_object_cfg()
    elif scene.vase is False:
        # `False` is "no object" spelled from a file. A scene reads `None` as no entity and anything else as one, so a
        # flag left in place would be spawned as a boolean.
        scene.vase = None
    from sensetwin.robots.profiles import robot_profile
    if robot != "franka_panda":
        scene.robot = robot_profile(robot).articulation(
            scene.robot.prim_path, scripted=scripted,
            gravity_compensated=gravity_compensated, joint_pos=joint_pos)
        return scene
    if scripted or gravity_compensated:
        scene.robot = franka_cfg(
            prim_path=scene.robot.prim_path,
            usd_path=franka_usd_path(),
            scripted=scripted,
            joint_pos=joint_pos,
            gravity_compensated=gravity_compensated,
        )
    else:
        scene.robot.spawn.usd_path = franka_usd_path()
    return scene
