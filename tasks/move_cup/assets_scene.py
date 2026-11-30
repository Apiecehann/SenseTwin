"""One asset per cup, not a collection: the rigid-object configs and the scene that declares them.

Upstream's Newton ``RigidObjectCollection`` cannot be constructed (see ``docs/02-tasks`` §7c), so each cup is its own
``RigidObject`` named ``cup_<colour>`` and the scene adds one field per slot. It is separate from
:mod:`tasks.move_cup.assets` because it is the only part of the family that touches the spawner, and the sizes, spawn
heights and modes it reads come from the siblings beside it.
"""

from __future__ import annotations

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
from tasks.kit import TaskSceneCfg, contact_material, cube_spawn_cfg
from tasks.move_cup.assets_geometry import cup_spawn_z
from tasks.move_cup.assets_modes import (
    BOX_MODES,
    CUP_BASE_XY,
    CUP_COLORS,
    CUP_DENSITY,
    CUP_HEIGHT,
    CUP_RADIUS,
    CupSpawnMode,
    as_spawn_mode,
    cup_box_size,
    cup_rod_size,
)


def cup_object_cfg(color: str, mode: CupSpawnMode = CupSpawnMode.PROXY) -> RigidObjectCfg:
    """Returns the rigid-object config of one object.

    Args:
        color: One of :data:`CUP_COLORS`.
        mode: A procedural cube, a procedural cylinder or the reference USDC mesh.

    Returns:
        The object's rigid object config.

    Raises:
        KeyError: If the colour is unknown.
        assets.AssetCacheError: In :attr:`CupSpawnMode.USD` mode, if the cups are not in the local cache.
    """
    x, y = CUP_BASE_XY[color]
    material = contact_material()
    mode = as_spawn_mode(mode)
    if mode is CupSpawnMode.USD:
        # The *wrapper*, not the cached layer: the reference cup carries no RigidBodyAPI and isaaclab's USD-file
        # spawner only modifies rigid-body properties rather than applying them, so the cached layer alone cannot
        # become a rigid body at all. See ``assets.registry.cup_rigid_usd_path``.
        spawn = UsdFileCfg(
            usd_path=cup_rigid_usd_path(color),
            rigid_props=RigidBodyPropertiesCfg(),
            collision_props=CollisionPropertiesCfg(),
            mass_props=MassPropertiesCfg(density=CUP_DENSITY),
            physics_material=material,
        )
    elif mode in BOX_MODES:
        # The scene kit's cube, which is the same object this family's ``cup_spawn_mode="cube"`` selects: it is built by
        # :func:`tasks.kit.cube_spawn_cfg` so that a second task family grasps a cube with the same size, mass, friction
        # and paint rather than a copy of them. Its `physics_material` is the one the solver reads; `display_color` is
        # only what a rendered frame shows, and `CUBE_COLOUR` says why it is a `displayColor` and not a visual material.
        # The die and the bar are the same spawner at another size, which is the whole of those modes' difference here.
        spawn = cube_spawn_cfg(size=cup_box_size(mode))
    else:
        # The proxy cylinder's own spawner, at the mode's own size: **standing**, ``radius`` across and ``height`` tall,
        # centred on its origin. The rod is not laid down, and it does not need to be — the top grasp's closing axis is
        # the world's ``y``, so a pad meets the cylinder's surface along its vertical line either way, and standing is
        # the convention this spawner and :func:`cup_spawn_z` already state.
        radius, height = cup_rod_size(mode) or (CUP_RADIUS, CUP_HEIGHT)
        spawn = CylinderCfg(
            radius=radius,
            height=height,
            rigid_props=RigidBodyPropertiesCfg(),
            collision_props=CollisionPropertiesCfg(),
            mass_props=MassPropertiesCfg(density=CUP_DENSITY),
            physics_material=material,
        )
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Cup_{color}",
        spawn=spawn,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, cup_spawn_z(mode))),
    )


def build_cup_objects(mode: CupSpawnMode = CupSpawnMode.PROXY) -> dict[str, RigidObjectCfg]:
    """Builds the three cup configs, keyed by scene asset name.

    Args:
        mode: Whether cups are procedural proxies or the reference USDC meshes.

    Returns:
        Asset name (``cup_<colour>``) to config, in :data:`CUP_ASSET_NAMES` order.
    """
    return {f"cup_{color}": cup_object_cfg(color, mode) for color in CUP_COLORS}


@configclass
class MoveCupSceneCfg(TaskSceneCfg):
    """Scene: the shared manipulation kit plus three cups.

    The robot, table, light, gripper sensors and camera fields are :class:`tasks.kit.TaskSceneCfg`'s — the same table
    and the same robot any other task family puts its objects on. What this class adds is the cups: separate assets (see
    the module docstring), whose defaults here are the proxy cylinder and which
    :meth:`tasks.move_cup.cfg.MoveCupCfg.__post_init__` overwrites when ``cup_spawn_mode`` asks for another object.
    """

    cup_yellow: RigidObjectCfg = cup_object_cfg("yellow")
    cup_green: RigidObjectCfg = cup_object_cfg("green")
    cup_blue: RigidObjectCfg = cup_object_cfg("blue")
