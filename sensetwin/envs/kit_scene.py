"""The scene's own static bodies: the table, the painted object, and the spawn orientation.

A task family subclasses the kit's scene class and adds its own objects; the table and the painted object that class
carries are here, with the placement each of them is measured at. Separate from :mod:`tasks.kit` because the scene
class itself stays there — it is the field the plant is bound into — while these are the entities it holds.
"""

from __future__ import annotations

import torch

from sensetwin.assets.registry import vase_rigid_usd_path
from sensetwin.sim.backends import CollisionPropertiesCfg, CuboidCfg, MassPropertiesCfg, RigidBodyPropertiesCfg, RigidObjectCfg, UsdFileCfg
from sensetwin.envs.kit_objects import OBJECT_DENSITY, contact_material


TABLE_HEIGHT: float = 0.0
"""Table surface height in the world [m]."""

TABLE_SIZE: tuple[float, float, float] = (1.20, 0.80, 0.05)
"""Table half-extent-free size (length, width, thickness) [m]."""

TABLE_CENTRE: tuple[float, float, float] = (0.5, 0.0, -0.025)
"""Table centre in the world [m]: its top face is :data:`TABLE_HEIGHT` by construction of the thickness."""

TABLE_BODY: str = "Table"
"""Body-label substring of the table, for the contact callbacks that select by body label (see
:data:`deps.newton_contact.CONTACT_KE`: the objects rest on it, so its contact is half of what holds them up)."""


def identity_quat_xyzw(num_envs: int, device: torch.device) -> torch.Tensor:
    """Returns an ``(num_envs, 4)`` batch of identity orientations in ``(x, y, z, w)`` order.

    The scalar part is the **last** component. Spelled out as a function because getting it wrong is silent and total:
    writing ``quat[:, 0] = 1.0`` instead is a 180° rotation about ``x``, which spawns every object upside down. Since a
    task's success predicate requires an upright object (see :func:`tasks.mdp.state.upright_score`), no amount of correct
    manipulation could then ever latch success — the task was unwinnable and nothing raised.

    Args:
        num_envs: Batch size.
        device: Torch device.

    Returns:
        ``(num_envs, 4)`` unit quaternions, all identity.
    """
    quat = torch.zeros((num_envs, 4), dtype=torch.float32, device=device)
    quat[:, 3] = 1.0
    return quat


def table_cfg() -> RigidObjectCfg:
    """Returns the table's config: a kinematic cuboid with an explicit collider and the scene's friction.

    Returns:
        The table's rigid-object config.
    """
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=CuboidCfg(
            size=TABLE_SIZE,
            rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=CollisionPropertiesCfg(),
            physics_material=contact_material(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=TABLE_CENTRE),
    )


VASE_BODY: str = "Vase"
"""Body-label substring of the scene's painted object, for the callbacks that select by body label."""

VASE_HEIGHT: float = 0.170
"""Height of the painted object above its own origin [m].

Its origin is at its base — the reference layer's mesh spans ``z`` 0 to 170 mm in its own frame — so it stands on the
table at ``z`` = :data:`TABLE_HEIGHT` and nothing else about its placement follows from its geometry.
"""

VASE_POSITION: tuple[float, float, float] = (0.48, 0.28, TABLE_HEIGHT)
"""Where the painted object stands by default [m]: behind the cup row, which the scene camera looks at from ``-y``.

The camera's own mount is at ``(1.62, -1.34, 1.02)`` (the shipped sheet's ``scene`` entry,
``docs/04-hardware`` §13.1), so ``+y`` is the
far side of the table: an object at ``y`` = 0.28 is on the table, in the frame, and not between the camera and the cups
the task is about. It is a **default for a config that asks for the object at all** — the object is off unless a scene
field carries it (:attr:`TaskSceneCfg.vase`), so no existing measurement or frame moves.
"""


def vase_object_cfg(position: tuple[float, float, float] = VASE_POSITION) -> RigidObjectCfg:
    """Returns the scene's painted object: the asset whose surface is a texture map rather than a flat colour.

    Every other object in this scene is *flat*: a shape's colour is one row of the model's colour array, which is what
    :mod:`tasks.appearance`'s paint draw varies, and the Warp tracer can sample no texture on any of them
    (``docs/04-hardware`` §9). This object is the exception — its mesh carries ``primvars:st`` and its material binds a
    2048 x 2048 albedo, so the tracer samples that map, and a map is what the appearance tier's texture draw acts on.
    One object is enough for the mechanism to exist at all; it is not a claim that a texture is the right look for the
    task's own objects.

    **Kinematic was tried first and cannot exist on this path.** A kinematic rigid body is not an articulation, and
    isaaclab's Newton rigid object is one, so the scene fails at initialisation with
    ``No articulations matching pattern '/World/envs/env_*/Vase'``. The object is therefore an ordinary dynamic body
    like every other object here: it rests on the table under gravity, and the arm can move it if it reaches it. The
    collider comes from the wrapper layer's own override, since the reference mesh carries no collision API.

    Args:
        position: World position of the object's origin at spawn [m]; see :data:`VASE_POSITION`.

    Returns:
        The object's rigid-object config.

    Raises:
        assets.AssetCacheError: If the vase asset set has not been copied into the cache.
    """
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{VASE_BODY}",
        spawn=UsdFileCfg(
            usd_path=vase_rigid_usd_path(),
            rigid_props=RigidBodyPropertiesCfg(),
            collision_props=CollisionPropertiesCfg(),
            mass_props=MassPropertiesCfg(density=OBJECT_DENSITY),
            physics_material=contact_material(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=position),
    )
