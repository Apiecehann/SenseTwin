"""The lights a rig declares and the prims they become: their configs, their spawner, their paths and their rotation.

``RigLightCfg`` and ``SpotLightCfg`` are the two entities a rig's field spawns, :func:`spawn_stage_light` is the
spawner that authors one **off**, and :func:`stage_light_path`, :func:`prim_name`, :func:`light_orientation` and
:func:`rig_fields` are the geometry around them: where a light stands, what its prim is called and which way it
points. They are here because the spawner has to be a module-level function a config names, and because the rotation
is the one piece of arithmetic a reader checks on its own; every name is re-exported by
``hardware/sensors/stage_appearance.py``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from sensetwin.sim.backends import AssetBaseCfg, DistantLightCfg, configclass
from sensetwin.sensors.vision.appearance import LIGHT_KINDS
from sensetwin.sensors.vision.stage_appearance_names import SPOT_CONE_HALF_ANGLE_DEG, STAGE_RIG_FIELD_PREFIX, STAGE_RIG_ROOT


@configclass
class RigLightCfg(DistantLightCfg):
    """A USD ``DistantLight``: the tracer's directional light, one prim for the whole scene.

    The base of both of a rig's light spawners, because a spot is the same *kind* of statement — a direction, and where
    it stands — with a cone added, and because the upstream ``inputs:`` writer camel-cases a field's name and so cannot
    express ``inputs:shaping:cone:angle``. The spawner is this module's own, so no field of the distant light's own is
    read from it.

    Attributes:
        intensity: The light's intensity [-], authored **0** and left for a draw to turn on.
        prim_type: The USD prim type spawned [-]: ``DistantLight`` here and ``SpotLight`` in the subclass.
    """

    func: Any = "{DIR}.stage_appearance:spawn_stage_light"
    prim_type: str = "DistantLight"
    intensity: float = 0.0


@configclass
class SpotLightCfg(RigLightCfg):
    """A USD ``SpotLight``: the tracer's spot as the prim that can carry a cone.

    Attributes:
        cone_half_angle_deg: The cone's half-angle [deg]; see :data:`SPOT_CONE_HALF_ANGLE_DEG`.
        cone_softness: The cone's edge softness in ``[0, 1]`` [-]. Zero is a hard edge, which is the tracer's own.
        radius: The emitting sphere's radius [m]. Small rather than zero: a zero-radius light is a singularity.
    """

    prim_type: str = "SpotLight"
    cone_half_angle_deg: float = SPOT_CONE_HALF_ANGLE_DEG
    cone_softness: float = 0.0
    radius: float = 0.1


def spawn_stage_light(
    prim_path: str,
    cfg: Any,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs: Any,
) -> Any:
    """Spawns one light of a rig: a ``DistantLight`` or a ``SpotLight``, authored **off**.

    The prim is created here rather than through the upstream light spawner, which camel-cases a config field's name:
    ``shaping:cone:angle`` is not a name that transform produces, so a spot could not be spawned by it at all. Intensity
    starts at 0 because a rig is a statement *with a draw*: the light it declares is not on until an episode says so
    (:func:`write_light_rig`), and a scene whose rig were authored on would light frames no draw chose.

    Args:
        prim_path: The resolved prim path to spawn at.
        cfg: The light's config, a :class:`RigLightCfg` or a :class:`SpotLightCfg`.
        translation: Translation relative to the parent prim [m], or ``None`` for the origin.
        orientation: Orientation relative to the parent prim, ``(x, y, z, w)``, or ``None`` for identity.
        **kwargs: Ignored; the upstream clone hook passes none of them here.

    Returns:
        The created prim.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdLux

    del kwargs
    from isaaclab.sim.utils import get_current_stage

    stage = get_current_stage()
    path = str(prim_path)
    # **Not ``UsdLux.<Type>.Define``**, which this environment's usd-core does not have for every light RTX knows: it
    # ships ``DistantLight``, ``SphereLight`` and ``RectLight`` but no ``SpotLight`` class at all (25.5), while the prim
    # *type* is there and the renderer reads it. Defining by type name and writing the attributes by name works on both
    # this build and the application's, and the ``LightAPI`` is applied explicitly for the same reason.
    factory = getattr(UsdLux, cfg.prim_type, None)
    if factory is not None:
        prim = factory.Define(stage, path).GetPrim()
    else:
        prim = stage.DefinePrim(path, cfg.prim_type)
        UsdLux.LightAPI.Apply(prim)
    prim.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(float(cfg.intensity))
    if cfg.prim_type == "SpotLight":
        prim.CreateAttribute("inputs:shaping:cone:angle", Sdf.ValueTypeNames.Float).Set(
            float(cfg.cone_half_angle_deg)
        )
        prim.CreateAttribute("inputs:shaping:cone:softness", Sdf.ValueTypeNames.Float).Set(float(cfg.cone_softness))
        prim.CreateAttribute("inputs:radius", Sdf.ValueTypeNames.Float).Set(float(cfg.radius))
    else:
        prim.CreateAttribute("inputs:angle", Sdf.ValueTypeNames.Float).Set(0.53)
    xform = UsdGeom.Xformable(prim)
    xform.AddTranslateOp().Set(Gf.Vec3d(*(translation or (0.0, 0.0, 0.0))))
    xform.AddOrientOp().Set(Gf.Quatf(*_as_gf(orientation or (0.0, 0.0, 0.0, 1.0))))
    return prim


def stage_light_path(name: str, kind: str, *, env_prim_path: str = "{ENV_REGEX_NS}") -> str:
    """Returns the prim path one rig light is spawned at.

    A **directional** light is one prim for the whole scene and a **spot** one per environment, which is the tracer's
    own shape: its light array holds a single entry for a directional light whatever the width, and one per environment
    for a spot, positioned in that environment's frame
    (``docs/envs/appearance.md``).

    Args:
        name: The rig key, which becomes the prim's name; a character a prim name cannot hold becomes an underscore.
        kind: One of :data:`sensetwin.sensors.appearance.LIGHT_KINDS`.
        env_prim_path: The environment's prim path, before expansion.

    Returns:
        The prim path, with ``{ENV_REGEX_NS}`` still unexpanded where it applies.

    Raises:
        ValueError: If the kind is not one of :data:`sensetwin.sensors.appearance.LIGHT_KINDS` — the caller's mistake
            rather than a machine's — or the name has no character a prim name can hold.
    """
    if kind not in LIGHT_KINDS:
        raise ValueError(f"a rig light is one of {list(LIGHT_KINDS)}, got {kind!r}")
    parent = env_prim_path if kind == "spot" else "/World"
    return f"{parent}/{STAGE_RIG_ROOT}/{prim_name(name)}"


def prim_name(name: str) -> str:
    """Returns a rig key as a USD prim name [-]: letters, digits and underscores, and never empty.

    Raises:
        ValueError: If the key has no character a prim name can hold, which would name a prim nothing could find.
    """
    cleaned = "".join(character if character.isalnum() or character == "_" else "_" for character in str(name))
    if not cleaned:
        raise ValueError(f"the rig key {name!r} has no character a USD prim name can hold")
    return cleaned


def light_orientation(direction: Sequence[float]) -> tuple[float, float, float, float]:
    """Returns the rotation that makes a light prim emit along `direction` [-], as ``(x, y, z, w)``.

    A USD light emits along its own **-Z** (measured: an identity-oriented ``DistantLight`` lights the table from
    above), and :attr:`~tasks.appearance.LightCfg.direction` is the way a light *points* — so this builds the basis
    whose third column is ``-direction``, the same convention :func:`sensetwin.sensors.camera.camera_orientation` builds
    for a camera prim's view direction, with a stable helper axis rather than a caller's up hint, because a light has no
    roll to state.

    Args:
        direction: The direction the light points in [-], not the zero vector.

    Returns:
        The orientation quaternion.

    Raises:
        ValueError: If the direction is not three components, or is the zero vector.
    """
    values = [float(value) for value in direction]
    if len(values) != 3:
        raise ValueError(f"a light's direction is three components [-], got {tuple(direction)!r}")
    length = math.sqrt(sum(value * value for value in values))
    if length == 0.0:
        raise ValueError("a light's direction is the zero vector, which is not a direction to point in")
    back = [-value / length for value in values]
    helper = (0.0, 0.0, 1.0) if abs(back[2]) < 0.9 else (0.0, 1.0, 0.0)
    right = _unit(_cross(helper, back))
    up = _cross(back, right)
    return _quaternion(((right[0], up[0], back[0]), (right[1], up[1], back[1]), (right[2], up[2], back[2])))


def _cross(left: Sequence[float], right: Sequence[float]) -> tuple[float, float, float]:
    """Returns the cross product of two 3-vectors."""
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _unit(vector: Sequence[float]) -> tuple[float, float, float]:
    """Returns a 3-vector normalised."""
    length = math.sqrt(sum(float(value) ** 2 for value in vector))
    if length == 0.0:
        return (0.0, 0.0, 1.0)
    return (float(vector[0]) / length, float(vector[1]) / length, float(vector[2]) / length)


def _quaternion(basis: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """Returns a rotation matrix's quaternion ``(x, y, z, w)``, by the standard trace conversion."""
    m = basis
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        return (
            (m[2][1] - m[1][2]) / scale,
            (m[0][2] - m[2][0]) / scale,
            (m[1][0] - m[0][1]) / scale,
            0.25 * scale,
        )
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        scale = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        return (0.25 * scale, (m[0][1] + m[1][0]) / scale, (m[0][2] + m[2][0]) / scale, (m[2][1] - m[1][2]) / scale)
    if m[1][1] > m[2][2]:
        scale = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        return ((m[0][1] + m[1][0]) / scale, 0.25 * scale, (m[1][2] + m[2][1]) / scale, (m[0][2] - m[2][0]) / scale)
    scale = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
    return ((m[0][2] + m[2][0]) / scale, (m[1][2] + m[2][1]) / scale, 0.25 * scale, (m[1][0] - m[0][1]) / scale)


def _as_gf(quaternion: Sequence[float]) -> tuple[float, float, float, float]:
    """Returns ``(x, y, z, w)`` in ``Gf.Quatf``'s own argument order, which is ``(w, x, y, z)`` [-].

    A caller that passed the tuple straight through would author a rotation about the wrong axis — a mistake that draws
    a plausible frame lit from the wrong direction rather than failing.
    """
    x, y, z, w = (float(value) for value in quaternion)
    return (w, x, y, z)


def rig_fields(lighting: Any, *, env_prim_path: str = "{ENV_REGEX_NS}") -> tuple[tuple[str, AssetBaseCfg], ...]:
    """Returns one **scene field** per light of a rig, for ``tasks.kit.bind_appearance`` to write.

    The field is named :data:`STAGE_RIG_FIELD_PREFIX` and the rig key, and its entity stands at
    :func:`stage_light_path`. Authored **off**: the light a rig declares is on when a draw says so and not before.

    Args:
        lighting: The rig's config, a :class:`tasks.appearance.LightingCfg`.
        env_prim_path: The environment's prim path, before expansion.

    Returns:
        Field name to entity config, in the rig's own order.
    """
    fields: list[tuple[str, AssetBaseCfg]] = []
    for name, light in lighting.lights.items():
        path = stage_light_path(name, light.kind, env_prim_path=env_prim_path)
        spawn = SpotLightCfg() if light.kind == "spot" else RigLightCfg()
        fields.append((f"{STAGE_RIG_FIELD_PREFIX}{prim_name(name)}", AssetBaseCfg(prim_path=path, spawn=spawn)))
    return tuple(fields)
