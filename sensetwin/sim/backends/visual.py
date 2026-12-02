"""Painting a procedural body, where the renderer actually reads the colour.

A shape's colour reaches Newton's Warp ray tracer through the model's per-shape ``shape_color``, and Isaac Lab fills
that array from the USD in ``isaaclab.sim.utils.newton_model_utils.replace_newton_shape_colors``. That pass is narrow,
and its own rules are the whole reason this module exists:

* a shape with **no bound material** is coloured from authored ``primvars:displayColor``, or a neutral 18 % grey if none
  is authored (the grey is **sRGB-encoded** on the way into the model: 0.18 → 0.4614);
* a shape with an **OmniPBR** material is coloured from that material's ``diffuse_color_constant``;
* a shape with **any other material** is left at Newton's own palette colour.

Measured on this scene's cube: ``CuboidCfg.visual_material`` creates a ``UsdPreviewSurface`` **prim** that is never
bound to the mesh (``material:binding`` absent on the mesh, the geometry and the object), so it is not "another
material" that wins — it is no material at all, and the object renders the 18 % grey whatever the config says. The
colour therefore has to be authored as ``displayColor``, which is what :class:`ColouredCuboidCfg` does: the same cuboid,
plus one primvar on the mesh prim that the shape label names.

**``displayColor`` is a builtin primvar on a ``Gprim``**, so ``HasPrimvar`` is true on every mesh whether or not anyone
authored one — the question the resolver asks is whether it has a *value*, which is why this authors the primvar rather
than merely creating it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from sensetwin.sim.backends import CuboidCfg, CylinderCfg, configclass

__all__ = [
    "ColouredCuboidCfg",
    "ColouredCylinderCfg",
    "author_display_color",
    "linear_to_srgb",
    "spawn_coloured_cuboid",
    "spawn_coloured_cylinder",
    "srgb_to_linear",
]


@configclass
class ColouredCuboidCfg(CuboidCfg):
    """A cuboid spawner that also authors ``primvars:displayColor`` on the mesh it creates.

    Attributes:
        display_color: The colour to author, as linear RGB in the ``displayColor`` convention [-]. ``None`` authors
            nothing and leaves the body exactly as the stock spawner makes it.
    """

    func: Callable | str = "{DIR}.visual:spawn_coloured_cuboid"
    display_color: tuple[float, float, float] | None = None


@configclass
class ColouredCylinderCfg(CylinderCfg):
    """A cylinder spawner that also authors ``primvars:displayColor`` on the mesh it creates.

    The cylinder's counterpart of :class:`ColouredCuboidCfg`, and for the same measured reason: an unpainted
    primitive renders the neutral 18 % grey whatever a config's ``visual_material`` says, so an object whose
    colour matters — a plate on a grey table, seen through a camera — has to be *authored*. See the module
    docstring.

    Attributes:
        display_color: The colour to author, as linear RGB in the ``displayColor`` convention [-]. ``None``
            authors nothing.
    """

    func: Callable | str = "{DIR}.visual:spawn_coloured_cylinder"
    display_color: tuple[float, float, float] | None = None


def author_display_color(prim_path: str, color: tuple[float, float, float], stage: Any | None = None) -> None:
    """Authors ``primvars:displayColor`` on a prim, as one constant colour.

    Args:
        prim_path: The prim to author on, e.g. ``{ENV_REGEX_NS}/Cup_yellow/geometry/mesh`` with the environment regex
            already expanded.
        color: The colour, linear RGB [-].
        stage: The USD stage to author into. ``None`` uses the current stage, which is the spawner's case; a caller
            with a stage of its own (a test) passes it rather than needing a simulation.

    Raises:
        RuntimeError: If no prim exists at ``prim_path``. A paint that reaches no prim is a body that will render the
            default grey, which is indistinguishable from a paint that was never asked for.
    """
    from pxr import Gf, Sdf, UsdGeom

    if stage is None:
        from isaaclab.sim.utils import get_current_stage

        stage = get_current_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"cannot author displayColor: no prim at {prim_path!r}")
    primvar = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.constant
    )
    primvar.Set([Gf.Vec3f(*(float(channel) for channel in color))])


def spawn_coloured_cuboid(
    prim_path: str,
    cfg: ColouredCuboidCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs: Any,
) -> Any:
    """Spawns a cuboid and, when the config names a colour, paints the mesh it made.

    The stock spawner is called first and its prim returned unchanged: this adds one authored primvar and nothing else,
    so the body's geometry, collision shape, mass and materials are exactly what :class:`~isaaclab.sim.CuboidCfg` makes.

    Args:
        prim_path: The resolved prim path to spawn at.
        cfg: The cuboid configuration, with an optional ``display_color``.
        translation: Translation relative to the parent prim [m].
        orientation: Orientation relative to the parent prim, ``(x, y, z, w)``.
        **kwargs: Forwarded to the stock spawner.

    Returns:
        The spawned prim.
    """
    from isaaclab.sim.spawners.shapes import spawn_cuboid

    prim = spawn_cuboid(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    if cfg.display_color is not None:
        author_display_color(f"{prim.GetPath().pathString}/geometry/mesh", cfg.display_color)
    return prim


def spawn_coloured_cylinder(
    prim_path: str,
    cfg: ColouredCylinderCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs: Any,
) -> Any:
    """Spawns a cylinder and, when the config names a colour, paints the mesh it made.

    The stock spawner is called first and its prim returned unchanged, so the body's geometry, collision
    shape, mass and materials are exactly what the stock cylinder makes.

    Args:
        prim_path: The resolved prim path to spawn at.
        cfg: The cylinder configuration, with an optional ``display_color``.
        translation: Translation relative to the parent prim [m].
        orientation: Orientation relative to the parent prim, ``(x, y, z, w)``.
        **kwargs: Forwarded to the stock spawner.

    Returns:
        The spawned prim.
    """
    from isaaclab.sim.spawners.shapes import spawn_cylinder

    prim = spawn_cylinder(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    if cfg.display_color is not None:
        author_display_color(f"{prim.GetPath().pathString}/geometry/mesh", cfg.display_color)
    return prim


def linear_to_srgb(channel: float) -> float:
    """Returns one colour channel encoded the way the model's colour rows are [-].

    The convention every colour array this framework reads or writes is in. A shape's row in ``model.shape_color`` is
    **sRGB-encoded** on the way in (``replace_newton_shape_colors``): an unpainted shape's 18 % grey is authored 0.18
    and read back **0.4614**. So a colour read off the model is the sRGB form of what the USD holds, and a colour written
    into the model has to be encoded the same way or it renders darker than it means to.

    The exact sRGB transfer function rather than a 2.2 power, because the two differ by up to half a percent of full
    scale near black — a visible step on a flat paint, which is the case this is written for
    (:func:`tasks.appearance.sample_paint`).

    Args:
        channel: A linear channel in ``[0, 1]`` [-].

    Returns:
        The encoded channel [-], clamped to ``[0, 1]``.
    """
    if channel <= 0.0031308:
        return 12.92 * max(0.0, float(channel))
    return min(1.0, 1.055 * float(channel) ** (1.0 / 2.4) - 0.055)


def srgb_to_linear(channel: float) -> float:
    """Returns one sRGB-encoded channel decoded back to linear [-]; the inverse of :func:`linear_to_srgb`.

    Args:
        channel: An encoded channel in ``[0, 1]`` [-].

    Returns:
        The linear channel [-], clamped to ``[0, 1]``.
    """
    value = min(1.0, max(0.0, float(channel)))
    if value <= 0.04045:
        return value / 12.92
    return ((value + 0.055) / 1.055) ** 2.4
