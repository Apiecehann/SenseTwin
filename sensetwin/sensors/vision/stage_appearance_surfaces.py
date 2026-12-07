"""The surfaces a stage draw can name: one row per gprim, its authored colour, and the subset a map can land on.

:func:`stage_surfaces` is the stage's counterpart of :func:`sensetwin.sensors.appearance.shape_rows` and deliberately
the same shape of row, :func:`encoded` is the one conversion between a USD primvar's linear colour and the tracer's
sRGB-encoded convention, and :func:`stage_map_rows` is the subset that carries a UV set. It is separate because the
tier's matching and refusals are one implementation over two readers. Every name is re-exported by
``hardware/sensors/stage_appearance.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sensetwin.sim.backends.visual import linear_to_srgb
from sensetwin.sensors.vision.appearance import ShapeRow
from sensetwin.sensors.vision.stage_appearance_names import STAGE_ENV_ROOT


def stage_surfaces(stage: Any, *, root: str = STAGE_ENV_ROOT) -> tuple[ShapeRow, ...]:
    """Returns every paintable surface of a built scene as a row: its prim path, its world and its authored colour.

    The stage's counterpart of :func:`sensetwin.sensors.appearance.shape_rows`, and deliberately the **same shape of
    row**, so the tier's matching and refusals stay one implementation: a :class:`~sensetwin.sensors.appearance.ShapeRow`
    whose ``label`` is the gprim's prim path and whose ``colour`` is the surface's authored colour **in the tracer's own
    sRGB-encoded convention** (``deps.visual``) — which is what makes a paint draw a function of the colour the body was
    built with rather than of what was written last time.

    Args:
        stage: The USD stage the scene was built on.
        root: The prefix every environment's path starts with.

    Returns:
        One row per gprim under an environment, in stage order.
    """
    from pxr import UsdGeom

    rows: list[ShapeRow] = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith(root) or not prim.IsA(UsdGeom.Gprim):
            continue
        rows.append(
            ShapeRow(
                index=len(rows),
                world=_world_of(path),
                label=path,
                colour=encoded(_surface_colour(prim)),
            )
        )
    return tuple(rows)


def encoded(colour: Sequence[float]) -> tuple[float, float, float]:
    """Returns a surface's authored colour in the tracer's sRGB-encoded row convention [-].

    The one conversion between the two conventions, and it is the tracer's: a USD primvar is *linear* and a model's
    colour row is sRGB-encoded (``deps.visual``), so a row read off a stage and a row read off a model mean the same
    colour — which is what lets one :class:`~sensetwin.sensors.appearance.PaintState` be written to either. The inverse is
    :mod:`deps.visual`'s ``srgb_to_linear``, applied once where a draw is written.
    """
    return (linear_to_srgb(float(colour[0])), linear_to_srgb(float(colour[1])), linear_to_srgb(float(colour[2])))


def _world_of(path: str) -> int:
    """Returns the environment index a prim path names [-], or ``-1`` for one that names none."""
    for part in path.split("/"):
        if part.startswith("env_") and part[4:].isdigit():
            return int(part[4:])
    return -1


def _material_shaders(material: Any) -> list[Any]:
    """Returns every shader under a material prim, in traversal order.

    Walked by hand rather than with ``UsdShade.Shader.GetAllShadersFromMaterial``, which this environment's usd-core
    does not have (25.5) although the application's does: the question — which shaders a material is made of — is
    answered by the prim hierarchy either way, and a writer that only worked inside the app could not be tested.
    """
    from pxr import Usd, UsdShade

    return [
        UsdShade.Shader(prim)
        for prim in Usd.PrimRange(material.GetPrim())
        if prim.IsA(UsdShade.Shader)
    ]


def _surface_colour(prim: Any) -> tuple[float, float, float]:
    """Returns the colour a gprim is authored with, in USD's own linear convention [-].

    The rules this tier's own colour pass reads, in its order (``deps.visual``): a **bound material**'s diffuse colour,
    else the authored ``primvars:displayColor``, else the neutral 18 % grey a surface with neither is drawn in. Each is
    what the renderer draws from, so a paint drawn *about* it is a draw about what is on the screen.
    """
    from pxr import UsdShade

    bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if bound:
        for shader in _material_shaders(bound):
            for item in shader.GetInputs():
                name = item.GetFullName()
                if "diffuse_color_constant" in name or name == "inputs:diffuseColor":
                    value = item.Get()
                    if value is not None:
                        return (float(value[0]), float(value[1]), float(value[2]))
    primvar = prim.GetAttribute("primvars:displayColor")
    if primvar.IsValid() and primvar.Get():
        value = primvar.Get()[0]
        return (float(value[0]), float(value[1]), float(value[2]))
    return (0.18, 0.18, 0.18)


def stage_map_rows(stage: Any, rows: Sequence[ShapeRow]) -> tuple[ShapeRow, ...]:
    """Returns the rows a **map** can land on: a surface that carries a UV set.

    The stage's counterpart of :func:`sensetwin.sensors.appearance.map_rows`, and the same rule: a texture is sampled at
    a UV, so a surface without one cannot wear a map and an entry aimed at it is refused where the draw is stated
    (``docs/envs/appearance.md``).

    Args:
        stage: The USD stage the scene was built on.
        rows: The rows to filter, from :func:`stage_surfaces`.

    Returns:
        The rows whose prim authors ``primvars:st``.
    """
    carriers: list[ShapeRow] = []
    for row in rows:
        prim = stage.GetPrimAtPath(row.label)
        if not prim.IsValid():
            continue
        # Asked as the attribute rather than through `GetPrimvarNames`, which this environment's usd-core does not have
        # (25.5): a UV set *is* the authored `primvars:st`, and a builtin primvar nobody authored is not one.
        if prim.GetAttribute("primvars:st").IsValid():
            carriers.append(row)
    return tuple(carriers)
