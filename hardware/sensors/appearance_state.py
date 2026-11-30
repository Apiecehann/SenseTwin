"""What an appearance is *stated as*: the light kinds, the map patterns, and the five dataclasses.

The constants and the shapes a rig, a paint, a map and the live tracer state are stated in. It is separate because
every other file of this tier reads them and none of them owns them, and ``hardware/sensors/appearance.py``
re-exports every name here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_AMBIENT_SKY: tuple[float, float, float] = (0.4, 0.4, 0.45)
"""The hemisphere colour the tracer's ambient term uses for an up-facing surface [-].

Read from the shading pass (``newton._src.sensors.warp_raytrace.render``: ``sky = wp.vec3f(0.4, 0.4, 0.45)``,
``ground = wp.vec3f(0.1, 0.1, 0.12)``, ``ambient_intensity = 0.5``). There is no configuration seam behind them — they
are literals in the kernel — so :func:`sky_level` restates the two an up-facing normal reads, and the measurement it
rests on is what checks it. The ground colour is the third: an up-facing normal takes **none** of it, because the
hemispheric factor is ``0.5 * (dot(normal, up) + 1)`` and the ball's normals are pinned to up.
"""

_AMBIENT_INTENSITY: float = 0.5
"""The scale the tracer applies to its whole ambient term [-]; see :data:`_AMBIENT_SKY`."""

LIGHT_KINDS: tuple[str, ...] = ("directional", "spot")
"""The kinds of light the tracer shades with [-].

Its own ``RenderLightType`` has exactly two members — ``DIRECTIONAL`` and ``SPOTLIGHT`` — and these are their names
here. A **directional** light is parallel rays: a direction and nothing else, so it reads the same in every environment.
A **spot** is a cone about its direction, positioned in the world, and the tracer's cone is narrow and fixed (the
shading pass clamps at cosines 0.85 and 0.95, i.e. about 32 degrees half-angle); its position is what a rig randomises.
"""

MAP_PATTERNS: tuple[str, ...] = ("asset", "checker", "stripes", "gradient")
"""The maps a texture draw can put on a shape [-].

``"asset"`` is the map the shape's **own asset** binds — the vase's albedo, the only one this cache has — and the other
three are generated here, so a draw can vary a surface without a file per variation. A map is a **multiplier**: the
tracer multiplies what it samples into the shape's colour row, so a black square is that part of the surface in shadow,
a white one is the row's colour unchanged, and no map changes a hue.
"""


@dataclass(frozen=True, slots=True)
class LightState:
    """One light, as the tracer reads it.

    Attributes:
        name: The rig key this light came from, for a report or a failure message.
        kind: One of :data:`LIGHT_KINDS`.
        active: Whether the light is on in this frame [-]. The tracer's only level control: an inactive light
            contributes nothing and costs a branch.
        position: Where the light is [m], in the frame of :attr:`world` — a position the writer translates by that
            environment's origin. Read by a spot alone: a directional light's rays are parallel, so it has no position.
        direction: The way the light *points* [-], unit. For a directional light it is the ray direction; for a spot it
            is the cone's axis. This is the tracer's ``lights_orientation``, which is the negative of the direction the
            light arrives from.
        world: The environment this light is written for, or ``None`` for a light that is one entry for the whole scene
            (a directional). A spot carries one, because a position means nothing without the frame it is in.
    """

    name: str
    kind: str
    active: bool
    position: tuple[float, float, float]
    direction: tuple[float, float, float]
    world: int | None


@dataclass(frozen=True, slots=True)
class ShapeRow:
    """One shape's colour row in the built model, with the colour it was built with.

    Attributes:
        index: The shape's index in the model, i.e. its row in ``model.shape_color``.
        world: The environment the shape belongs to [-], or ``-1`` for a shape that belongs to no world.
        label: The shape's label — its prim path, e.g. ``/World/envs/env_0/Cup_yellow/geometry/mesh``.
        colour: The row as the model holds it, which is the **sRGB-encoded** albedo (``deps.visual``: a shape with no
            bound material takes its authored ``primvars:displayColor``, and the encoding happens on the way in).
    """

    index: int
    world: int
    label: str
    colour: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class PaintState:
    """One shape row and the colour it takes.

    Attributes:
        index: The shape's index in the model.
        colour: The colour to write into its row, in the arrays' own sRGB-encoded convention.
    """

    index: int
    colour: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class MapState:
    """One shape row and the map it takes.

    Attributes:
        index: The shape's index in the model, i.e. its row in ``shape_texture_ids``.
        image: The map's pixels as an ``(h, w, 4)`` ``uint8`` array with an opaque alpha, or ``None`` for the map the
            shape's **own asset** binds — :data:`MAP_PATTERNS`' ``"asset"``, which needs a mesh that binds one.
        repeat: The UV tiling, ``(u, v)`` [-]. It is the only thing about a map's placement the tracer reads: its texture
            data holds the image and this factor and nothing else, so there is no offset and no rotation to draw.
    """

    index: int
    image: Any
    repeat: tuple[float, float]


@dataclass(frozen=True, slots=True)
class TracerAppearance:
    """The live tracer state an appearance is written into.

    Attributes:
        model: Newton's built model, whose ``shape_color`` is the array the tracer shades with.
        context: The render context, whose ``lights_*`` arrays the tracer shades with.
        config: The render settings in effect, read from the sensor that built the context rather than from the context
            itself — see the module docstring: the declared Newton moved the config from the context to the sensor.
        kind_codes: Light kind to the tracer's own type code [-], read from the live sensor class rather than from a
            module path: ``RenderLightType`` is not exported by any public module, and a code copied by hand would be a
            second answer to what a spot is.
        device: The Warp device the arrays live on.
    """

    model: Any
    context: Any
    config: Any
    kind_codes: Mapping[str, int]
    device: Any
