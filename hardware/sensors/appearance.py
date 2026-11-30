"""The appearance the ray tracer draws: the light rig, the per-shape paint, and the sky.

**Five facts about the tracer decide this module, and each was read off the built scene rather than assumed.**

**The tracer's light is its own, and a USD light is not it.** ``NewtonWarpRendererCfg.create_default_light`` (True by
default) makes the renderer call Newton's ``SensorTiledCamera.utils.create_default_light``, which writes **one
directional light** pointing from ``(-1, 1, -1)``; nothing in this stack imports a light from the USD stage, so the
kit's ``DomeLightCfg`` is scene decoration and lights no camera. Read back off a built scene, the context holds exactly
that one light (``lights_active`` ``[True]``, ``lights_type`` ``[DIRECTIONAL]``, orientation ``(-0.577, 0.577,
-0.577)``). So a rig *replaces* the renderer's light rather than adding to it, and a run that states no rig gets the
renderer's own — which is every number taken before this module existed.

**A light has no colour and no intensity.** ``compute_lighting`` returns one scalar, ``ndotl * attenuation *
visibility``, which the shading pass multiplies into the albedo; there is no per-light colour or power term anywhere in
the tracer. A rig therefore expresses *level* by **how many lights are on**, and a spot's strength is its **distance**
(the falloff is ``1 / (1 + 0.02 d^2)``, so only a light metres away is dimmer than one overhead). Two lights on one
surface add and clip: the shipped scene reads a cup's lit face at **124** of 255 and the same face under a lamp is
**255**, which is why the rig ``docs/02-tasks`` §10 ships has one light on.

**The five arrays are public fields of the render context and are re-read on every frame** — ``lights_active``,
``lights_type``, ``lights_cast_shadow``, ``lights_position``, ``lights_orientation`` — and the shading kernel loops
``light_count`` (the length of ``lights_active``) of them per pixel. Two *accessors* reach the tracer state, and the
declared Newton moved both off the objects the vendored stack reached them on. The context is ``SensorTiledCamera``'s,
under the public ``render_context`` the declared Newton **removed** — what is left is the private field the alias
forwarded to, ``_SensorTiledCamera__render_context`` — and the render settings, which used to be a field of that same
context, are now a **parameter of every render call** and live on the sensor as ``default_render_config``. So this
module asks for each public name first and falls back to the field behind it, once per environment and behind a
suppressed warning. The arrays written here are the context's own public fields and there is no other handle on them,
which is why a private name is reached for at all.

**No shape of this scene carries a texture, or the coordinates to sample one at.** The tracer samples
``texture_data``/``shape_texture_ids`` for a ``GeoType.PLANE`` and for a ``GeoType.MESH`` that carries per-vertex UVs,
and returns white for anything else — for a mesh it bails on an **empty UV set**. On the built scene that is empty twice
over: the objects of ``cup_spawn_mode="cube"`` and ``"proxy"`` are primitives the branch never reaches, and on the
reference cup — the one mode whose painted objects are **meshes** — every cup mesh arrives with ``uvs is None`` and
``texture is None``, so the context's ``texture_data`` holds no entry at all. A shape's surface here **is** therefore its
per-shape colour (``model.shape_color``) — the reference cup's own colour included — which :mod:`deps.visual` authors at
spawn and this module rewrites per episode. See ``docs/04-hardware`` §9 for the measurement, and for the one route that
would carry a texture: a converted model file's mesh, which does have UVs.

**The light array is scene-wide and the colour array is not.** ``lights_*`` holds one entry per light for the whole
scene, so a directional light is a single entry however many environments there are, and a **spot is written once per
environment** — one entry per environment, positioned in that environment's own frame. Each environment is then lit by
its own lamp: the cone's own cosine cut (0.85-0.95, about 32 degrees half-angle) and the ``1/d^2`` falloff keep a lamp
to the table it stands over, measured in ``tests/integration/test_appearance_render.py``. A per-shape colour is a row
per (shape, *world*), so paint varies between the environments of one wave where lighting cannot.

**A sky is geometry, and its shading is cancelled rather than avoided.** A ray that hits nothing writes a flat
``clear_color`` baked into the kernel, so no direction exists at which to sample an environment map: a ball the camera
stands inside is the only sky this tracer can draw, and :mod:`deps.newton_sky` builds it. But there is no unlit
material either — every surface is ``albedo * (ambient + sum(lights))`` — so a ball left to itself is a *lit* dome whose
map comes out multiplied by a factor running from about **0.05** looking down to about **0.78** looking up. Two things
make a background of it instead: every vertex normal is pinned to up, which collapses that factor to **one number per
channel** for a rig of directional lights, and :func:`write_sky` writes the ball's colour row as that number's
reciprocal — so what a frame draws where the sky is, is the map. Measured: the row is ``(1.287, 1.287, 1.247)`` under
the renderer's own light, and a white map then reads **255** (``tests/integration/test_sky_render.py``). A **spot's**
term is deliberately not in that number: its falloff varies across a ball tens of metres wide, and at that range
``1 / (1 + 0.02 d^2)`` is under 2 %, which is the size of the error a spot rig leaves.

**This file is the face of a split, and every name the siblings define is re-exported here.** What an appearance is
*stated as* — the constants and the five dataclasses — is in :mod:`hardware.sensors.appearance_state`; reaching the
tracer state behind a camera is in :mod:`hardware.sensors.appearance_resolve`; the built model's rows, and the paint
written into them, are in :mod:`hardware.sensors.appearance_rows`; the light rig and the sky are in
:mod:`hardware.sensors.appearance_light`; and the maps and the texture table are in
:mod:`hardware.sensors.appearance_map`. A re-exported name is a copy, so a constant a caller assigns at runtime must
be assigned on the module whose code *reads* it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "LIGHT_KINDS",
    "MAP_PATTERNS",
    "LightState",
    "MapState",
    "PaintState",
    "ShapeRow",
    "TracerAppearance",
    "map_image",
    "map_rows",
    "read_light_rig",
    "read_texture",
    "shape_rows",
    "sky_level",
    "texture_table",
    "tracer_appearance",
    "write_light_rig",
    "write_paint",
    "write_sky",
    "write_texture",
]


from hardware.sensors.appearance_state import (
    _AMBIENT_INTENSITY,
    _AMBIENT_SKY,
    LIGHT_KINDS,
    MAP_PATTERNS,
    LightState,
    ShapeRow,
    PaintState,
    MapState,
    TracerAppearance,
)

from hardware.sensors.appearance_resolve import (
    _render_config,
    _render_context,
    tracer_appearance,
)

from hardware.sensors.appearance_rows import (
    map_rows,
    shape_rows,
    write_paint,
)

from hardware.sensors.appearance_light import (
    read_light_rig,
    sky_level,
    write_light_rig,
    write_sky,
)

from hardware.sensors.appearance_map import (
    _image_pixels,
    _warp_texture,
    map_image,
    read_texture,
    texture_table,
    write_texture,
)
