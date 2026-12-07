"""The appearance a **prim-reading** renderer draws: the same rig, paint and map, written into the USD stage.

Module 04's third appearance mechanism, beside :mod:`sensetwin.sensors.appearance` (the tracer's arrays). The draws are
not this module's: :mod:`tasks.appearance` resolves a config into :class:`~sensetwin.sensors.appearance.LightState`,
:class:`~sensetwin.sensors.appearance.PaintState` and :class:`~sensetwin.sensors.appearance.MapState` values, and what
this module owns is **where an ``isaac_rtx`` frame reads them**: the stage's own lights and materials
(``docs/envs/appearance.md``).

**A light prim has to exist before the camera renders, and that is measured.** ``tests/integration/test_isaac_rtx_render.py``
holds both halves and runs them inside the app: with the scene's own ``DomeLight`` authored to intensity 0 first — so
nothing saturates — a ``UsdLux`` light authored *after* the environment existed moves the frame's mean by **0.26** of
255, while a rig the *scene* built lights it to a mean of **65.10**. The other direction is measured on the play scene:
driving the scene's own dome to intensity 0 takes a lit frame from a mean of **228.74** to **1.48**, which is the proof
that an *attribute* change on a light prim is what an episode's draw can be. So a rig's prims are entities of the
**scene** — spawned with it, from the declaration a config makes — and an episode's draw only ever changes attributes on
them. **Geometry and materials are not like this**: measured on the play scene, a sphere authored after the environment
existed appeared in **2552** of its pixels and a ``UsdPreviewSurface`` bound then to a cup changed **309** of its, which
is why the paint and the maps are written where the draw happens — and the same test paints a cup's own gprim, which
puts **172** magenta pixels in a frame that had **0**.

**Those numbers are the app-backed renderer's, and the library RTX renderer is the other case.** It draws a snapshot it
exported, so a write made after that export reaches a frame only once the scene is exported again — which is what
:func:`sensetwin.sensors.vision.stage_reload.refresh_stage_views` does for the draws below (`docs/sim/rendering.md`).
Both halves matter: the writes land on the stage either way, and only the rebuild puts them in front of a camera.

**A USD light's emission direction is its own -Z.** Measured the same way: an identity-oriented ``DistantLight`` lights
the table from above, so :func:`light_orientation` builds the rotation that puts the draw's direction on that axis — the
same ``-Z`` convention :func:`sensetwin.sensors.camera.camera_orientation` uses for a camera prim, for the same reason.

**The level is this backend's own, because the tracer has no intensity.** ``compute_lighting`` returns one scalar the
shading pass multiplies into the albedo, so the tracer's rig expresses *level* by how many lights are on and a spot's
strength by its distance (``docs/envs/appearance.md``). A USD light has an intensity,
so an active one is authored at
:data:`STAGE_LIGHT_LEVEL` for its kind and an inactive one at 0 — which keeps ``draw.chance`` the level control it is.
Two active lights therefore **add** here where they *clip* on the tracer, and the levels are the sim path's own.

**A map is written as the file the texture reads, composed the way the tracer composes it.** The tracer multiplies a
map into the shape's colour row, so a drawn map and a drawn paint are one albedo; the graph this tier writes has no
multiply node, so the product is baked into the image (:func:`write_texture`) and read with ``sourceColorSpace = "raw"``
— no decode — which is what makes both backends shade the same surface. The files live in one temporary directory per
process, keyed by the image's own bytes, because a texture is a file and thirty-two environments that draw one pattern
draw one file.

**What lives where.** This file is the face: ``hardware/sensors/stage_appearance_names`` holds the stage's own
names, ``..._lights`` the configs, the spawner and the light geometry, ``..._surfaces`` the rows a draw can name,
``..._draws`` the four writes an episode makes, and ``..._rig`` the state a scene built — and every name that was
importable from here before the split still is.
"""

from __future__ import annotations

import hashlib
import math
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sensetwin.sim.backends import AssetBaseCfg, DistantLightCfg, configclass
from sensetwin.sim.backends.visual import author_display_color, linear_to_srgb, srgb_to_linear
from sensetwin.sensors.vision.appearance import LIGHT_KINDS, LightState, MapState, PaintState, ShapeRow

from sensetwin.sensors.vision.stage_appearance_draws import _TEXTURE_DIRECTORY, map_file, set_attributes, write_light_rig, write_paint, write_sky, write_texture
from sensetwin.sensors.vision.stage_appearance_lights import RigLightCfg, SpotLightCfg, _as_gf, _cross, _quaternion, _unit, light_orientation, prim_name, rig_fields, spawn_stage_light, stage_light_path
from sensetwin.sensors.vision.stage_appearance_names import SPOT_CONE_HALF_ANGLE_DEG, STAGE_DOME_PATH, STAGE_ENV_ROOT, STAGE_LIGHT_LEVEL, STAGE_RIG_FIELD_PREFIX, STAGE_RIG_ROOT
from sensetwin.sensors.vision.stage_appearance_rig import StageAppearance, StageRig, StageRigLight, stage_appearance, stage_rig
from sensetwin.sensors.vision.stage_appearance_surfaces import _material_shaders, _surface_colour, _world_of, encoded, stage_map_rows, stage_surfaces


__all__ = [
    "SPOT_CONE_HALF_ANGLE_DEG",
    "STAGE_DOME_PATH",
    "STAGE_ENV_ROOT",
    "STAGE_LIGHT_LEVEL",
    "STAGE_RIG_FIELD_PREFIX",
    "STAGE_RIG_ROOT",
    "RigLightCfg",
    "SpotLightCfg",
    "StageAppearance",
    "StageRig",
    "StageRigLight",
    "light_orientation",
    "rig_fields",
    "spawn_stage_light",
    "stage_appearance",
    "stage_light_path",
    "stage_map_rows",
    "stage_rig",
    "stage_surfaces",
    "write_light_rig",
    "write_paint",
    "write_sky",
    "write_texture",
]
