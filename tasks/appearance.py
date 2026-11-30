"""What a run's scene *looks like*: the light rig it is lit by, and the paint its objects wear.

A task's scene is what the MDP reads; its **appearance** is what a camera draws, and the two are separate statements
because only the first is about the task. This module is the second: the configuration (:class:`AppearanceCfg`), and the
per-episode draw that turns it into values the tracer shades with. What the tracer reads — the five light arrays, a
light with no colour and no intensity, a surface that is an albedo rather than a texture — is
:mod:`hardware.sensors.appearance`, and the reasons are stated there; this module is the *policy* half.

**The whole feature is inert until a config states a range.** Every draw is a uniform sample about the value the class
declares, and every range defaults to zero, so a task that says nothing about its appearance draws nothing, consumes no
randomness, and renders exactly what it rendered before this module existed. What a run turns on is *what may vary*:

* a **light's position** — a uniform box about the stated position [m], a spot's alone: a directional light's rays are
  parallel, and a position it cannot read is refused rather than ignored;
* a **light's facing** — a cone about the stated direction [deg], uniform over the cone's solid angle, or
  ``aim="centre"``, which re-aims the light at :attr:`LightingCfg.aim_point` *after* the position draw. Those are two
  different statements and both are wanted: "the lamp moves, and always points at the workspace" is ``aim="centre"``,
  and "the room's light comes from elsewhere tonight, at the same angle" is a held direction with no position;
* a **light's on/off** — the probability it is on in an episode [-]. The tracer has no intensity, so this is the only
  level control there is: an episode is lit by one light or by two;
* an **object's paint** — a hue offset [deg] and multiplicative saturation and value half-ranges about the colour the
  object was built with, drawn **per environment**, because a shape's colour row is per (shape, world);
* an **object's map** — the pattern over that colour, one of a few generated maps or the one its own asset binds, its UV
  tiling, and the probability it is drawn at all, also per environment. It is a separate statement from the paint because
  it acts on a separate array and needs a surface the paint does not: a **mesh with per-vertex UVs**. The tracer
  multiplies the map into the colour row, so the two compose — the paint is the hue and the map is the pattern — and a
  body that carries no UV set cannot wear one at all, which is refused where the draw is stated rather than drawn;
* the **sky** — an environment map behind everything instead of the void, drawn on a ball the camera stands inside,
  because a ray that hits nothing writes a flat colour baked into the tracer's kernel and there is no other place to put
  one. It is the one statement here that is neither drawn per episode nor per environment: the ball is a *scene* shape,
  so it belongs to a collection the way the rig does.

**The rig and the sky are the scene's, and the paint is not.** The tracer's light array is scene-wide, so the lighting
is resampled per *flight* of trials (:attr:`LightingCfg.mode`), and the ball is a single shape of the model, so its map
and its level are one statement for every environment. The paint and the maps are per environment per episode, because a
shape's colour row and a map's table row are per (shape, world). A wave of 32 environments therefore wears 32 paints and
shares one rig and one sky.

**The draw is a function of the trial's seed.** It comes from the global random stream that the runner seeds per trial
(``tools/run_task.py``: ``torch.manual_seed(seed_of(trial))``), drawn *after* the family's own layout sample — so an
episode's appearance is reproducible from ``--seed`` exactly as its layout is, and the run's record of the seeds is what
reproduces it. It is not written into the episode record: the frames are the record of it.

**This file is the face of a split, and every name either half defines is re-exported here.** The statement — the
constants, the two entry helpers and every config class with its refusals — is in :mod:`tasks.appearance_cfg`; the
draws and the maths behind them are in :mod:`tasks.appearance_draw`. A re-exported name is a copy, so a constant a
caller assigns at runtime must be assigned on the module whose code *reads* it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from deps import configclass, linear_to_srgb, srgb_to_linear
from hardware.sensors.appearance import MAP_PATTERNS, LIGHT_KINDS, LightState, MapState, PaintState, ShapeRow, map_image

__all__ = [
    "LIGHT_RESAMPLE_MODES",
    "AppearanceCfg",
    "LightCfg",
    "LightDrawCfg",
    "LightingCfg",
    "PaintCfg",
    "SkyCfg",
    "TextureCfg",
    "draws_lighting",
    "paint_entries",
    "paint_targets",
    "sample_lighting",
    "sample_paint",
    "sample_texture",
    "texture_entries",
    "texture_targets",
]


from tasks.appearance_cfg import (
    LIGHT_RESAMPLE_MODES,
    _AIM_MODES,
    _MAX_DIRECTION_DEG,
    _MIN_SKY_SEGMENTS,
    paint_entries,
    texture_entries,
    LightDrawCfg,
    LightCfg,
    LightingCfg,
    PaintCfg,
    TextureCfg,
    SkyCfg,
    AppearanceCfg,
    _unit,
)

from tasks.appearance_draw import (
    _MIN_REPEAT,
    draws_lighting,
    sample_lighting,
    paint_targets,
    sample_paint,
    texture_targets,
    sample_texture,
    _draw_repeat,
    _jitter,
    _draw_position,
    _draw_cone,
    _clamp,
    _rgb_to_hsv,
    _hsv_to_rgb,
)
