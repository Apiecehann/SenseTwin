"""Module 07 — a trial's tool path, drawn through a lens rather than through a plotting library.

**What a path is, and where it comes from.** A recording holds every control step's measured tool poses
(``robot/state/ee_pose``, ``docs/11-recording`` §2) and the frames its cameras saw, so "where did the hand actually go"
is a question that file already answers: a path is arithmetic on states a run wrote down, and drawing it needs no
simulator, no renderer and no second run. This module is the arithmetic and the drawing;
``tools/track_from_recording.py`` is what reads the file and hands it a :class:`ToolPath`.

**Why the two views are lenses and not axes.** A path is a curve in metres, and the two questions a person asks of it
are "what shape did it make" and "where in the room was it". The first is a drawing at a scale — an **orthographic**
lens looking down the world's ``-z``, whose image coordinate is a lateral distance in metres (``docs/04-hardware`` §4),
so equal lengths on the paper are equal lengths in the world. The second is a **pinhole** placed up and back from the
path's own bounding sphere, which is what a path looks like from a person's viewpoint. Both are
:class:`~visualization.software.Camera`s — the same object a state-drawn panel and a re-projection go through — so a
path drawn here and a path drawn on a recorded frame (§13) cannot be two different projections of it.

**What is drawn, and what deliberately is not.** A polyline through the projected points, coloured by the step it
belongs to; a dot at each end in its own colour; an orientation tick along the tool's local ``+z`` every so many
points, because the approach axis is what a grasp is read from; and the world origin as a three-colour triad, so a path
has a fixed reference rather than only its own shape. Nothing else: a path is one pixel thick and cannot hide behind
itself, so a z-buffer and a mesh list would be a renderer for a subject that has neither. The plan and perspective
views therefore show the path in an empty world — the table, the cup and the robot are in the camera's frames (§13) and
in ``tools/render_video.py``'s scene, and neither is in a file a path is read from.

**A point has no pixel in some places, and that is not a drawing fault.** A ``Camera`` reports whether a lens has a
pixel for a point at all, and a segment is drawn only when both of its ends do — the same rule
:func:`~visualization.software.render_frame` applies to a triangle. A segment whose two ends are a quarter of the panel
apart is dropped as well, for the reason :data:`~visualization.software.MAX_PANEL_SPAN` gives: on a panorama or a
fisheye, that is a segment that crossed the discontinuity and not a segment that was long.

**What lives where.** This file is the module's face and nothing else: the whole of it moved to the two siblings
beside it, and every name that was importable from here before the split still is. :mod:`visualization.track_path`
holds the path, its numbers and the two cameras that frame it; :mod:`visualization.track_draw` holds the ink, from
the two endpoint colours through to the inset and the origin triad.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from hardware.sensors.lens import MODE_ORTHOGRAPHIC, MODE_PERSPECTIVE, LensModel
from visualization.software import BACKGROUND, MAX_PANEL_SPAN, Camera

from visualization.track_draw import (
    INSET_BORDER_RGB,
    MIN_INSET_SIDE,
    ORIGIN_TRIAD_M,
    OUTLINE_RGB,
    PATH_END_RGB,
    PATH_START_RGB,
    TICK_RGB,
    TRIAD_RGB,
    _drawable,
    _on_screen_extent,
    _ramp_colour,
    _segment_is_drawable,
    _stamp,
    _stroke,
    annotate,
    draw_inset,
    draw_origin,
    draw_path,
    stroke_width,
)
from visualization.track_path import (
    ToolPath,
    TrackError,
    _FIT_FILL,
    _FIT_PASSES,
    _MIN_COVER_M,
    _MIN_RADIUS_M,
    _PLAN_DISTANCE_M,
    _centre_and_radius,
    path_numbers,
    perspective_camera,
    plan_camera,
)

__all__ = [
    "INSET_BORDER_RGB",
    "ORIGIN_TRIAD_M",
    "OUTLINE_RGB",
    "PATH_END_RGB",
    "PATH_START_RGB",
    "TICK_RGB",
    "TRIAD_RGB",
    "ToolPath",
    "TrackError",
    "annotate",
    "draw_inset",
    "draw_origin",
    "draw_path",
    "path_numbers",
    "perspective_camera",
    "plan_camera",
]
