"""The vision-based tactile sensor's renderer: a depth plane off a deformed coat, and the network that colours it.

A camera in this framework is photographed by the tracer, which is handed a shape BVH
(``newton.geometry.build_bvh_shape`` walks ``model.shape_count``). A gel pad is not a shape — it is a soft body, and its
surface is a function of an integrated particle state — so no camera of this tier can photograph one, at any resolution.
That is why this module exists and why it casts its own rays: it owns a :class:`warp.Mesh` over the pad's **coat** and
raycasts it once per pixel, which is exactly the path :mod:`sensetwin.sensors.camera` takes for a rigid body except that
the mesh is rebuilt from the solver's own vertices instead of refit from a prim's transform.

**The pipeline, in the order Taccel established it, because the network was trained on its output.** One ray per pixel
from the grid's camera through the point its pixel samples on the contact face; the hit's **drop along the pad's own
``-z``** becomes a depth ``ray_start_level - drop``, clipped to
:attr:`~sensetwin.sensors.pad.PadGrid.depth_clip`, and that plane is what a study reads as the deformation signal; the
same hit carries the **normal** of the coat it landed on, blended across that triangle from its own vertices; and a small
MLP takes that normal and a positional encoding of the pixel's own index and answers a **residual** in ``[-1, 1]`` that
is added to a reference photograph of the pad at rest. The last step is the whole point of the design: the network does
not draw a tactile image, it says how this pad's appearance *differs* from the one picture of it that was ever taken.

**The normal is the coat's own, and not the depth plane's.** The plane is a *signal* — how deep the gel is — and a poor
surface: the triangle a ray lands on is flat, so a normal read off the plane is one value over the whole facet and jumps
at its edges, which paints a mosaic with one colour per facet rather than a picture of a smooth elastomer. The normal
therefore comes from the mesh itself — :func:`vertex_normals` at its vertices, blended across the triangle the ray hit —
and one smooth 0.5 mm press separates the two cleanly: the step between neighbouring pixels' normals is **0.01876** of a
unit normal off the plane and **0.00031** off the mesh, and the picture's pixels that step by more than 4 of 255 fall
from **0.290 %** to **0.019 %** (`tests/hardware/test_vbts.py`). That is what Taccel's *finest* gel buys — 53 times the
particles, a 58 times larger asset, and every measured number in `docs/sensors_and_calibration.md` re-fitted — for a gather over
the coat's own vertices. :func:`depth_to_normal` keeps the plane's own reading, which is what
:mod:`tools.diag_tactile` reports beside this one, so the difference stays a measurement.

**The pixel convention is stated once, in :meth:`sensetwin.sensors.pad.PadGrid.pixel_axes`, and this renderer is built on
it.** Taccel puts the *row* first — its ray grid builds ``(row, col)`` and so does its positional encoding — and this tier
puts the *column* first, in the rays, in the projection and in the encoding alike. Each is self-consistent, and the two
are transposes of each other for an asymmetric deformation, which is invisible in Taccel's own results because its pad is
square and its rest state symmetric.

**The normal follows that convention, and that is not a relabelling either.** A mesh normal is ``(-dz/dx, -dz/dy, 1)``
with ``x`` first and this tier's ``x`` is the column, so the first component is the slope along the columns — paired with
a coordinate whose first component is the column as well. Taccel takes its two differences the other way round (the
*row's* slope first in ``depth_to_normal``) and so pairs the other axis; emulated on one physical deformation the two
frames differ by up to **136.56 of 255** on a 1 mm dimple (`tests/hardware/test_vbts.py`). This tier keeps the consistent
pairing, because the coordinate it sends is ``(column, row)`` — and because the panel's rays, its markers and its picture
are all drawn from that one grid, so the other pairing would turn the shading a quarter turn away from the press a reader
can see. Following Taccel here would mean reproducing an inconsistency rather than a measurement.

**A read is a host-side forward pass**, so a tactile sensor is not CUDA-graphable for the same reason a camera's is not
(``tasks/mdp/cameras.py`` declares ``@warp_capturable(False)``): the depth plane is a device buffer and the network is a
``torch`` module, so a frame costs a device-to-host copy of one plane and one forward. That is the cost a study pays
per pad per frame, and it is measured rather than assumed (:mod:`tools.diag_tactile`).

**What lives where.** This file is the module's face and holds no code of its own: the one subject it used to state
turned out to be three, and each is a sibling beside it — ``hardware/sensors/vbts_cast`` the ray cast, the pad state
it is handed and the plane's own and the coat's own normals, ``hardware/sensors/vbts_mlp`` the positional encoding,
the colour network and the weights and reference picture it is read with, and ``hardware/sensors/vbts_render`` the
renderer that owns the mesh, the grid and the per-frame reads. Every name that was importable from here before the
split still is: the module's own imports are kept, and everything that moved is re-exported below.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import warp as wp

from sensetwin.sensors.tactile.pad import PadRig, marker_points

from sensetwin.sensors.tactile.vbts_cast import RAY_MAX_DISTANCE, PadState, depth_to_normal, raycast_depth_kernel, vertex_normals
from sensetwin.sensors.tactile.vbts_mlp import VbtsMlp, load_mlp, pixel_encoding, read_reference
from sensetwin.sensors.tactile.vbts_render import VbtsRenderer
from sensetwin.sensors.tactile.vbts_scene import ShapesSight, current_state, scene_model


__all__ = [
    "RAY_MAX_DISTANCE",
    "PadState",
    "ShapesSight",
    "VbtsMlp",
    "VbtsRenderer",
    "current_state",
    "depth_to_normal",
    "load_mlp",
    "pixel_encoding",
    "raycast_depth_kernel",
    "read_reference",
    "scene_model",
    "vertex_normals",
]
