"""The pad panels a recording draws: the gel the camera panels see, and the panel painted from a sensor's own read.

A pad is a soft body, so it is in no rigid mesh this rasteriser is handed, and its picture is the ray cast the sensor
makes at its own coat rather than anything this tool computes. Both are drawn from the sensor's read -- the body's own
vertices and the depth plane -- so the picture and the reading cannot disagree about where the gel is.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from hardware.sensors.tactile import pad_paint
from hardware.sensors.tactile_constants import (
    PAD_DEPTH_COLOUR,
    PAD_MARKER_COLOUR,
    PAD_MARKER_SPAN,
    PAD_PICTURE_SCALE_M,
)
from visualization.software import BACKGROUND, Mesh

PAD_GEL_COLOUR: tuple[int, int, int] = (214, 138, 122)
"""The colour a pad's **gel** is drawn in the camera panels [-], so that the thing a pad presses with is in the picture.

A pad is a soft body and this tool's rasteriser is handed the *rigid* scene — the robot's collision meshes, the object and
the table (`load_assets`) — so the gel is in no frame, and the 6.9 mm of it between a finger's metal face and the object it
presses reads as bare metal where the contact actually is. Measured on the rod cycle, the jaw *and* palm contact sensors
read **0.00 N at every one of its 143 control steps**, because a pad's articulation is excluded from particle collisions
by design (`deps.newton_pad`, `docs/04-hardware` §14.5) — so the caption cannot say the gel is touching either, and the
picture has to. The gel's own closed body is drawn from the vertices the sensor itself reads, in the world
(`pad_gel_mesh`), so the picture and the reading cannot disagree about where it is — and the body, not the coat, because
the coat is a disc edge-on to a camera that looks across the closing axis.

**A silicone pink and not a beige**, because the scene already has one: the object is drawn in ``COLOURS["cup"]``
(232, 228, 214) and the first gel colour here (222, 212, 192) was close enough to it to be read as the object — measured on
the rod cycle, the two are 7.6 counts apart in blue at equal shading, which is inside what a viewer resolves. A pad that
cannot be told from the thing it is pressing diagnoses nothing.
"""

PAD_MARGIN: int = 8
"""Pixels of margin a pad's plane is scaled inside [-], so the grid never touches the caption."""

PAD_SCALE_MM: float = PAD_PICTURE_SCALE_M * 1e3
"""The indentation a pad panel paints at full brightness [mm], the default of ``--pad-scale-mm``.

The tier's own shipped scale (:data:`hardware.sensors.tactile_constants.PAD_PICTURE_SCALE_M`), in the unit this tool's
flag states it in. **A panel is read against the scale it is painted on, so the scale is the sheet's and every tactile
sheet states one.** The default is anchored on what a *plane* reads, because the grid's own ``depth_clip`` is not a
picture's range: a pad nothing is touching casts **0.0003 mm** even with the arm at its fastest
(``tests/integration/test_tactile_pad.py``), and the benchmark cube's carry casts a plane whose deepest pixel is
**0.5733 / 0.5958 mm** — so a millimetre paints that grip at **146 / 151 of 255** and makes saturation mean "deeper than
that" rather than a shade. **The press is a different read and a deeper one**:
:func:`hardware.sensors.tactile.pad_press` takes the *vertices* and reads **0.7775 / 0.7809 mm** over the same carry, so a
scale stated from the press is a **third** larger than the panel it is stated for needs. A bare pad is the third number
and is far smaller — a 2 mm indenter push indents this gel **0.0540 mm** (``tools/diag_tactile.py``).
"""


def pad_gel_mesh(sensor: object, triangles: np.ndarray) -> Mesh:
    """Returns one pad's **gel** as a mesh in the world, for the camera panels to draw.

    The one place in this tool where a *soft body* is drawn, and it is drawn from the sensor's own read rather than from
    the asset: ``TactileSensor.data.coat_points`` is the body's vertices in the world, and the triangles are the closed
    body's boundary (``hardware.sensors.pad.outward_faces``). So the gel a camera panel draws is the same body that pad's
    own panel is painted from, at the same instant (:data:`PAD_GEL_COLOUR`).

    **Wound outward, and that is what makes the cull keep the outside.** This rasteriser draws a face only when its
    normal faces the eye (:func:`visualization.software.render_frame`), and a pad asset's own boundary is *not* outward:
    two of the four faces generated per tet come out pointing into the body, measured on the shipped pad at **113 of its
    192** boundary triangles, so handed the file's own winding the drawn gel was see-through — measured on that asset at
    rest, with the same rasteriser, **17.67 %** of the gel's silhouette from the coat side and **34.01 %** from the side
    came out as background (``tests/tools/test_render_video_pads.py``).

    **The closed body and not the coat**, which is what the first attempt drew. The coat is the contact face of a closed
    body — a disc in the plane the pad presses in — and a camera that looks across the closing axis sees that plane
    edge-on, so a 40 mm disc projects to a line. Measured: with the coat drawn and nothing else changed, the camera panel
    of the same frame differed by **40 pixels in one 6x8 box, all of them a caption digit**, which is a picture with no
    gel in it. The body has thickness, so it is in the frame from wherever the camera is.

    Args:
        sensor: The live tactile sensor.
        triangles: ``(f, 3)`` body vertex indices, from the rig's boundary: a function of the asset alone, so a caller
            reads it once rather than per frame.

    Returns:
        The mesh, already in the world — a pad's vertices are the simulator's, so no placement is applied to it.
    """
    points = sensor.data.coat_points
    return Mesh(np.asarray(points[0].detach().cpu().numpy(), dtype=np.float64), triangles, PAD_GEL_COLOUR)


def pad_panel(
    picture: np.ndarray,
    scale: float,
    size: tuple[int, int],
    annotations: Sequence[str],
    markers: np.ndarray | None = None,
) -> Image.Image:
    """Returns one pad's picture as a panel the size of a camera's, with the same caption block.

    **A pad is not drawn by the rasteriser and not by a backend.** Its picture is the ray cast
    ``hardware.sensors.vbts`` makes at its own coat (``docs/04-hardware`` §14.3), so this tool *asks the sensor* for it
    and paints it — which is why a pad panel is the one panel here that is the sensor's own output rather than this
    tool's opinion of the scene. And there are two pictures a sensor can give, because there are two reads of one value:
    the **depth plane**, painted on a stated ``scale``, and the **colour frame** the network makes of that plane, which
    is a photograph and is pasted as it comes.

    **The two are told apart by their shape, which is how the tier tells them apart everywhere**: a plane is
    ``(height, width)`` metres and a frame is ``(height, width, 3)`` bytes, which is why ``VbtsRenderer.render`` can only
    be built beside the reference picture it is a residual against. The colour frame is not painted on a scale — the
    network's answer is already in the reference photograph's own units, and a second scale over it would be a shade of
    a shade.

    **The plane is painted on a stated `scale` and not on the grid's ``depth_clip``**, and that is a fix rather than a
    preference: a plane painted on the clip puts a working grip at the top of the scale and reserves nothing, and the clip
    is not a picture's range in the other direction either — the reading a **mis-seated** pad makes is the grid's clip
    itself (measured: 3.000 mm, saturating, with 1,644 of its 4,096 rays missing, ``deps.newton_pad.place_pads``). The
    benchmark cube's carry peaks at **0.5733 / 0.5958 mm** on this read, so a millimetre paints that grip at
    **146 / 151 of 255** and makes saturation mean "deeper than that", which is a *statement* rather than a shade — while
    the pad's *vertex* read of the same carry is **0.7775 / 0.7809 mm**, a third deeper, which is why the scale is stated
    against the plane this painter is handed and not against a press. A bare pad's own press is far smaller —
    **0.0540 mm** on a 2 mm indenter push (``tools/diag_tactile.py``) — so a sheet states the scale its object needs and no
    default is right for all of them.

    **And it carries the pad's own markers**, because a depth plane on its own is a surface with no features on it and a
    reader cannot tell a soft imprint from a dead sensor. The 64 dots are the pad's own fabrication
    (:func:`hardware.sensors.tactile.pad_markers`), each a barycentric weight on a triangle of the deformed coat, so a
    press is *visible as dots moving* — which is what a vision-based tactile image is, and the whole of what a real
    sensor's own photograph shows.

    **The dots' motion is a read of its own and is deliberately not drawn.** A printed dot deforms with the gel it is
    printed on, so a sensor that photographs one shows a dot and nothing else — a dot, a second dot where it used to be
    and a line between them is a *plot* of a read, and a panel that carried it would be an instrument's output wearing a
    photograph's clothes. The read is not lost, it is stated: the caption carries the furthest marker's displacement in
    pixels (:func:`hardware.sensors.tactile.pad_flow`), which is the number the arrows were there to make legible. It
    needs stating because the motion is *sub-pixel*: measured on this tier's cycle, the close's own press moves the furthest
    marker **0.254 / 0.256 px** at control step 140 and **0.296 / 0.300 px** at 150, and the first step of the lift — where
    the object's weight arrives — moves it **1.223 / 1.186 px**, settling at **0.41 px** over the carry.
    :data:`PAD_MARKER_SPAN` is how big the dot is, and it is stated against the *picture* for a reason.

    The picture is square in the pad's own grid and the panel is not, so it is scaled to fit and letterboxed rather than
    stretched: a stretched tactile image moves every pixel off the coat vertex it was cast at, which is the same reason
    :func:`visualization.software.side_by_side` centres a panel instead of stretching it. The scale is a whole number of
    panel pixels per picture pixel, so a pixel stays a pixel.

    Args:
        picture: The pad's picture. ``(height, width)`` the depth plane [m], as
            :func:`hardware.sensors.tactile.pad_depth` returns it — or ``(height, width, 3)`` uint8 the colour frame, as
            :func:`hardware.sensors.tactile.pad_rgb` returns it.
        scale: The indentation painted at full brightness [m]; deeper pixels are clipped to it. Read only for a plane.
            Stated by ``--pad-scale-mm`` and written in the caption, because a plane with no scale on it is a picture of
            a shape and not of a distance.
        size: The panel's ``(width, height)`` [px].
        annotations: The caption lines, drawn where :func:`visualization.software.render_frame` draws its own.
        markers: ``(n_markers, 2)`` the markers' ``(column, row)`` in the picture's pixels
            (:func:`hardware.sensors.tactile.pad_markers`), or ``None`` for a pad that carries none.

    Returns:
        The panel.

    Raises:
        ValueError: If the picture is neither a depth plane nor a three-channel colour frame.
    """
    width, height = int(size[0]), int(size[1])
    panel = Image.new("RGB", (width, height), BACKGROUND)
    # The painting itself is the tier's (`pad_paint`), so a panel and a recorded pad frame are one picture rather than two
    # readings of one: what this tool adds is the letterbox and the caption, and the dots at the size it pastes at.
    picture = Image.fromarray(pad_paint(picture, scale), mode="RGB")
    rows, columns = picture.height, picture.width
    factor = max(1, min((width - 2 * PAD_MARGIN) // max(columns, 1), (height - 2 * PAD_MARGIN) // max(rows, 1)))
    picture = picture.resize((columns * factor, rows * factor), Image.NEAREST)
    left, top = (width - picture.width) // 2, (height - picture.height) // 2
    panel.paste(picture, (left, top))
    if markers is not None and len(markers):
        draw = ImageDraw.Draw(panel)
        # A marker is at a fractional pixel index, and a pixel index names a pixel *centre*: `column + 0.5` is where
        # that centre's left edge starts, which is the block's own origin at this scale.
        radius = max(1, round(picture.width / PAD_MARKER_SPAN))
        for column, row in np.asarray(markers, dtype=np.float64):
            if not (0.0 <= column <= columns - 1 and 0.0 <= row <= rows - 1):
                continue
            x = left + (column + 0.5) * factor
            y = top + (row + 0.5) * factor
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=PAD_MARKER_COLOUR)
    draw = ImageDraw.Draw(panel)
    for row, text in enumerate(annotations):
        draw.text((10, 10 + 14 * row), text, fill=(235, 235, 235))
    return panel
