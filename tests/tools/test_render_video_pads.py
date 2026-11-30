"""The pad panels: the gel a camera panel draws, and the plane painted from a sensor's own read.

Both pictures come from the sensor rather than from this rasteriser's opinion of the scene, so what is pinned here is
that the drawn body is the body the sensor reads and that the plane is painted on the scale it is handed
(``tools/render_video_pads``).
"""

from __future__ import annotations

import numpy as np
import pytest


def test_the_drawn_pad_is_the_gels_closed_body_and_the_cull_keeps_its_outside():
    """The pads are soft bodies, and what a camera panel draws for one has to have an outside from every direction.

    A pad is not a collision mesh this rasteriser is handed, so the gel is the one thing its frames would leave out, and
    the 6.9 mm of it between a finger's metal face and the object is where a viewer otherwise sees bare metal pressing.
    Two ways to draw the wrong thing, both measured on the rod cycle: the rig's own *coat* is the contact face of a closed
    body — a disc in the plane the pad presses in — and a camera that looks across the closing axis sees that plane
    edge-on, so drawing the coat changed the camera panel by **40 pixels in one 6x8 box, all of them a caption digit**;
    and a body whose faces are wound inward is culled entirely. So the drawn mesh must be the body's boundary, must be
    more than its contact face, and must have front faces as seen from each of the six axes — which a disc does not.

    **And "wound inward" is not all-or-nothing on this asset, which is the half of that claim a viewer found first.** The
    boundary is stated in each face's owning tet's winding, so **113 of the shipped body's 192** triangles point into it,
    and a cull handed the file's own winding keeps the **far** side of the gel from all six axes: measured on that asset
    at rest with this rasteriser, **17.67 %** of the gel's silhouette came out as background from the coat side and
    **34.01 %** from the side. `outward_faces` is what the tool draws, its boundary encloses the body's own
    **8795.8224 mm^3** (`tests/hardware/test_pad_asset.py`), and from every axis the faces the cull keeps are the near
    ones.
    """
    import torch

    from hardware.sensors.pad import boundary_faces, outward_faces, pad_asset_path, read_pad
    from tools.render_video import PAD_GEL_COLOUR, pad_gel_mesh

    rig = read_pad(pad_asset_path("franka_pad_1e-05"))
    vertices = np.asarray(rig.mesh.vertices, dtype=np.float64)
    tets = np.asarray(rig.mesh.tets, dtype=np.int64)
    triangles = outward_faces(tets, vertices)

    class _Sensor:
        """The one attribute ``pad_gel_mesh`` reads: the body's vertices in the world, one row per environment."""

        class data:  # noqa: N801 - the name the sensor's own data object uses
            coat_points = [torch.as_tensor(vertices, dtype=torch.float32)]

    mesh = pad_gel_mesh(_Sensor(), triangles)
    assert mesh.colour == PAD_GEL_COLOUR
    assert len(mesh.faces) == len(triangles), "the panel does not draw the boundary it was handed"
    assert len(triangles) > len(rig.coat_faces), (
        "the pad's boundary and its contact face are the same size, so this asset cannot tell the two apart"
    )

    def kept(drawn: np.ndarray, eye: np.ndarray) -> np.ndarray:
        """The faces this rasteriser draws: the ones whose normal faces the eye (`visualization.software.render_frame`)."""
        corners = vertices[drawn]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        return np.einsum("ij,ij->i", normals, eye[None, :] - corners.mean(axis=1)) > 0.0

    for axis in range(3):
        for sign in (1.0, -1.0):
            eye = np.zeros(3, dtype=np.float64)
            eye[axis] = sign * 0.10
            front = kept(mesh.faces, eye)
            assert front.any(), f"a camera at {sign:+.0f} on axis {axis} sees no outside of the drawn gel"
            distance = np.linalg.norm(vertices[mesh.faces].mean(axis=1) - eye[None, :], axis=1)
            assert distance[front].mean() < distance[~front].mean(), (
                f"a camera at {sign:+.0f} on axis {axis} keeps the far side of the drawn gel: the faces this cull "
                f"keeps average {distance[front].mean() * 1e3:.3f} mm away against {distance[~front].mean() * 1e3:.3f} "
                f"mm for the ones it drops, which is a picture of the body's inside"
            )
            shipped = kept(boundary_faces(tets), eye)
            far = np.linalg.norm(vertices[boundary_faces(tets)].mean(axis=1) - eye[None, :], axis=1)
            assert far[shipped].mean() > far[~shipped].mean(), (
                "the file's own winding is the picture this case is against, and it keeps the far side from every axis"
            )


def test_a_pad_panel_paints_the_plane_on_the_scale_it_is_given_at_the_panel_size():
    """The one panel here that is a sensor's output: a depth plane, painted on a stated number of millimetres.

    Three things are pinned together because a picture can hide any of them. The panel is the *video's* size, so it tiles
    with the camera panels. The plane is painted on the scale it is handed — and **that scale is not the grid's clip**:
    a measured 2 mm push indents this gel **0.0540 mm** at its deepest while the grid clips at 3 mm, so a plane painted on
    the clip shows the press at **4 of 255** where the millimetre paints it at **13 of 255** — both below the **28 of 255**
    the letterbox background stands at, which is why the press is read at its own pixel and not at the panel's maximum.
    And a pixel at the scale is the paint colour while a pixel at rest is not.
    """
    from PIL import Image

    from tools.render_video import PAD_DEPTH_COLOUR, PAD_SCALE_MM, pad_panel

    scale = PAD_SCALE_MM * 1e-3
    assert scale == pytest.approx(1.0e-3), "a millimetre, against a bare pad's press of 0.0540 mm"
    depth = np.zeros((32, 32), dtype=np.float32)
    depth[16, 16] = scale
    panel = pad_panel(depth, scale, (320, 180), ["a pad", "deepest 1.0000 mm"])
    assert isinstance(panel, Image.Image)
    assert panel.size == (320, 180)

    pixels = np.asarray(panel).reshape(-1, 3)
    painted = np.all(pixels == np.asarray(PAD_DEPTH_COLOUR, dtype=np.uint8), axis=1)
    assert painted.sum() >= 1, "the deepest pixel of the plane is not painted the paint colour"
    assert tuple(int(v) for v in np.asarray(panel)[0, 0]) != PAD_DEPTH_COLOUR, "the corner is the caption background"

    # The measured **0.0540 mm** press paints at **13 of 255** on the 1 mm scale and at **4 of 255** on the grid's 3 mm
    # clip — `pad_panel` truncates the byte, so the picture holds **4** — and both bounds are those two readings
    # (`tools/diag_tactile.py`, `hardware/sensors/gel.py`). They are read at the panel's centre, which the centred picture
    # always covers, because the letterbox background stands at **28 of 255** (`visualization.software.BACKGROUND`) and is
    # therefore the panel's maximum on either scale.
    press = np.full((32, 32), 0.0540e-3, dtype=np.float32)
    on_the_scale = int(np.asarray(pad_panel(press, scale, (320, 180), []))[90, 160, 0])
    on_the_clip = int(np.asarray(pad_panel(press, 3.0e-3, (320, 180), []))[90, 160, 0])
    assert on_the_scale >= 13, "the measured press paints at 13 of 255 on a 1 mm scale"
    assert on_the_clip <= 4, f"and {on_the_clip} of 255 on the clip, which is what a reader called black"

    # Deeper than the scale saturates, which is the one statement this panel makes that is not a shade: the artifact a
    # mis-seated pad reads as is 2.4 mm and up (`deps.newton_pad.place_pads`), and it is the only thing here that does.
    deep = np.full((32, 32), 5.0e-3, dtype=np.float32)
    assert int(np.asarray(pad_panel(deep, scale, (320, 180), []))[..., 0].max()) == PAD_DEPTH_COLOUR[0]


def test_a_pad_panel_pastes_a_colour_frame_and_refuses_a_picture_that_is_neither():
    """The panel's *other* picture: the frame the network draws, which is pasted rather than painted on a scale.

    A colour frame is already the sensor's own output in the reference photograph's units, so the one thing a panel must
    not do to it is scale it a second time — ``--pad-scale-mm`` is a statement about a **depth plane**, and a shade of a
    shade is not a picture of anything. What is pinned here is that the bytes survive at the panel's own scale, that the
    scale is not read on this path at all, and that a picture which is neither of the two is refused: a black rectangle
    is what a reader would call a dark pad rather than a bug.
    """
    from tools.render_video import pad_panel

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    frame[4:12, 4:12] = (200, 30, 90)
    # A 16 px frame in a 320 x 180 panel: `factor` is 10, so the picture is 160 px square at (80, 10) and the block of
    # 8 x 8 frame pixels on it is 80 x 80 panel pixels.
    panel = np.asarray(pad_panel(frame, 1.0e-3, (320, 180), ["colour"]))
    assert panel.shape == (180, 320, 3), "the panel is the video's size, rows first as a frame is"
    assert int((panel == np.array([200, 30, 90], dtype=np.uint8)).all(axis=-1).sum()) == 80 * 80
    assert np.array_equal(panel, np.asarray(pad_panel(frame, 9.0, (320, 180), ["colour"]))), (
        "the scale is not read on this path: a colour frame is the network's answer, in the photograph's own units"
    )

    with pytest.raises(ValueError) as refused:
        pad_panel(np.zeros((16, 16, 4), dtype=np.uint8), 1.0e-3, (320, 180), [])
    assert "colour frame" in str(refused.value), "neither picture is a black rectangle a reader calls a dark pad"


def test_a_pad_panel_draws_the_pads_markers_where_the_pad_says_they_are():
    """A depth plane on its own is a surface with no features on it: the dots are what a tactile image *is*.

    The panel is handed the markers in **pixels** rather than a pad, so what is pinned here is the drawing and the one
    piece of arithmetic it does: a grid pixel is several panel pixels, so a marker's fractional index has to become a
    panel position by the same factor the plane was scaled by. A marker off the grid is **not drawn** rather than clamped
    onto the edge — which is the difference between "the pad has 64 dots" and "the panel shows 64 dots", and the
    statement that made a 5.001 mm grid (`docs/04-hardware` §14.4) look like a pad.
    """
    from tools.render_video import PAD_MARKER_COLOUR, pad_panel

    marker = np.asarray(PAD_MARKER_COLOUR, dtype=np.uint8)
    depth = np.zeros((8, 8), dtype=np.float32)
    # An 8 x 8 grid in a 160 x 160 panel: `factor` is 18, so the plane is 144 px at (8, 8) and marker 0 is at 8 + 0.5*18.
    one = np.asarray(pad_panel(depth, 1e-3, (160, 160), [], markers=np.array([[0.0, 0.0]])))
    hit = np.all(one == marker, axis=-1)
    assert hit.any(), "the marker was not drawn at all"
    rows, columns = np.nonzero(hit)
    assert (float(columns.mean()), float(rows.mean())) == pytest.approx((17.0, 17.0), abs=1.0), (
        "a marker at the grid's own (0, 0) lands half a scaled pixel inside the plane's top-left"
    )

    off = np.asarray(pad_panel(depth, 1e-3, (160, 160), [], markers=np.array([[99.0, 0.0], [0.0, -1.0]])))
    assert not np.all(off == marker, axis=-1).any(), "a marker off the grid is not clamped onto the panel's edge"
    assert np.asarray(pad_panel(depth, 1e-3, (160, 160), [], markers=None)).shape == (160, 160, 3)
    assert np.asarray(pad_panel(depth, 1e-3, (160, 160), [], markers=np.zeros((0, 2)))).shape == (160, 160, 3)


def test_a_pad_panel_paints_the_dots_and_nothing_that_is_not_a_dot():
    """A printed dot deforms with the gel it is printed on, so a sensor photographs a dot and nothing else.

    The panel also carried each marker's *motion*: a line from where the dot had been to a blob four times the motion
    past where it is, which is how Taccel annotates its own flow and which a reader sees as **two dots and a line
    between them**. No real sensor shows that — a dot, a second dot where it used to be and a line joining them is a
    *plot* of a read, and a panel that carries it is an instrument's output wearing a photograph's clothes. The read is
    not lost: the caption states the furthest dot's displacement in pixels, which is the number the arrows made legible.

    So what is pinned here is the discard, from two sides: every pixel painted in the dot colour lies inside one of the
    dots' own discs, and there is no way to ask the panel for a movement at all.
    """
    from tools.render_video import PAD_MARKER_COLOUR, PAD_MARKER_SPAN, pad_panel

    marker = np.asarray(PAD_MARKER_COLOUR, dtype=np.uint8)
    depth = np.zeros((8, 8), dtype=np.float32)
    markers = np.array([[0.0, 0.0], [7.0, 7.0], [3.0, 5.0]])
    panel = np.asarray(pad_panel(depth, 1e-3, (160, 160), [], markers=markers))
    hit = np.all(panel == marker, axis=-1)
    assert hit.any(), "no dot was drawn at all"

    # The panel's own arithmetic, so the centres are derived the way the drawing derives them: an 8 px plane at
    # `factor` = 18 into a 160 px panel with an 8 px margin, and a dot's radius is the pasted width over the span.
    factor, left, top = 18, 8, 8
    radius = max(1, round(8 * factor / PAD_MARKER_SPAN))
    rows, columns = np.nonzero(hit)
    distance = np.full(len(rows), np.inf)
    for column, row in markers:
        distance = np.minimum(
            distance, np.hypot(columns - (left + (column + 0.5) * factor), rows - (top + (row + 0.5) * factor))
        )
    assert distance.max() <= radius + 1.0, (
        f"a marker-coloured pixel sits {distance.max():.1f} px from the nearest dot centre, and a dot's radius is "
        f"{radius} — a tail or a head would be tens of pixels out at the four-times gain the arrows used"
    )

    with pytest.raises(TypeError, match="flow"):
        pad_panel(depth, 1e-3, (160, 160), [], markers=markers, flow=np.zeros((3, 2)))  # type: ignore[call-arg]
