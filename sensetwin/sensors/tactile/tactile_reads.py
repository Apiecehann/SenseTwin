"""The reads a study takes of a pad: a depth plane, a colour frame, the press, the dots and their flow.

Each is a thin hand-out over :class:`sensetwin.sensors.tactile.TactileSensor` — a cast or a gather already on the
device — so a caller names the picture it wants rather than the method that makes it, and each states what a read
of a pad costs. A sensor that states no network answers :func:`pad_colour` with ``None`` rather than a colour.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from sensetwin.sensors.tactile.tactile_constants import PAD_DEPTH_COLOUR, PAD_MARKER_COLOUR, PAD_MARKER_SPAN, PAD_PICTURE_SCALE_M
from sensetwin.sensors.tactile.vbts import PadState


def pad_depth(sensor: Any, env: int = 0) -> np.ndarray:
    """Returns one pad's depth plane [m], ``(height, width)`` float32 — the read that is the sensor's own output."""
    return sensor.depth(env)


def pad_rgb(sensor: Any, env: int = 0) -> np.ndarray:
    """Returns one pad's colour frame [-], ``(height, width, 3)`` uint8; see :meth:`TactileSensor.rgb`."""
    return sensor.rgb(env)


def pad_press(sensor: Any) -> torch.Tensor:
    """Returns the deepest indentation each environment's pad is carrying [m], ``(num_instances,)``.

    **The one read a controller can decide on**, and the reason it is not :func:`pad_depth`: a depth plane is a cast per
    pixel returned as a host array, while this is the same deformation read off the vertices the solve produced — one
    gather, one rotation and one maximum, all on the device a policy already reads. What it answers is the question a
    grip criterion asks, and a pad is the only thing that can answer it: the jaw a gel is glued to never touches the
    object, so the finger's own spring carries the *ramp* and nothing of the object (§14.5).

    The **sign** is the whole instrument, as it is for a finger's spring (``control.scripted.PickPlaceScriptedController``):
    the pad is glued to its frame and carried rigidly, so a coat vertex that has moved *into* the pad is a vertex
    something is pressing on. A pad in free space reads **0.0000 mm** with the arm at its fastest.

    The residual the glued vertices take off is the same one :func:`pad_flow` and the renderer's cast take off theirs: the
    gel is carried once per **sub-step** and read after that step's sub-steps, so the whole body stands one sub-step of
    its frame's travel behind the frame its own coordinates are stated in — a rigid offset of every vertex and a
    deformation of none. Nothing integrates the glued vertices, so *their* mean displacement is that transport; taken
    off, what is left is the elastomer's.

    Args:
        sensor: A tactile sensor.

    Returns:
        ``(num_instances,)`` float32 deepest press per environment [m], zero for a pad nothing is pressing.
    """
    return sensor.press()


def pad_colour(sensor: Any, env: int = 0) -> np.ndarray | None:
    """Returns one pad's colour frame [-], or ``None`` for a sensor that states no network.

    The one read that can answer *nothing*, and here the absence is a **value** rather than the refusal
    :meth:`TactileSensor.rgb` makes. A caller that draws a panel has to decide which of a sensor's two pictures to paint,
    and "this one reads its depth plane" is that decision's input rather than an error to catch — so the question is
    asked once, here, where the two files are already the tier's own fields (`docs/sensors_and_calibration.md`). A sensor that
    states one of the two without the other is refused where it is built, which is :meth:`TactileSensor.renderer`.
    """
    if str(getattr(sensor.cfg, "optical_backend", "") or "").strip():
        return sensor.rgb(env)
    if not sensor.cfg.mlp or not sensor.cfg.reference:
        return None
    return sensor.rgb(env)


def pad_markers(sensor: Any, env: int = 0) -> np.ndarray:
    """Returns one pad's markers as ``(n_markers, 2)`` pixel coordinates: ``(column, row)``, fractional [-].

    The **one part of a tactile picture that is not a depth plane**, and the part a reader recognises: Taccel's pad is
    fabricated with 64 dots on an 8 x 8 grid over +/-13.3 mm, and a vision-based sensor's image *is* those dots moving —
    which is also why the colour network's input is the coat's own slope rather than the dots themselves. A depth
    plane painted on its own is a surface with no features on it, and a reader cannot tell a soft imprint from a dead
    sensor.

    Marker positions are the physics' output like everything else: :meth:`sensetwin.sensors.vbts.VbtsRenderer.markers`
    interpolates each dot's triangle of the deformed coat, so a pressed pad's dots move with the gel. The projection into
    pixels is :meth:`sensetwin.sensors.pad.PadGrid.pixel_of`, which is the grid's own convention read backwards, and it is
    applied here rather than in a tool so that a *second* drawing of a pad cannot transpose the picture.

    A marker whose dot is off the grid is returned off it, not clipped: a grid whose field of view is narrower than the
    markers' own span is a grid that cannot show them, which is a statement about the grid and not about the marker.
    """
    state, _ = sensor.pad_state(env)
    return np.asarray(sensor.cfg.grid().pixel_of(sensor.renderer().markers(state)), dtype=np.float64)


def pad_flow(sensor: Any, env: int = 0) -> np.ndarray:
    """Returns one pad's markers' **motion** as ``(n_markers, 2)`` pixels: where each dot is, less where it was.

    The second half of the marker read, and the half that makes a *small* one legible. A marker on a gel moves in
    three dimensions and its picture is a projection of them
    (:meth:`sensetwin.sensors.pad.PadGrid.pixel_of`), so a press that shifts the gel by a fraction of a pixel — which is
    most of a working sensor's range — is a dot drawn where it already was. Taccel draws the flow beside the dot for
    exactly that reason (``draw_marker_on_rgb``), and ViTaForge's own read is the same pair (``marker_flow`` beside
    ``marker_motion``). **This tier reads it and does not draw it** (``tools/render_video.py``): what a real sensor's
    photograph shows is the dots alone, so the panel states this number in its caption rather than plotting it on the
    picture.

    **"Where it was" is the pad undeformed and transported by its own rigid motion at this instant**, and the second
    half of that is not a detail — it is the difference between a contact and the arm. A glued pad is *carried* by its
    frame once per **sub-step** and read after that step's sub-steps, so the gel stands one sub-step's travel behind
    the frame it is drawn in (§14.5): measured on this tier's cycle with the arm at **0.2775 m/s**, that lag is
    **0.0463 mm** sideways, which is **0.074 px** on the recording's own 64 px grid — larger than the whole press that
    follows, so it is the whole of what this read has to take off. So the transport is measured and removed, off
    the vertices that are *glued*: nothing integrates them, so in the pad's own frame they stand still except for that
    one sub-step's lag, and their mean is the pad's rigid motion and nothing of the elastomer's. It is Taccel's own
    subtraction (``gen_marker_flow`` takes the mean motion of its constrained vertices off the markers' ``x``/``y``),
    taken in all three axes here because this tier's projection is a camera's and reads ``z`` as well. **The lag is a
    tenth of what it was** — a carry written once per physics step moved the gel once for a step whose ten sub-steps each
    re-snapshot it (§14.7) — and measured after the subtraction this window reads at most **0.0031 mm**.

    Args:
        sensor: A tactile sensor.
        env: The environment index [-].

    Returns:
        ``(n_markers, 2)`` float64 ``(d column, d row)`` [px]; positive is right and down, the sign of the grid's own
        axes.
    """
    state, pad = sensor.pad_state(env)
    renderer = sensor.renderer()
    grid = sensor.cfg.grid()
    frame = np.asarray(state.pad_frame, dtype=np.float64)
    rest = np.asarray(pad.rig.rest_vertices(), dtype=np.float64)
    moved = (np.asarray(state.vertices, dtype=np.float64) - frame[:3, 3]) @ frame[:3, :3]
    transported = moved[pad.rig.fabrication.stick].mean(axis=0) - rest[pad.rig.fabrication.stick].mean(axis=0)
    deformed = grid.pixel_of(renderer.markers(state))
    undeformed = grid.pixel_of(renderer.markers(PadState.at_rest(pad.rig, frame)) + transported)
    return np.asarray(deformed - undeformed, dtype=np.float64)


def pad_marker_dots(
    width: int, height: int, markers: np.ndarray, span: float = PAD_MARKER_SPAN
) -> list[tuple[float, float, int]]:
    """Returns each marker's ``(x, y, radius)`` in the pixels of a ``width`` x ``height`` picture [px].

    A marker sits at a fractional pixel index and a pixel index names a pixel *centre*, so ``column + 0.5`` is where that
    centre's left edge starts — the convention a picture's own pixels are drawn in. The radius is the picture's own width
    over :data:`~sensetwin.sensors.tactile_constants.PAD_MARKER_SPAN`, which is Taccel's proportion.

    **A marker off the grid is not drawn** rather than clamped onto the edge, because a clamped dot is a dot the sensor
    did not see (:func:`pad_markers` returns one off the grid rather than clipped, and this is where that is honoured).

    Args:
        width: The picture's width [px].
        height: The picture's height [px].
        markers: ``(n_markers, 2)`` ``(column, row)`` in that picture's pixels [-], as :func:`pad_markers` returns them.
        span: How wide a dot is against the picture [-]; see :data:`PAD_MARKER_SPAN`.

    Returns:
        One ``(x, y, radius)`` per marker on the picture, in that order.
    """
    radius = max(1, round(int(width) / float(span)))
    dots: list[tuple[float, float, int]] = []
    for column, row in np.asarray(markers, dtype=np.float64).reshape(-1, 2):
        if 0.0 <= column <= int(width) - 1 and 0.0 <= row <= int(height) - 1:
            dots.append((float(column) + 0.5, float(row) + 0.5, radius))
    return dots


def pad_paint(picture: np.ndarray, scale: float, markers: np.ndarray | None = None) -> np.ndarray:
    """Returns a pad's picture as an rgb image [-], ``(height, width, 3)`` uint8, with its markers drawn on it.

    **The two pictures a sensor gives are two reads of one value and this is where either becomes a picture.** A **depth
    plane** [m] is painted on ``scale`` — deeper than it saturates, which is a *statement* rather than a shade — and the
    **colour frame** the network makes of that plane is already a photograph and is pasted as it comes. Which one it is
    is the array's own shape, because that is how the tier tells them apart everywhere
    (:meth:`sensetwin.sensors.vbts.VbtsRenderer.render` can only be built beside the reference picture it is a residual
    against).

    The pad's own **markers** are drawn where the sensor says they are (:func:`pad_marker_dots`), because a depth plane
    on its own is a surface with no features on it and a reader cannot tell a soft imprint from a dead sensor. A *panel*
    draws the same dots in the space it pastes the picture into instead, and for the same reason
    (``tools/render_video_pads.pad_panel``): a picture at the 64 px plane grid is too coarse for this proportion.

    Args:
        picture: ``(height, width)`` the depth plane [m], as :func:`pad_depth` returns it — or ``(height, width, 3)``
            uint8 the colour frame, as :func:`pad_rgb` returns it.
        scale: The indentation painted at full brightness [m]; deeper pixels are clipped to it. Read only for a plane.
        markers: ``(n_markers, 2)`` ``(column, row)`` in the picture's pixels [-], or ``None`` for a pad that carries
            none.

    Returns:
        The picture, ``(height, width, 3)`` uint8.

    Raises:
        ValueError: If the picture is neither a depth plane nor a three-channel colour frame.
    """
    values = np.asarray(picture)
    if values.ndim == 2:
        scaled = np.clip(values.astype(np.float64) / max(float(scale), 1e-12), 0.0, 1.0)
        pixels = np.asarray(scaled[..., None] * np.asarray(PAD_DEPTH_COLOUR), dtype=np.uint8)
    elif values.ndim == 3 and values.shape[2] == 3:
        pixels = np.array(values, dtype=np.uint8, copy=True)
    else:
        raise ValueError(
            f"a pad's picture is a (height, width) depth plane [m] or a (height, width, 3) colour frame, and this one "
            f"is {values.shape}"
        )
    if markers is not None and len(markers):
        rows, columns = np.ogrid[: pixels.shape[0], : pixels.shape[1]]
        for x, y, radius in pad_marker_dots(pixels.shape[1], pixels.shape[0], markers):
            inside = (columns + 0.5 - x) ** 2 + (rows + 0.5 - y) ** 2 <= float(radius) ** 2
            pixels[inside] = PAD_MARKER_COLOUR
    return pixels


def pad_picture(sensor: Any, env: int = 0, scale: float = PAD_PICTURE_SCALE_M) -> np.ndarray:
    """Returns one pad's own picture [-], ``(height, width, 3)`` uint8, with its markers drawn on it.

    **The whole of what a pad's view is**, and the read a run records: the colour frame when the sheet named the
    network, and the depth plane painted on ``scale`` when it did not (:func:`pad_paint`). It is the same picture a panel
    paints, so a recorded pad frame and a drawn one are one thing rather than two — and it comes from the pad's **own**
    renderer, so what a run's camera backend is has no bearing on whether a pad has a picture at all
    (``docs/sensors_and_calibration.md``).

    Args:
        sensor: A tactile sensor.
        env: The environment index [-].
        scale: The indentation painted at full brightness [m]; read only for a pad with no colour network.

    Returns:
        The picture, ``(height, width, 3)`` uint8, on the sensor's own grid.
    """
    colour = pad_colour(sensor, env)
    if colour is not None and str(getattr(sensor.cfg, "optical_backend", "") or "").strip().lower() == "taxim":
        # Calibrated Taxim optical output already renders the antialiased FEM-bound markers.
        return np.array(colour, dtype=np.uint8, copy=True)
    picture = pad_depth(sensor, env) if colour is None else colour
    return pad_paint(picture, scale, pad_markers(sensor, env))
