"""The lens flags two tools share: how a projection is asked for on a command line.

`tools/render_video.py` draws a panel through a lens and `tools/video_from_recording.py` views recorded frames through
one, and both have to accept the *same* flags with the same meanings — a projection named by the tier's own mode, a
field of view solved for its focal length, pixels per metre for the one mode that has no angle, and the two distortion
models. Writing that vocabulary twice would be two chances for the two tools to disagree about what
``--distortion -0.28,0.07`` means, which is the kind of disagreement that only shows up in a picture.

Nothing here decides what a lens may be. Every refusal comes from :class:`~hardware.sensors.lens.LensModel` and
:class:`~hardware.sensors.lens.Distortion` — a Kannala-Brandt polynomial on a pinhole, a Brown-Conrady radial model on
a panorama, a field of view wider than a map can represent — so the command line has no rules of its own and a new rule
in the lens is a new rule in every tool at once.
"""

from __future__ import annotations

import argparse
from dataclasses import replace

from sensetwin.sensors.vision.lens import MODE_ORTHOGRAPHIC, Distortion, LensModel

__all__ = ["add_lens_arguments", "coefficients", "lens_from_options"]


def add_lens_arguments(parser: argparse.ArgumentParser) -> None:
    """Adds the projection flags to a parser.

    Args:
        parser: The parser to extend.
    """
    parser.add_argument(
        "--projection",
        default=None,
        help="project through this mode instead of the one the camera or the recording declares, one of "
        "`hardware.sensors.lens.PROJECTION_MODES` (perspective, fisheye_equidistant, fisheye_equisolid, "
        "fisheye_stereographic, fisheye_orthographic, panoramic, cylindrical, orthographic)",
    )
    parser.add_argument(
        "--fov",
        type=float,
        default=None,
        help="state the projection by its horizontal field of view [deg] instead of by a focal length, which is solved "
        "for (see `LensModel.from_fov`). Without --projection the declared mode is kept, so a pinhole is re-framed "
        "rather than turned into a fisheye",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="pixels per metre, for an orthographic projection, which is that mode's own unit: a parallel projection "
        "maps lateral metres onto pixels and has no field of view to state",
    )
    parser.add_argument(
        "--distortion",
        default=None,
        help="Brown-Conrady radial coefficients k1,k2[,k3] on the image plane, e.g. '-0.28,0.07'; the dimensionless "
        "coefficients a calibration reports, applied to the ideal point as OpenCV's `projectPoints` does",
    )
    parser.add_argument(
        "--tangential", default=None, help="Brown-Conrady tangential coefficients p1,p2, e.g. '0.001,-0.002'"
    )
    parser.add_argument(
        "--polynomial",
        default=None,
        help="Kannala-Brandt angular coefficients k1,k2[,k3,k4], for a fisheye mode only: r = f theta (1 + k1 theta^2 "
        "+ ...). Refused beside --distortion, because a lens has one radial model",
    )


def coefficients(text: str | None, name: str, most: int) -> tuple[float, ...]:
    """Returns a comma-separated coefficient list from a command line, or ``()`` when none was given.

    Args:
        text: The flag's value, e.g. ``"-0.28,0.07"``.
        name: What the coefficients are called, for the error message.
        most: The most the model takes [-].

    Returns:
        The coefficients, in the order given.

    Raises:
        ValueError: If a value is not a number, or there are more coefficients than the model takes.
    """
    if text is None:
        return ()
    parts = [part for part in text.replace(" ", "").split(",") if part]
    try:
        values = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f"--{name} takes numbers separated by commas and was given {text!r}") from exc
    if len(values) > most:
        raise ValueError(f"--{name} takes at most {most} coefficients and was given {len(values)}: {text!r}")
    return values


def lens_from_options(
    base: LensModel,
    *,
    width: int,
    height: int,
    projection: str | None = None,
    fov: float | None = None,
    scale: float | None = None,
    distortion: str | None = None,
    tangential: str | None = None,
    polynomial: str | None = None,
) -> LensModel:
    """Returns the lens the flags describe, starting from one a camera or a recording already has.

    Args:
        base: The lens to start from — the mount's own for a drawn panel, the recording's for a recorded frame.
        width: Output width [px].
        height: Output height [px].
        projection: Projection mode to use instead of ``base``'s, or ``None`` to keep it.
        fov: Horizontal field of view [deg] to state the lens by, or ``None`` to keep ``base``'s optics.
        scale: Pixels per metre, for :data:`~hardware.sensors.lens.MODE_ORTHOGRAPHIC`, or ``None``.
        distortion: Brown-Conrady radial coefficients ``k1,k2[,k3]``, or ``None`` for none.
        tangential: Brown-Conrady tangential coefficients ``p1,p2``, or ``None`` for none.
        polynomial: Kannala-Brandt coefficients ``k1..k4``, or ``None`` for none.

    Returns:
        The lens the flags describe, at ``width`` x ``height``.

    Raises:
        ValueError: If a field of view and a scale are both given, a scale is given for a mode that has a field of view,
            or any of the lens' own rules is broken.
    """
    if fov is not None and scale is not None:
        raise ValueError(
            "--fov and --scale are the same choice in two units and only one can be given: an angle for the modes that "
            "project a direction, pixels per metre for the orthographic one"
        )
    radial = coefficients(distortion, "distortion", 3)
    tangential_pair = coefficients(tangential, "tangential", 2)
    polynomial_coefficients = coefficients(polynomial, "polynomial", 4)
    model = Distortion(
        radial=(radial + (0.0, 0.0, 0.0))[:3],
        tangential=(tangential_pair + (0.0, 0.0))[:2],
        polynomial=polynomial_coefficients,
    )
    mode = base.mode if projection is None else projection
    if scale is not None:
        if mode != MODE_ORTHOGRAPHIC:
            raise ValueError(
                f"--scale is pixels per metre, which is the orthographic mode's own unit, and this lens is {mode!r}: "
                f"a mode that projects a direction is stated by its field of view, which is --fov"
            )
        return LensModel.from_focal_px(
            float(scale), width=int(width), height=int(height), mode=mode, distortion=model
        )
    if fov is not None:
        return LensModel.from_fov(mode, fov, width=int(width), height=int(height), distortion=model)
    # The resolution last: it is the panel size, and a principal point moves with the grid it is stated on.
    return replace(base, mode=mode, distortion=model).at_resolution(int(width), int(height))
