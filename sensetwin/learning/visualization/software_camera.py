"""The camera a software frame is drawn through: where it is, which way it looks, and the lens it looks through.

`visualization/software.py` is the painter itself -- the meshes, the shading, the depth sort and the sheet. What is here
is the record every one of those is drawn with, and it is a separate file because that record is a contract rather than a
part of the paint: `Camera` is what a caller builds and what a recorded frame is projected with, and it is the one piece
of the painter that states geometry. It reads nothing from the painter, so the dependency runs one way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sensetwin.sensors.vision.lens import LensModel


DEFAULT_FOCAL_PX: float = 620.0
"""The pinhole a :class:`Camera` with neither lens nor focal length gets [px]: 960x540 at about 63 degrees across."""


def _normalise(vector: np.ndarray) -> np.ndarray:
    """Returns a unit vector, or the input unchanged if it is degenerate.

    Args:
        vector: ``(3,)`` vector.

    Returns:
        The unit vector.
    """
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else vector


@dataclass(frozen=True, slots=True)
class Camera:
    """A camera: where it is, which way it looks, and the lens it looks through.

    Attributes:
        eye: World position [m].
        lookat: World point the camera aims at [m].
        up: World up hint [-]; the camera looks along ``+x`` in its own frame (ROS convention), matching the
            convention the rest of this framework uses for camera offsets.
        width: Image width [px].
        height: Image height [px].
        lens: The projection and its optics. ``None`` builds a perspective lens at :attr:`focal`, which is the
            shorthand for a pinhole; giving both is refused, because a camera projects through one lens.
        focal: Focal length in pixels [px] for the shorthand lens; ``None`` with no lens is a 620-px pinhole.
    """

    eye: tuple[float, float, float]
    lookat: tuple[float, float, float]
    width: int = 960
    height: int = 540
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    lens: LensModel | None = None
    focal: float | None = None

    def __post_init__(self) -> None:
        if self.lens is not None and self.focal is not None:
            raise ValueError(
                f"a camera projects through one lens and this one was given both a lens ({self.lens.mode}) and a focal "
                f"length of {self.focal} px; build the lens with `LensModel` (it carries the mode, the principal point "
                f"and the distortion), or give `focal` alone for a pinhole"
            )
        if self.lens is None:
            object.__setattr__(
                self,
                "lens",
                LensModel.from_focal_px(
                    DEFAULT_FOCAL_PX if self.focal is None else float(self.focal),
                    width=int(self.width),
                    height=int(self.height),
                ),
            )

    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns the camera's ``(x, y, z)`` world axes, where ``x`` is the view direction.

        Returns:
            Three ``(3,)`` unit vectors.
        """
        eye = np.array(self.eye, float)
        x_axis = _normalise(np.array(self.lookat, float) - eye)
        up = np.array(self.up, float)
        z_axis = up - np.dot(up, x_axis) * x_axis
        if float(np.linalg.norm(z_axis)) < 1e-9:  # looking straight along `up`: pick any perpendicular
            fallback = np.array([0.0, 1.0, 0.0]) if abs(x_axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
            z_axis = fallback - np.dot(fallback, x_axis) * x_axis
        z_axis = _normalise(z_axis)
        return x_axis, np.cross(z_axis, x_axis), z_axis

    def optical_points(self, points: np.ndarray) -> np.ndarray:
        """Returns world points in the lens' own frame, which is where a projection is defined.

        The lens projects in the optical frame — ``+x`` right, ``+y`` up, ``+z`` forward — and this camera's own axes
        are the ROS ones, ``+x`` forward with ``+y`` left and ``+z`` up. The conversion is here and nowhere else
        because a projection applied in the wrong frame is a mirrored image of the right scene: plausible, and wrong in
        a way only a known asymmetric point shows.

        Args:
            points: ``(n, 3)`` world points [m].

        Returns:
            The ``(n, 3)`` points in the optical frame [m].
        """
        x_axis, y_axis, z_axis = self.axes()
        relative = np.asarray(points, float) - np.array(self.eye, float)
        return np.stack([-(relative @ y_axis), relative @ z_axis, relative @ x_axis], axis=1)

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Projects world points to pixels through the lens.

        Args:
            points: ``(n, 3)`` world points [m].

        Returns:
            ``(pixels, depth, inside)`` as :meth:`~sensetwin.sensors.lens.LensModel.project` returns them: ``(n, 2)``
            pixel coordinates with ``v`` increasing *downwards*, ``(n,)`` depths [m] and ``(n,)`` whether the lens has a
            pixel for the point at all. Points behind a pinhole have a non-positive depth and are outside it.
        """
        return self.lens.project(self.optical_points(points))
