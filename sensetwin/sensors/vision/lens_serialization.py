"""How a lens is written down: its dictionary, its one-line description, and its two numbers as a pair.

A recording states the lens its frames were drawn with
(:meth:`~sensetwin.sensors.lens_model.LensModel.to_dict`), a caption states what the lens *is*
(:meth:`~sensetwin.sensors.lens_model.LensModel.describe`), and a caller comparing two lenses wants the two numbers in
the order a USD camera states them. None of the three decides anything about the optics, which is why they are beside
:class:`~sensetwin.sensors.lens_model.LensModel` rather than in it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from sensetwin.sensors.vision.lens_distortion import Distortion
from sensetwin.sensors.vision.lens_modes import MODE_ORTHOGRAPHIC


class _LensSerialization:
    __slots__ = ()

    # ---- serialization -----------------------------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Returns this lens as JSON-serializable data."""
        return {
            "mode": self.mode,
            "focal_length": float(self.focal_length),
            "horizontal_aperture": float(self.horizontal_aperture),
            "width": int(self.width),
            "height": int(self.height),
            "principal_point": None if self.principal_point is None else [float(v) for v in self.principal_point],
            "distortion": self.distortion.to_dict(),
            "angular_limit_deg": None if self.angular_limit_deg is None else float(self.angular_limit_deg),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LensModel:
        """Rebuilds a lens from :meth:`to_dict` output."""
        principal = data.get("principal_point")
        return cls(
            mode=str(data["mode"]),
            focal_length=float(data["focal_length"]),
            horizontal_aperture=float(data["horizontal_aperture"]),
            width=int(data["width"]),
            height=int(data["height"]),
            principal_point=None if principal is None else (float(principal[0]), float(principal[1])),
            distortion=Distortion.from_dict(data.get("distortion", {})),
            angular_limit_deg=(
                None if data.get("angular_limit_deg") is None else float(data["angular_limit_deg"])
            ),
        )

    def describe(self) -> str:
        """Returns a one-line description of the lens, for a log or a caption.

        The line states what the lens *is* rather than how it is stored: the mode, the field of view along the three
        axes, and the lens' two numbers. It is what a caption carries, because "which camera drew this" is a question
        about the projection and not about the coefficients.

        Returns:
            The description, ASCII, with the mode's own name in it.
        """
        shape = f"{self.width}x{self.height}"
        if self.mode == MODE_ORTHOGRAPHIC:
            across, down = self.orthographic_extent_m
            return (
                f"{self.mode} {shape} at {self.focal_px:.1f} px/m, covering {across:.3f} x {down:.3f} m"
                + ("" if self.is_ideal else ", distorted")
            )
        return (
            f"{self.mode} {shape} f={self.focal_px:.1f} px, fov {self.horizontal_fov_deg:.2f} x "
            f"{self.vertical_fov_deg:.2f} x {self.diagonal_fov_deg:.2f} deg"
            + ("" if self.is_ideal else ", distorted")
        )

    def as_sequence(self) -> Sequence[float]:
        """Returns the two lens numbers in the order a USD camera states them [m, m], for a caller comparing lenses."""
        return (float(self.focal_length), float(self.horizontal_aperture))
