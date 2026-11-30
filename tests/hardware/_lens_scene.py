"""The values and helpers the lens files all state the same way: the tier's own grid, a lens at it, and a ray.

`tests/hardware/test_lens.py` and the files beside it each take one subject off the lens' tests, so the resolution
every case is measured at and the two helpers more than one of them reads live here rather than being restated.
"""

from __future__ import annotations

import math

import numpy as np

from hardware.sensors.lens import MODE_PERSPECTIVE, LensModel

WIDTH, HEIGHT = 480, 270


def _lens(mode: str = MODE_PERSPECTIVE, **overrides: object) -> LensModel:
    """Returns a lens of a mode at the tier's resolution, with the tier's own optics by default."""
    values: dict[str, object] = {
        "mode": mode,
        "focal_length": 1.6,
        "horizontal_aperture": 2.4,
        "width": WIDTH,
        "height": HEIGHT,
    }
    values.update(overrides)
    return LensModel(**values)  # type: ignore[arg-type]


def _direction(theta_deg: float, psi_deg: float = 0.0) -> np.ndarray:
    """Returns a unit ray direction [m] at an angle from the optical axis and a position angle about it."""
    theta, psi = math.radians(theta_deg), math.radians(psi_deg)
    return np.array([math.sin(theta) * math.cos(psi), math.sin(theta) * math.sin(psi), math.cos(theta)])
