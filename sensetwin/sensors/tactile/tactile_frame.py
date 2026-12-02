"""One tactile image, plus simulation-only values derived from the same snapshot."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True, slots=True)
class TactileFrame:
    """The image boundary shared by simulation and real hardware."""

    rgb: np.ndarray

    def __post_init__(self) -> None:
        image = np.asarray(self.rgb)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                f"a tactile frame's rgb is (height, width, 3); got {image.shape}"
            )
        if image.dtype != np.dtype(np.uint8):
            raise ValueError(
                f"a tactile frame's rgb is uint8; got {image.dtype}"
            )


@dataclass(frozen=True, slots=True)
class TactileDiagnostics:
    """Simulation values produced by the same read as a :class:`TactileFrame`."""

    depth_m: np.ndarray
    marker_flow_mm: np.ndarray
    metrics: Mapping[str, float]
    native_depth_m: np.ndarray | None = None
    native_rgb: np.ndarray | None = None

    def __post_init__(self) -> None:
        depth = np.asarray(self.depth_m)
        flow = np.asarray(self.marker_flow_mm)
        if depth.ndim != 2:
            raise ValueError(
                f"tactile diagnostic depth is (height, width); got {depth.shape}"
            )
        if flow.size and (flow.ndim < 2 or flow.shape[-1] != 2):
            raise ValueError(
                "tactile diagnostic marker flow ends in an (x, y) pair; "
                f"got {flow.shape}"
            )
        if self.native_depth_m is not None:
            native_depth = np.asarray(self.native_depth_m)
            if native_depth.ndim != 2:
                raise ValueError(
                    "tactile native diagnostic depth is (height, width); "
                    f"got {native_depth.shape}"
                )
        if self.native_rgb is not None:
            native_rgb = np.asarray(self.native_rgb)
            if native_rgb.ndim != 3 or native_rgb.shape[2] != 3:
                raise ValueError(
                    "tactile native diagnostic rgb is (height, width, 3); "
                    f"got {native_rgb.shape}"
                )


@dataclass(frozen=True, slots=True)
class SimTactileRead:
    """The image and diagnostics from one simulation sensor read."""

    frame: TactileFrame
    diagnostics: TactileDiagnostics
