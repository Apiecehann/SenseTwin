"""The benchmark render statement: dataset grid and observer quality.

One object states the two grids a Bench run can build. The collector reads the
dataset grid; the preview reads the presentation grid. Neither channel rewrites
a camera after the environment exists, so this is the one place a resolution or
an observer sample count is decided.

The observer statement describes a RenderProduct the preview authors on the
existing OVRTX renderer. It is not a second renderer, and it is not a policy
observation: the dataset grid is what enters HDF5 and the policy surface.
"""

from __future__ import annotations

import math
import os
from typing import Any

from sensetwin.sim.backends import configclass

__all__ = [
    "RENDER_MODES",
    "BenchmarkRenderCfg",
    "render_metadata",
]

RENDER_MODES: tuple[str, ...] = ("PathTracing", "RealTimePathTracing")
"""The observer render modes the OVRTX product may state [-].

``PathTracing`` is the default because it is the mode whose sample count the
observer statement can name. ``RealTimePathTracing`` remains available for a
diagnostic comparison; it does not use ``spp`` the same way.
"""


@configclass
class BenchmarkRenderCfg:
    """The dataset grid and the observer grid, stated once per Bench env.

    Attributes:
        dataset_width: Width of the dataset/observation camera images [px].
        dataset_height: Height of the dataset/observation camera images [px].
        presentation_width: Width of the observer montage camera tiles [px].
        presentation_height: Height of the observer montage camera tiles [px].
        render_mode: Observer RenderProduct's render mode.
        spp: Observer samples per pixel.
        samples_per_iteration: Samples one observer render step may consume.
        denoise: Whether the observer product enables the denoiser.
        reset_per_frame: Whether the observer step clears temporal history.
    """

    dataset_width: int = 320
    dataset_height: int = 240
    presentation_width: int = 640
    presentation_height: int = 480
    render_mode: str = "PathTracing"
    spp: int = 4
    samples_per_iteration: int = 4
    denoise: bool = True
    reset_per_frame: bool = True

    def __post_init__(self) -> None:
        """Checks the grids and the observer sample statement.

        Raises:
            ValueError: If a resolution is not a positive whole number, a
                presentation dimension is odd (H.264 needs even output), the
                sample count is not positive, or the render mode is unknown.
        """
        _positive("dataset_width", self.dataset_width)
        _positive("dataset_height", self.dataset_height)
        _positive("presentation_width", self.presentation_width, even=True)
        _positive("presentation_height", self.presentation_height, even=True)
        _positive("spp", self.spp)
        _positive("samples_per_iteration", self.samples_per_iteration)
        if self.render_mode not in RENDER_MODES:
            raise ValueError(
                f"render_mode is {self.render_mode!r}; this tier knows "
                f"{', '.join(RENDER_MODES)}"
            )

    def steps_per_frame(self) -> int:
        """Returns how many native observer steps one frame needs [-].

        The product states ``spp`` and ``samples_per_iteration``; a step can
        consume at most the iteration count, so a larger sample count is reached
        by stepping the same product more than once.
        """
        return max(1, -(-int(self.spp) // int(self.samples_per_iteration)))

    def observer_resolution(self) -> tuple[int, int]:
        """Returns the observer product resolution as ``(width, height)``."""
        return int(self.presentation_width), int(self.presentation_height)


def _positive(name: str, value: Any, *, even: bool = False) -> None:
    """Refuses a resolution or count that is not a positive whole number.

    Args:
        name: The field name, so the message says which statement is wrong.
        value: The stated value.
        even: Whether the value must also be even.

    Raises:
        ValueError: If the value is not a positive integer, or is odd when
            ``even`` is set.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} is a positive whole number; got {value!r}")
    if even and value % 2:
        raise ValueError(
            f"{name} is {value}, and H.264 output needs an even pixel count"
        )


def studio_exposure_ev() -> float:
    """Fixed gain for the studio lights in stops, before per-episode jitter."""
    ev = float(os.environ.get("SENSETWIN_STUDIO_EXPOSURE_EV", "0"))
    if not math.isfinite(ev):
        raise ValueError("SENSETWIN_STUDIO_EXPOSURE_EV must be finite")
    return ev


def render_metadata(
    cfg: Any,
    *,
    tactile_type: str | None = None,
) -> dict[str, Any]:
    """Returns the render block a dataset or preview records beside its frames.

    The block is metadata, not a second configuration: it echoes the statement
    the environment was built from, so a reader can tell which grid and which
    observer quality produced the images. It reads the built sensor block rather
    than any renderer instance.

    Args:
        cfg: The built environment configuration.
        tactile_type: The optical tactile hardware the run carries, or ``None``
            when the caller does not know it.

    Returns:
        A JSON-able mapping with ``dataset``, ``presentation`` and ``tactile``
        entries. Dataset camera entries are empty when no camera was built.
    """
    render = getattr(cfg, "benchmark_render", None)
    sensors = getattr(cfg, "sensors", None)
    dataset: dict[str, Any] = {
        "width": int(getattr(render, "dataset_width", 0)),
        "height": int(getattr(render, "dataset_height", 0)),
        "cameras": _camera_metadata(sensors),
    }
    if ev := studio_exposure_ev():
        dataset["studio_exposure_ev"] = ev
    if any(cam["renderer"] == "ovrtx" for cam in dataset["cameras"].values()):
        from sensetwin.sim.backends.ovrtx_antialiasing import camera_path_tracing_spp

        if spp := camera_path_tracing_spp():
            dataset.update(render_mode="PathTracing", spp=spp, samples_per_iteration=spp,
                           denoise=True, temporal_accumulation=False)
    presentation = {
        "width": int(getattr(render, "presentation_width", 0)),
        "height": int(getattr(render, "presentation_height", 0)),
        "render_mode": str(getattr(render, "render_mode", "")),
        "spp": int(getattr(render, "spp", 0)),
        "samples_per_iteration": int(
            getattr(render, "samples_per_iteration", 0)
        ),
        "denoise": bool(getattr(render, "denoise", False)),
    }
    return {
        "dataset": dataset,
        "presentation": presentation,
        "tactile": _tactile_metadata(cfg, tactile_type),
    }


def _camera_metadata(sensors: Any) -> dict[str, dict[str, Any]]:
    """Returns each dataset camera's grid and backend, keyed by view name."""
    if sensors is None:
        return {}
    try:
        mounts = {mount.name: mount for mount in sensors.resolved_mounts()}
    except (AttributeError, TypeError, ValueError):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for view in getattr(sensors, "views", ()) or ():
        mount = mounts.get(view)
        if mount is None:
            continue
        result[view] = {
            "width": int(mount.width),
            "height": int(mount.height),
            "renderer": _backend_name(sensors, view),
        }
    return result


def _backend_name(sensors: Any, view: str) -> str:
    """Returns the backend a view renders with, or an empty string."""
    try:
        return str(sensors.backend_of(view).name)
    except (AttributeError, KeyError, ValueError):
        return ""


def _tactile_metadata(cfg: Any, tactile_type: str | None) -> dict[str, Any]:
    """Returns the tactile hardware and grid a run carries."""
    enabled = getattr(cfg, "benchmark_tactile_enabled", None)
    resolution = getattr(cfg, "benchmark_tactile_res", 0)
    size = list(resolution) if isinstance(resolution, tuple) else [resolution, resolution]
    return {
        "type": None if tactile_type is None else str(tactile_type),
        "enabled": enabled,
        "resolution": size if resolution else [],
    }
