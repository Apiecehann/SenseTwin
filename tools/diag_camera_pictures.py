"""The pictures and the printed report: the depth ramp, the videos, and the numbers read back.

A depth plane is a value per pixel that a codec destroys, so what a person checks is a picture of it, on the range the
view measured; the same half keeps the printed measurement, since a picture is read beside its numbers. The face
(`tools.diag_camera`) keeps the parser, ``main`` and the stages of a run.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def depth_range(planes: Sequence[np.ndarray]) -> tuple[float, float] | None:
    """Returns the closest and farthest depth a view measured over a sweep [m], or ``None`` for no hit at all.

    The scale a depth picture is drawn on, and it is the view's own rather than a constant: a wrist camera 70-300 mm
    from what it looks at and a scene camera 2 m away cannot share one, and a fixed range would flatten one of them to a
    single tone. A plane is in metres with 0.0 for a ray that hit nothing (:mod:`hardware.sensors.camera`), and those
    pixels are not part of the range -- a miss is not a distance of zero.

    Args:
        planes: The depth planes the sweep read, ``(h, w)`` float32 [m] each.

    Returns:
        ``(near_m, far_m)``, or ``None`` when nothing was hit.
    """
    hits = [values for plane in planes for values in (plane[plane > 0.0],) if values.size]
    if not hits:
        return None
    stacked = np.concatenate(hits)
    return float(stacked.min()), float(stacked.max())


def depth_picture(depth: np.ndarray, *, near_m: float, far_m: float) -> np.ndarray:
    """Returns a depth plane as a grey picture: the near end white, the far end black, and no hit black.

    A picture of a depth plane and not the plane: the value per pixel is what a dataset wants and what a codec destroys
    (`docs/11-recording` section 4), so this is what a *person* checks -- that the object is nearer than the table, that
    a ray that misses reads as nothing, and that a lens with no ray for a pixel leaves it black there too. The scale is
    the caller's own measured range and is printed beside the file, because a picture whose scale is unknown says
    nothing. Grey rather than a colour map: a ramp this stack's dependencies happen to carry is not a contract, and
    near and far is the one thing the picture has to say.

    Args:
        depth: ``(h, w)`` depth in metres [m], 0.0 where no ray hit.
        near_m: The depth drawn white [m].
        far_m: The depth drawn black [m].

    Returns:
        The ``(h, w, 3)`` uint8 grey frame.
    """
    span = max(float(far_m) - float(near_m), 1e-9)
    hit = np.asarray(depth) > 0.0
    scaled = np.zeros(np.shape(depth), dtype=float)
    scaled[hit] = np.clip(1.0 - (np.asarray(depth, dtype=float)[hit] - float(near_m)) / span, 0.0, 1.0)
    grey = np.round(255.0 * scaled).astype(np.uint8)
    return np.repeat(grey[:, :, None], 3, axis=2)


def _changing(images: list[np.ndarray]) -> dict[str, float]:
    """Returns how much consecutive frames differ, which is what separates a live render from a cached one."""
    if len(images) < 2:
        return {"frames": float(len(images)), "mean_abs": 0.0, "changed_share": 0.0}
    diffs = [
        np.abs(images[index].astype(np.int32) - images[index - 1].astype(np.int32)) for index in range(1, len(images))
    ]
    changed = [float((diff.max(axis=-1) > 0).mean()) for diff in diffs]
    return {
        "frames": float(len(images)),
        "mean_abs": float(np.mean([diff.mean() for diff in diffs])),
        "changed_share": float(np.mean(changed)),
    }


def _by_phase(trace: list[tuple[int, str, float, tuple[int, int, int]]]) -> dict[str, dict[str, Any]]:
    """Returns the centre ray's distance and colour per scripted phase.

    The colour is a *median* over the phase rather than the first frame's: a phase can begin with the ray still on the
    table and end on the object, and the median is the one frame that describes what the phase is mostly looking at.

    Args:
        trace: One ``(step, phase, depth, rgb)`` per rendered frame.

    Returns:
        Phase name to its range, its sample count and its median centre colour.
    """
    depths: dict[str, list[float]] = {}
    colours: dict[str, list[tuple[int, int, int]]] = {}
    for _, phase, depth, rgb in trace:
        depths.setdefault(phase, []).append(depth)
        colours.setdefault(phase, []).append(rgb)
    return {
        phase: {
            "min_m": min(values),
            "max_m": max(values),
            "first_m": values[0],
            "samples": float(len(values)),
            "centre_rgb_median": [
                int(np.median([colour[channel] for colour in colours[phase]])) for channel in range(3)
            ],
        }
        for phase, values in depths.items()
    }


def _report(summary: dict[str, Any], views: tuple[str, ...]) -> None:
    """Prints the measurement."""
    for name in views:
        entry = summary["views"][name]
        rest = summary["at_rest"][name]
        print(f"\n--- {name} ---  ({entry['bind']}, {entry['width']}x{entry['height']}, {entry['data_types']})")
        print(f"  pose error      {rest['position_error_mm']:.3f} mm, {rest['orientation_error_mrad']:.3f} mrad at rest"
              f"; {summary['tracking_error_max_mm'][name]:.3f} mm worst while moving")
        print(f"  background      {entry['background_share']:.4f} exact-clear share")
        print(f"  distinct        {entry['distinct_colours']} colours, hit share {entry['hit_share']:.4f}")
        if entry["depth_min_m"] is not None:
            print(f"  depth           {entry['depth_min_m']:.4f} - {entry['depth_max_m']:.4f} m, "
                  f"centre {entry['centre_depth_m']:.4f} m")
        print(f"  centre pixel    rgb {entry['centre_pixel_rgb'][0]},{entry['centre_pixel_rgb'][1]},"
              f"{entry['centre_pixel_rgb'][2]}")
        changing = summary["changing_frames"][name]
        print(f"  frames          {int(changing['frames'])} rendered, consecutive change "
              f"{changing['changed_share']:.4f} of pixels, mean |diff| {changing['mean_abs']:.2f}")
        phases = summary["centre_depth_by_phase"][name]
        if len(phases) > 1:
            print("  centre depth by phase (and what the centre ray landed on):")
            for phase, values in phases.items():
                red, green, blue = values["centre_rgb_median"]
                print(f"    {phase:12s} {values['min_m']:.5f} - {values['max_m']:.5f} m "
                      f"({int(values['samples'])} frames)  rgb {red:3d},{green:3d},{blue:3d}")
    print(f"\n[camera] {summary['steps']} control steps in {summary['seconds']:.1f} s"
          f" ({summary['render_ms_per_frame']:.1f} ms of rendering per frame)")
    print(f"[camera] cost: {summary['step_with_read_ms']:.2f} ms per step when a frame is read"
          + (
              f", {summary['cost']['step_without_read_ms']:.2f} ms with the cameras declared and unread"
              if summary["cost"]
              else ""
          ))


def _videos(path: Path, frames: dict[str, list[np.ndarray]], fps: int) -> None:
    """Writes one video per view, with the writer's resampling disabled."""
    import imageio.v2 as imageio

    for name, images in frames.items():
        if not images:
            continue
        out = path / f"{name}.mp4"
        imageio.mimsave(out, [np.asarray(image) for image in images], fps=fps, macro_block_size=1)
        print(f"[camera] wrote {out} ({len(images)} frames, {out.stat().st_size / 1e6:.2f} MB)")


def _depth_videos(
    path: Path, depths: dict[str, list[np.ndarray]], ranges: dict[str, tuple[float, float] | None], fps: int
) -> None:
    """Writes one depth picture per view, on the range that view measured.

    The file is named beside the colour one rather than over it — ``wrist.mp4`` and ``wrist-depth.mp4`` — because the
    two are the same sweep seen two ways, and the range each was drawn on is printed with it. A view that hit nothing
    has no picture to draw and says so instead of writing a black one.
    """
    import imageio.v2 as imageio

    for name, planes in depths.items():
        span = ranges.get(name)
        if not planes:
            continue
        if span is None:
            print(f"[camera] {name}: no ray hit anything, so there is no depth to draw")
            continue
        near, far = span
        out = path / f"{name}-depth.mp4"
        imageio.mimsave(
            out,
            [depth_picture(plane, near_m=near, far_m=far) for plane in planes],
            fps=fps,
            macro_block_size=1,
        )
        print(
            f"[camera] wrote {out} ({len(planes)} frames, {near:.4f}-{far:.4f} m, near is white and no hit is black)"
        )
