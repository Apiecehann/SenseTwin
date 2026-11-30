"""Visualization utilities for optical tactile sensors (XenseWS & GelSight Mini).

Provides perceptual Turbo depth colormapping, dual-finger 4-panel tactile dashboards,
and 3D FEM marker flow quiver overlays shared across `tools/osl_run.py`, `audio_sensor.py`,
and diagnostic verification scripts.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

__all__ = [
    "draw_marker_flow_overlay",
    "render_gelsight_panel",
    "turbo_depth_rgb",
]


def turbo_depth_rgb(x: np.ndarray) -> np.ndarray:
    """Map normalized `[0, 1]` tactile indentation to a clean perceptual Turbo colormap `(H, W, 3)` uint8."""
    x = np.clip(x, 0.0, 1.0)
    stops = np.array(
        [
            [48, 18, 59],
            [70, 107, 227],
            [40, 188, 235],
            [50, 242, 152],
            [164, 252, 60],
            [238, 207, 58],
            [251, 126, 33],
            [208, 47, 5],
            [122, 4, 3],
        ],
        dtype=np.float32,
    )
    t = x * (len(stops) - 1)
    i0 = np.floor(t).astype(np.int32)
    i1 = np.minimum(i0 + 1, len(stops) - 1)
    f = (t - i0)[..., None]
    rgb = stops[i0] * (1.0 - f) + stops[i1] * f
    return np.clip(rgb, 0, 255).astype(np.uint8)


def draw_marker_flow_overlay(
    rgb: np.ndarray,
    flow_mm: np.ndarray,
    *,
    pad_w_mm: float = 16.164,
    pad_h_mm: float = 28.287,
    arrow_gain: float = 8.0,
    min_mag_mm: float = 0.015,
    tile_w: int | None = None,
    tile_h: int | None = None,
) -> np.ndarray:
    """Overlay magnified FEM marker displacement vectors onto a tactile RGB image."""
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    if tile_w is not None and tile_h is not None:
        im = im.resize((int(tile_w), int(tile_h)), Image.BILINEAR)
    w, h = im.size
    draw = ImageDraw.Draw(im)
    fl = np.asarray(flow_mm, dtype=np.float32)
    if fl.ndim != 3 or fl.shape[-1] != 2:
        return np.asarray(im)
    rows, cols = fl.shape[:2]
    margin_y = 0.055 if rows >= 14 else 0.11
    margin_x = 0.075 if cols >= 10 else 0.09
    ys = np.linspace(margin_y * h, (1.0 - margin_y) * h, rows)
    xs = np.linspace(margin_x * w, (1.0 - margin_x) * w, cols)
    px_per_mm_x = float(w) / max(float(pad_w_mm), 1e-3)
    px_per_mm_y = float(h) / max(float(pad_h_mm), 1e-3)
    for r in range(rows):
        for c in range(cols):
            du = float(fl[r, c, 0])
            dv = float(fl[r, c, 1])
            mag = math.hypot(du, dv)
            if mag < min_mag_mm:
                continue
            x0, y0 = float(xs[c]), float(ys[r])
            dx = du * px_per_mm_x * arrow_gain
            dy = dv * px_per_mm_y * arrow_gain
            x1, y1 = x0 + dx, y0 + dy
            # Color ramp: cyan (gentle) -> yellow -> bright orange-red (strong shear)
            t = min(1.0, mag / 0.35)
            col = (int(40 + 215 * t), int(235 - 120 * t), int(255 - 225 * t))
            draw.line((x0, y0, x1, y1), fill=col, width=2)
            # Arrowhead
            alen = math.hypot(dx, dy)
            if alen > 2.0:
                ux, uy = dx / alen, dy / alen
                hl = min(4.5, 0.45 * alen)
                hw = 0.55 * hl
                p1 = (x1 - hl * ux + hw * uy, y1 - hl * uy - hw * ux)
                p2 = (x1 - hl * ux - hw * uy, y1 - hl * uy + hw * ux)
                draw.polygon([(x1, y1), p1, p2], fill=col)
    return np.asarray(im)


def render_gelsight_panel(
    left_rgb: np.ndarray,
    left_depth: np.ndarray,
    right_rgb: np.ndarray,
    right_depth: np.ndarray,
    *,
    left_stats: dict[str, float] | None = None,
    right_stats: dict[str, float] | None = None,
    left_area_mm2: float | None = None,
    right_area_mm2: float | None = None,
    force_n: float | None = None,
    sensor_label: str = "GelSight",
    depth_max_mm: float | None = None,
    out_path: str | Path | None = None,
    tile_w: int = 240,
    tile_h: int = 180,
) -> np.ndarray:
    ls = dict(left_stats or {})
    rs = dict(right_stats or {})
    ld = np.asarray(left_depth, dtype=np.float32)
    rd = np.asarray(right_depth, dtype=np.float32)
    ld_mm = ld * 1000.0 if float(max(ld.max(), rd.max())) <= 0.05 else ld
    rd_mm = rd * 1000.0 if float(max(ld.max(), rd.max())) <= 0.05 else rd

    l_area = float(left_area_mm2) if left_area_mm2 is not None else float(ls.get("area_mm2", 0.0))
    r_area = float(right_area_mm2) if right_area_mm2 is not None else float(rs.get("area_mm2", 0.0))
    f_val = float(force_n) if force_n is not None else float(rs.get("force_n", ls.get("force_n", 0.0)))

    hdr = 28
    gap = 6
    canvas = Image.new("RGB", (tile_w * 4 + gap * 3, tile_h + hdr), (12, 16, 24))
    draw = ImageDraw.Draw(canvas)

    if depth_max_mm is not None and float(depth_max_mm) > 0.0:
        d_scale = float(depth_max_mm)
    else:
        peak_both = max(float(ld_mm.max()), float(rd_mm.max()))
        if "xense" in str(sensor_label).lower():
            d_scale = 0.6 if peak_both <= 0.6 else min(1.8, math.ceil(peak_both * 5.0) / 5.0)
        else:
            d_scale = 1.6

    l_dep = turbo_depth_rgb(ld_mm / d_scale)
    r_dep = turbo_depth_rgb(rd_mm / d_scale)
    tiles = [
        (left_rgb, f"Left {sensor_label} ({ls.get('peak_mm', float(ld_mm.max())):.2f}mm)", (240, 150, 195)),
        (l_dep, f"Left Depth ({l_area:.0f}mm2 | /{d_scale:.1f}mm)", (115, 200, 255)),
        (right_rgb, f"Right {sensor_label} ({rs.get('peak_mm', float(rd_mm.max())):.2f}mm)", (240, 150, 195)),
        (r_dep, f"Right Depth ({r_area:.0f}mm2 | {f_val:.1f}N)", (115, 200, 255)),
    ]
    for idx, (arr, label, col) in enumerate(tiles):
        x0 = idx * (tile_w + gap)
        draw.text((x0 + 8, 7), label, fill=col)
        im = Image.fromarray(arr).resize((tile_w, tile_h), Image.BILINEAR)
        canvas.paste(im, (x0, hdr))
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_p)
    return np.asarray(canvas)
