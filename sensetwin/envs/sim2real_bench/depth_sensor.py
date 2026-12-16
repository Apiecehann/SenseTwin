"""Metric camera geometry, ray casting and depth-to-point-cloud conversion."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .sensor_geometry import _cast_newton_rays, _turbo_colormap


class MetricDepthPointCloudSensor:
    """Co-located metric RGB-D depth & colored world-space 3D point-cloud sensor matching camera_scene optics."""

    def __init__(
        self,
        eye: tuple[float, float, float],
        lookat: tuple[float, float, float],
        fov_deg: float,
        width: int = 240,
        height: int = 180,
        device: str = "cuda:0",
        up: tuple[float, float, float] = (0.0, 0.0, 1.0),
    ):
        self.eye = np.asarray(eye, dtype=np.float64)
        self.lookat = np.asarray(lookat, dtype=np.float64)
        self.fov_deg = float(fov_deg)
        self.width = int(width)
        self.height = int(height)
        self.device = device

        fwd = self.lookat - self.eye
        fwd /= np.linalg.norm(fwd) + 1e-12
        up_ref = np.asarray(up, dtype=np.float64)
        up_ref /= np.linalg.norm(up_ref) + 1e-12
        right = np.cross(fwd, up_ref)
        right /= np.linalg.norm(right) + 1e-12
        up_ortho = np.cross(right, fwd)
        up_ortho /= np.linalg.norm(up_ortho) + 1e-12

        self.R_c2w = np.column_stack([right, up_ortho, -fwd])
        fx = 0.5 * self.width / math.tan(math.radians(self.fov_deg) * 0.5)
        fy = fx
        cx, cy = 0.5 * self.width, 0.5 * self.height
        self.K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        u = (np.arange(self.width, dtype=np.float64) + 0.5 - cx) / fx
        v = (cy - (np.arange(self.height, dtype=np.float64) + 0.5)) / fy
        uu, vv = np.meshgrid(u, v)
        dirs_cam = np.stack([uu, vv, -np.ones_like(uu)], axis=-1).reshape(-1, 3)
        norms = np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
        dirs_cam /= norms
        self.ray_dirs_w = (dirs_cam @ self.R_c2w.T).astype(np.float32)
        self.ray_origins_w = np.broadcast_to(self.eye.astype(np.float32), self.ray_dirs_w.shape).copy()
        self.cos_theta = (-dirs_cam[:, 2]).reshape(self.height, self.width).astype(np.float32)

    def capture(self, model: Any, state: Any, rgb_hd: np.ndarray) -> dict[str, np.ndarray]:
        dist = _cast_newton_rays(model, state, self.ray_origins_w, self.ray_dirs_w, self.device)
        valid = np.isfinite(dist) & (dist > 0.05) & (dist < 3.0)
        pts_w = self.ray_origins_w + self.ray_dirs_w * np.where(valid, dist, 0.0)[:, None]
        depth_z = (np.where(valid, dist, 0.0).reshape(self.height, self.width) * self.cos_theta).astype(np.float32)

        rgb_small = np.asarray(
            Image.fromarray(rgb_hd).resize((self.width, self.height), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        rgb_flat = rgb_small.reshape(-1, 3)
        ws_mask = (
            valid
            & (pts_w[:, 0] >= -0.25)
            & (pts_w[:, 0] <= 1.05)
            & (pts_w[:, 1] >= -0.72)
            & (pts_w[:, 1] <= 0.72)
            & (pts_w[:, 2] >= -0.04)
            & (pts_w[:, 2] <= 0.78)
        )
        return {
            "depth_m": depth_z,
            "valid_mask": valid.reshape(self.height, self.width),
            "rgb_small": rgb_small,
            "points_xyz": pts_w[ws_mask].astype(np.float32),
            "points_rgb": rgb_flat[ws_mask],
            "K": self.K.astype(np.float32),
            "eye": self.eye.astype(np.float32),
            "R_c2w": self.R_c2w.astype(np.float32),
        }

    def render_diagnostic_panel(self, cap: dict[str, np.ndarray], out_path: Path, title: str = "") -> None:
        pw, ph = 360, 270
        p_rgb = Image.fromarray(cap["rgb_small"]).resize((pw, ph), Image.Resampling.BILINEAR)

        d = cap["depth_m"]
        v = cap["valid_mask"] & (d > 0.05)
        d_lo = float(np.percentile(d[v], 2)) if v.any() else 0.5
        d_hi = float(np.percentile(d[v], 98)) if v.any() else 1.6
        d_norm = np.clip((d - d_lo) / max(1e-3, d_hi - d_lo), 0.0, 1.0)
        d_img = _turbo_colormap(1.0 - d_norm)
        d_img[~v] = (14, 17, 24)
        p_dep = Image.fromarray(d_img).resize((pw, ph), Image.Resampling.NEAREST)

        xyz = cap["points_xyz"]
        cols = cap["points_rgb"]
        pc_canvas = np.full((ph, pw, 3), (12, 15, 22), dtype=np.uint8)
        if len(xyz) > 20:
            center = np.array([0.42, 0.0, 0.16], dtype=np.float64)
            cam_iso = center + np.array([0.82, 0.64, 0.58], dtype=np.float64)
            fwd = center - cam_iso
            fwd /= np.linalg.norm(fwd)
            right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
            right /= np.linalg.norm(right)
            up = np.cross(right, fwd)
            rel = xyz.astype(np.float64) - cam_iso[None, :]
            zc = rel @ fwd
            xc = rel @ right
            yc = rel @ up
            ok = zc > 0.15
            order = np.argsort(-zc[ok])
            idx = np.nonzero(ok)[0][order]
            f = 340.0
            px = (pw * 0.5 + f * (xc[idx] / zc[idx])).astype(np.int32)
            py = (ph * 0.52 - f * (yc[idx] / zc[idx])).astype(np.int32)
            inb = (px >= 1) & (px < pw - 1) & (py >= 1) & (py < ph - 1)
            px, py, c_ok = px[inb], py[inb], cols[idx[inb]]
            for dx, dy in ((0, 0), (1, 0), (0, 1)):
                pc_canvas[py + dy, px + dx] = c_ok
        p_pc = Image.fromarray(pc_canvas)

        hdr_h = 30
        canvas = Image.new("RGB", (pw * 3 + 16, ph + hdr_h + 8), (10, 12, 18))
        canvas.paste(p_rgb, (4, hdr_h))
        canvas.paste(p_dep, (pw + 8, hdr_h))
        canvas.paste(p_pc, (pw * 2 + 12, hdr_h))
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 8), f"RGB View ({title})", fill=(235, 240, 248))
        draw.text((pw + 14, 8), f"Metric Depth [{d_lo:.2f}m .. {d_hi:.2f}m]", fill=(56, 189, 248))
        draw.text((pw * 2 + 18, 8), f"3D Point Cloud ({len(xyz):,} XYZ pts, novel 3/4 view)", fill=(52, 211, 153))
        canvas.save(out_path)
