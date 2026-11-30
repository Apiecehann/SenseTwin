"""Genuine 3D Metric Depth / Point-Cloud and GelSight Mini Optical Tactile sensing on Newton 1.6 BVH.

Uses Newton 1.6's GPU ray-BVH (`bvh_refit_shapes` + `intersect_ray`) directly against the live simulation state:
- 3D Modality (3d / omni): pixel-aligned metric depth map [m] + world-space colored 3D point cloud (XYZ + RGB),
  saved to `pointcloud_3d.npz` + 3-panel visual card `keyframe_3d_pc.png`.
- Tactile Modality (tactile / omni): dual-finger 64x64 GelSight Mini optical tactile raycast from inside the
  left & right elastomer gel domes onto the live 3D object geometry, generating physical elastomer indentation
  depth maps [mm], surface normal gradients, tricolor R/G/B LED photometric stereo tactile RGB frames, and
  marker shear-flow dots (`tactile_stream.npz` + `keyframe_tactile.png`).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from deps import resolve_symbol


def _turbo_colormap(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    stops = np.array([
        [48, 18, 59],
        [70, 107, 227],
        [40, 188, 235],
        [50, 242, 152],
        [164, 252, 60],
        [238, 207, 58],
        [251, 126, 33],
        [208, 47, 5],
        [122, 4, 3],
    ], dtype=np.float32)
    t = x * (len(stops) - 1)
    i0 = np.floor(t).astype(np.int32)
    i1 = np.minimum(i0 + 1, len(stops) - 1)
    f = (t - i0)[..., None]
    rgb = stops[i0] * (1.0 - f) + stops[i1] * f
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _quat_xyzw_to_mat3(q: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _cast_newton_rays(model: Any, state: Any, origins_np: np.ndarray, dirs_np: np.ndarray, device: str = "cuda:0") -> np.ndarray:
    """Refit Newton shape BVH to live state and cast N rays; returns float32 hit distance (-1 on miss)."""
    if model.bvh_shapes is None:
        model.bvh_build_shapes(state)
    else:
        model.bvh_refit_shapes(state)
    intersect_ray = resolve_symbol("intersect_ray")[0]
    n = len(origins_np)
    o_wp = wp.array(origins_np.astype(np.float32), dtype=wp.vec3, device=device)
    d_wp = wp.array(dirs_np.astype(np.float32), dtype=wp.vec3, device=device)
    w_wp = wp.zeros(n, dtype=wp.int32, device=device)
    dist_wp = wp.full(n, -1.0, dtype=wp.float32, device=device)
    intersect_ray(model, ray_origins=o_wp, ray_directions=d_wp, ray_worlds=w_wp, out_dist=dist_wp)
    return dist_wp.numpy()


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
    ):
        self.eye = np.asarray(eye, dtype=np.float64)
        self.lookat = np.asarray(lookat, dtype=np.float64)
        self.fov_deg = float(fov_deg)
        self.width = int(width)
        self.height = int(height)
        self.device = device

        fwd = self.lookat - self.eye
        fwd /= np.linalg.norm(fwd) + 1e-12
        up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(fwd, up_ref)
        right /= np.linalg.norm(right) + 1e-12
        up = np.cross(right, fwd)
        up /= np.linalg.norm(up) + 1e-12

        self.R_c2w = np.column_stack([right, up, -fwd])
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
        valid = np.isfinite(dist) & (dist > 0.05) & (dist < 2.8)
        pts_w = self.ray_origins_w + self.ray_dirs_w * np.where(valid, dist, 0.0)[:, None]
        depth_z = (np.where(valid, dist, 0.0).reshape(self.height, self.width) * self.cos_theta).astype(np.float32)

        rgb_small = np.asarray(
            Image.fromarray(rgb_hd).resize((self.width, self.height), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        rgb_flat = rgb_small.reshape(-1, 3)
        ws_mask = (
            valid
            & (pts_w[:, 0] >= -0.25) & (pts_w[:, 0] <= 1.05)
            & (pts_w[:, 1] >= -0.65) & (pts_w[:, 1] <= 0.65)
            & (pts_w[:, 2] >= -0.04) & (pts_w[:, 2] <= 0.72)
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
        d_hi = float(np.percentile(d[v], 98)) if v.any() else 1.5
        d_norm = np.clip((d - d_lo) / max(1e-3, d_hi - d_lo), 0.0, 1.0)
        d_img = _turbo_colormap(1.0 - d_norm)
        d_img[~v] = (14, 17, 24)
        p_dep = Image.fromarray(d_img).resize((pw, ph), Image.Resampling.NEAREST)

        xyz = cap["points_xyz"]
        cols = cap["points_rgb"]
        pc_canvas = np.full((ph, pw, 3), (12, 15, 22), dtype=np.uint8)
        if len(xyz) > 20:
            center = np.array([0.42, 0.0, 0.14], dtype=np.float64)
            cam_iso = center + np.array([0.74, 0.58, 0.54], dtype=np.float64)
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


class GelSightDualTactileSensor:
    """Dual-finger GelSight Mini optical tactile simulator driven by live Newton 1.6 BVH geometry + contact force."""

    def __init__(self, robot_mode: str, res: int = 64, device: str = "cuda:0"):
        self.robot_mode = robot_mode
        self.res = int(res)
        self.device = device
        if robot_mode == "franka_robotiq":
            self.pad_w, self.pad_h = 0.020, 0.025
            u = np.linspace(-0.010, 0.010, self.res, dtype=np.float64)
            v = np.linspace(0.007, 0.032, self.res, dtype=np.float64)
            uu, vv = np.meshgrid(u, v)
            self.local_origins_l = np.stack([uu, np.full_like(uu, -0.00695), vv], axis=-1).reshape(-1, 3)
            self.local_origins_r = self.local_origins_l.copy()
            self.local_dir_l = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            self.local_dir_r = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        else:
            self.pad_w, self.pad_h = 0.012, 0.024
            u = np.linspace(0.012, 0.024, self.res, dtype=np.float64)
            vl = np.linspace(-0.089, -0.065, self.res, dtype=np.float64)
            vr = np.linspace(0.065, 0.089, self.res, dtype=np.float64)
            uul, vvl = np.meshgrid(u, vl)
            uur, vvr = np.meshgrid(u, vr)
            self.local_origins_l = np.stack([uul, vvl, np.full_like(uul, 0.02745)], axis=-1).reshape(-1, 3)
            self.local_origins_r = np.stack([uur, vvr, np.full_like(uur, 0.02745)], axis=-1).reshape(-1, 3)
            self.local_dir_l = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            self.local_dir_r = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        self.sense_range_m = 0.0065
        self.max_indent_mm = 1.8

    def _read_one_pad(self, model: Any, state: Any, pose_w: np.ndarray, loc_o: np.ndarray, loc_d: np.ndarray, force_n: float) -> dict[str, Any]:
        pos = pose_w[:3].astype(np.float64)
        R = _quat_xyzw_to_mat3(pose_w[3:7])
        o_w = (loc_o @ R.T + pos[None, :]).astype(np.float32)
        d_w = np.broadcast_to((R @ loc_d).astype(np.float32), o_w.shape).copy()

        dist = _cast_newton_rays(model, state, o_w, d_w, self.device)
        hit = np.isfinite(dist) & (dist >= 0.0) & (dist < self.sense_range_m)
        raw_indent = np.where(hit, (self.sense_range_m - dist) / self.sense_range_m, 0.0).reshape(self.res, self.res)
        force_gain = float(min(1.0, 0.45 + 0.55 * math.tanh(force_n / 2.5))) if hit.any() else 0.0
        indent_mm = gaussian_filter(raw_indent * self.max_indent_mm * force_gain, sigma=1.4).astype(np.float32)

        gy, gx = np.gradient(indent_mm)
        nx = -gx * 2.6
        ny = -gy * 2.6
        nz = np.ones_like(indent_mm)
        nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
        nx, ny, nz = nx / nlen, ny / nlen, nz / nlen

        l_r = np.clip(0.54 + 0.68 * (0.85 * nx + 0.20 * ny + 0.45 * nz) - 0.12 * indent_mm, 0.0, 1.0)
        l_g = np.clip(0.51 + 0.68 * (-0.42 * nx + 0.78 * ny + 0.45 * nz) - 0.10 * indent_mm, 0.0, 1.0)
        l_b = np.clip(0.58 + 0.68 * (-0.42 * nx - 0.78 * ny + 0.45 * nz) - 0.08 * indent_mm, 0.0, 1.0)
        rgb = np.clip(np.stack([l_r, l_g, l_b], axis=-1) * 255.0, 0, 255).astype(np.uint8)

        step = self.res // 8
        for mi in range(step, self.res - step + 1, step):
            for mj in range(step, self.res - step + 1, step):
                du = int(round(float(gx[mi, mj]) * 4.5))
                dv = int(round(float(gy[mi, mj]) * 4.5))
                yi = max(1, min(self.res - 2, mi + dv))
                xi = max(1, min(self.res - 2, mj + du))
                rgb[yi - 1:yi + 1, xi - 1:xi + 1] = (24, 24, 28)

        contact_frac = float((indent_mm > 0.08).mean())
        area_mm2 = contact_frac * (self.pad_w * 1000.0) * (self.pad_h * 1000.0)
        return {
            "indent_mm": indent_mm,
            "rgb": rgb,
            "peak_mm": float(indent_mm.max()),
            "area_mm2": float(area_mm2),
            "force_n": float(force_n),
        }

    def read(self, model: Any, state: Any, scene: Any, force_n: float = 0.0) -> dict[str, Any]:
        if self.robot_mode == "franka_robotiq":
            art = scene["robot"]
            bnames = list(art.body_names)
            li = bnames.index("left_pad")
            ri = bnames.index("right_pad")
            poses = art.data.body_link_pose_w.torch[0].detach().cpu().numpy()
            left = self._read_one_pad(model, state, poses[li], self.local_origins_l, self.local_dir_l, force_n)
            right = self._read_one_pad(model, state, poses[ri], self.local_origins_r, self.local_dir_r, force_n)
            return {"left": left, "right": right, "active_arm": "robot"}
        else:
            best = None
            for aname in ("robot_left", "robot_right"):
                art = scene[aname]
                bnames = list(art.body_names)
                li = bnames.index("aloha_left_finger_link")
                ri = bnames.index("aloha_right_finger_link")
                poses = art.data.body_link_pose_w.torch[0].detach().cpu().numpy()
                l_rd = self._read_one_pad(model, state, poses[li], self.local_origins_l, self.local_dir_l, force_n)
                r_rd = self._read_one_pad(model, state, poses[ri], self.local_origins_r, self.local_dir_r, force_n)
                score = l_rd["peak_mm"] + r_rd["peak_mm"]
                if best is None or score > best[0]:
                    best = (score, {"left": l_rd, "right": r_rd, "active_arm": aname})
            return best[1]

    def render_tactile_panel(self, snap: dict[str, Any], out_path: Path, title: str = "") -> None:
        sz = 220
        hdr_h = 30
        canvas = Image.new("RGB", (sz * 4 + 20, sz + hdr_h + 10), (10, 12, 18))
        draw = ImageDraw.Draw(canvas)
        items = [
            (snap["left"]["rgb"], f"Left GelSight ({snap['left']['peak_mm']:.2f}mm)", (244, 114, 182)),
            (_turbo_colormap(snap["left"]["indent_mm"] / self.max_indent_mm), f"Left Depth ({snap['left']['area_mm2']:.0f}mm2)", (56, 189, 248)),
            (snap["right"]["rgb"], f"Right GelSight ({snap['right']['peak_mm']:.2f}mm)", (244, 114, 182)),
            (_turbo_colormap(snap["right"]["indent_mm"] / self.max_indent_mm), f"Right Depth ({snap['right']['area_mm2']:.0f}mm2)", (56, 189, 248)),
        ]
        for idx, (arr, label, col) in enumerate(items):
            im = Image.fromarray(arr).resize((sz, sz), Image.Resampling.NEAREST)
            x0 = 4 + idx * (sz + 4)
            canvas.paste(im, (x0, hdr_h))
            draw.text((x0 + 4, 8), label, fill=col)
        canvas.save(out_path)
