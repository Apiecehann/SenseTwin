"""3D Metric Depth / Point-Cloud and Calibrated GPU-Taxim Dual Visuo-Tactile Sensing (`XenseWS` & `GelSight Mini`).

Uses Newton 1.6's GPU ray-BVH (`bvh_refit_shapes` + `intersect_ray`) directly against the live simulation state:
- 3D Modality (`3d` / `omni`): pixel-aligned metric depth map [m] + world-space colored 3D point cloud (XYZ + RGB),
  saved to `pointcloud_3d.npz` + 3-panel visual card `keyframe_3d_pc.png`.
- Tactile Modality (`tactile` / `omni`): hardware-calibrated GPU-Taxim (`TaximOpticalModel`) optical tactile renderer
  supporting `--tactile-type {xense,gelsight}` across both Franka+Robotiq (2 pads) and ALOHA 2 ViperX 300S (all 4 pads:
  Screen-Left `-Y` L/R + Screen-Right `+Y` L/R):
    * `xense` (default): real OpenViTac XenseWS `400x700` calibrations (`OG000846` Left / `OG001512` Right,
      `16.16 x 28.29 mm` optical window, `20x11` FOTS sub-pixel marker shear array).
    * `gelsight`: real GelSight Mini `640x480` calibrations (`0_clean.png` Left / `0_clean_right.png` Right,
      `18.88 x 14.16 mm` optical window, `7x9` black ink dot shear array).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from sensetwin.sensors.tactile.taxim_optical import (
    default_gelsight_calib_dir,
    default_xense_calib_dir,
    get_cached_taxim_model,
)
from sensetwin.sensors.tactile.tactile_frame import (
    SimTactileRead,
    TactileDiagnostics,
    TactileFrame,
)
from sensetwin.sim.backends import resolve_symbol


def _turbo_colormap(x: np.ndarray) -> np.ndarray:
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


def _quat_xyzw_to_mat3(q: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _cast_newton_rays(
    model: Any, state: Any, origins_np: np.ndarray, dirs_np: np.ndarray, device: str = "cuda:0"
) -> np.ndarray:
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


def compute_tactile_diff_u8(
    rgb_u8: np.ndarray,
    baseline_u8: np.ndarray,
    gain: float = 2.0,
) -> np.ndarray:
    """Baseline-subtracted optical tactile image `clip(128 + gain*(I_t - I_0), 0, 255)` for Sim2Real invariance."""
    diff = (rgb_u8.astype(np.float32) - baseline_u8.astype(np.float32)) * float(gain) + 128.0
    return np.clip(np.rint(diff), 0.0, 255.0).astype(np.uint8)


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


class VisuoTactileSensor:
    """Calibrated GPU-Taxim visuo-tactile sensor (`xense` OpenViTac XenseWS or `gelsight` GelSight Mini)
    for Franka+Robotiq (2 pads) and ALOHA 2 ViperX 300S (all 4 pads: Screen-Left L/R + Screen-Right L/R).
    """

    def __init__(
        self,
        robot_mode: str,
        *,
        tactile_type: str = "xense",
        res: int | tuple[int, int] | None = None,
        device: str = "cuda:0",
    ):
        self.robot_mode = robot_mode
        self.tactile_type = str(tactile_type).lower().strip()
        if self.tactile_type not in ("xense", "gelsight"):
            raise ValueError(f"Unsupported tactile_type={tactile_type!r}; expected 'xense' or 'gelsight'")
        if res is None:
            self.out_size_wh: tuple[int, int] | None = None
        elif isinstance(res, (tuple, list)):
            self.out_size_wh = (int(res[0]), int(res[1]))
        else:
            self.out_size_wh = (int(res), int(res))
        self.out_res = self.out_size_wh[0] if self.out_size_wh is not None else None
        self.device = device
        self._prev_pad_pos: dict[str, np.ndarray] = {}

        if self.tactile_type == "xense":
            # Native 400x700 portrait aspect (7:4) -> 175x100 ray grid = 17,500 rays/pad (~0.16 mm/px!)
            self.ray_h, self.ray_w = 175, 100
            self.pad_w, self.pad_h = 0.01616, 0.02829  # 16.16 mm width x 28.29 mm length
            c_left = str(default_xense_calib_dir("OG000846"))
            c_right = str(default_xense_calib_dir("OG001512"))
            self.taxim_left = get_cached_taxim_model(calib_dir=c_left, device=device)
            self.taxim_right = get_cached_taxim_model(calib_dir=c_right, device=device)
            self.hw_label = "OpenViTac XenseWS"
        else:
            # Native 640x480 landscape aspect (3:4) -> 120x160 ray grid = 19,200 rays/pad (~0.12 mm/px!)
            self.ray_h, self.ray_w = 120, 160
            self.pad_w, self.pad_h = 0.01888, 0.01416  # 18.88 mm along finger x 14.16 mm across jaw
            c_gs = default_gelsight_calib_dir()
            bg_l = str(c_gs / "0_clean.png") if (c_gs / "0_clean.png").is_file() else ""
            bg_r = str(c_gs / "0_clean_right.png") if (c_gs / "0_clean_right.png").is_file() else bg_l
            self.taxim_left = get_cached_taxim_model(
                calib_dir=str(c_gs), bg_override_path=bg_l, use_clean_bg=True, device=device
            )
            self.taxim_right = get_cached_taxim_model(
                calib_dir=str(c_gs), bg_override_path=bg_r, use_clean_bg=True, device=device
            )
            self.hw_label = "GelSight Mini"

        if robot_mode == "franka_robotiq":
            if self.tactile_type == "xense":
                # Portrait (H=175 along finger tip->base Z_pad, W=100 across jaw X_pad)
                u_w = np.linspace(-0.5 * self.pad_w, 0.5 * self.pad_w, self.ray_w, dtype=np.float64)
                v_h = np.linspace(0.0215 + 0.5 * self.pad_h, 0.0215 - 0.5 * self.pad_h, self.ray_h, dtype=np.float64)
                uu, vv = np.meshgrid(u_w, v_h)  # (H, W)
                self.local_origins_l = np.stack([uu, np.full_like(uu, -0.00690), vv], axis=-1).reshape(-1, 3)
            else:
                # Landscape (W=160 along finger Z_pad, H=120 across jaw -X_pad)
                u_w = np.linspace(0.0205 - 0.5 * self.pad_w, 0.0205 + 0.5 * self.pad_w, self.ray_w, dtype=np.float64)
                v_h = np.linspace(0.5 * self.pad_h, -0.5 * self.pad_h, self.ray_h, dtype=np.float64)
                uu, vv = np.meshgrid(u_w, v_h)  # (H, W): uu along Z_pad, vv across X_pad
                self.local_origins_l = np.stack([vv, np.full_like(uu, -0.00690), uu], axis=-1).reshape(-1, 3)
            self.local_origins_r = self.local_origins_l.copy()
            self.local_dir_l = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            self.local_dir_r = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            self.tan_axes_l = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]))
            self.tan_axes_r = self.tan_axes_l
        else:
            # ALOHA ViperX 300S `aloha_{left,right}_finger_link`:
            #   x_local: vertical across jaw centered at +0.0180
            #   y_local: forward reach along finger (`sgn=-1` left, `sgn=+1` right) centered at sgn * 0.0765
            #   z_local: inward pinch normal (+Z_local), surface at +0.0270
            if self.tactile_type == "xense":
                # Portrait (H=175 from fingertip -> base along sgn*Y_aloha, W=100 across sgn*X_aloha)
                for side, sgn in (("l", -1.0), ("r", 1.0)):
                    u_x = np.linspace(
                        0.0180 - sgn * 0.5 * self.pad_w, 0.0180 + sgn * 0.5 * self.pad_w, self.ray_w, dtype=np.float64
                    )
                    v_y = np.linspace(
                        sgn * (0.0765 + 0.5 * self.pad_h), sgn * (0.0765 - 0.5 * self.pad_h), self.ray_h, dtype=np.float64
                    )
                    uux, vvy = np.meshgrid(u_x, v_y)  # (H, W)
                    orig = np.stack([uux, vvy, np.full_like(uux, 0.02740)], axis=-1).reshape(-1, 3)
                    setattr(self, f"local_origins_{side}", orig)
                    setattr(
                        self,
                        f"tan_axes_{side}",
                        (np.array([sgn, 0.0, 0.0], dtype=np.float64), np.array([0.0, -sgn, 0.0], dtype=np.float64)),
                    )
            else:
                # Landscape GelSight Mini (W=160 along sgn*Y_aloha, H=120 across -sgn*X_aloha)
                for side, sgn in (("l", -1.0), ("r", 1.0)):
                    u_y = np.linspace(
                        sgn * (0.0765 - 0.5 * self.pad_w), sgn * (0.0765 + 0.5 * self.pad_w), self.ray_w, dtype=np.float64
                    )
                    v_x = np.linspace(
                        0.0180 + sgn * 0.5 * self.pad_h, 0.0180 - sgn * 0.5 * self.pad_h, self.ray_h, dtype=np.float64
                    )
                    uuy, vvx = np.meshgrid(u_y, v_x)  # (H, W)
                    orig = np.stack([vvx, uuy, np.full_like(uuy, 0.02740)], axis=-1).reshape(-1, 3)
                    setattr(self, f"local_origins_{side}", orig)
                    setattr(
                        self,
                        f"tan_axes_{side}",
                        (np.array([0.0, sgn, 0.0], dtype=np.float64), np.array([-sgn, 0.0, 0.0], dtype=np.float64)),
                    )
            self.local_dir_l = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            self.local_dir_r = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        self.sense_range_m = 0.0024
        self.max_indent_mm = 1.65

    def _read_one_pad(
        self,
        pad_key: str,
        model: Any,
        state: Any,
        pose_w: np.ndarray,
        loc_o: np.ndarray,
        loc_d: np.ndarray,
        tan_axes: tuple[np.ndarray, np.ndarray],
        taxim_model: Any,
        force_n: float,
    ) -> SimTactileRead:
        pos = pose_w[:3].astype(np.float64)
        R = _quat_xyzw_to_mat3(pose_w[3:7])
        o_w = (loc_o @ R.T + pos[None, :]).astype(np.float32)
        d_w = np.broadcast_to((R @ loc_d).astype(np.float32), o_w.shape).copy()

        # Tangential pad-motion shear proxy [mm] for realistic FOTS / GelSight marker deflection during sliding/lifting
        prev_p = self._prev_pad_pos.get(pad_key)
        self._prev_pad_pos[pad_key] = pos.copy()
        shear_xy = np.zeros((1, 2), dtype=np.float32)
        if prev_p is not None and force_n > 0.15:
            dp_w = pos - prev_p
            su = float(np.dot(dp_w, R @ tan_axes[0])) * 180.0
            sv = float(np.dot(dp_w, R @ tan_axes[1])) * 180.0
            shear_xy[0, 0] = float(np.clip(-su, -0.85, 0.85))
            shear_xy[0, 1] = float(np.clip(-sv, -0.85, 0.85))

        dist = _cast_newton_rays(model, state, o_w, d_w, self.device)
        hit = np.isfinite(dist) & (dist >= 0.0) & (dist < self.sense_range_m)
        # Gate by solved finger-object contact force (>0.03 N) so empty jaw closure never triggers phantom self-contact
        active_contact = bool(hit.any()) and (force_n > 0.03)
        if active_contact:
            raw_indent = np.where(hit, (self.sense_range_m - dist) / self.sense_range_m, 0.0).reshape(
                self.ray_h, self.ray_w
            )
            force_gain = float(min(1.0, 0.12 + 0.88 * math.tanh((force_n / 2.6) ** 0.80)))
            indent_native = gaussian_filter(raw_indent * self.max_indent_mm * force_gain, sigma=1.15).astype(np.float32)
        else:
            indent_native = np.zeros((self.ray_h, self.ray_w), dtype=np.float32)

        if taxim_model is not None:
            rgb_b, _, flow_b = taxim_model.render_batch(
                indent_native[None, ...],
                draw_markers=True,
                shear_xy_mm=shear_xy if active_contact else None,
            )
            rgb_native = rgb_b[0]
            marker_flow = flow_b[0]
        else:
            # Fallback analytic photometric stereo only if calibration directory is missing
            gy, gx = np.gradient(indent_native)
            nx, ny, nz = -gx * 2.6, -gy * 2.6, np.ones_like(indent_native)
            nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
            nx, ny, nz = nx / nlen, ny / nlen, nz / nlen
            l_r = np.clip(0.54 + 0.68 * (0.85 * nx + 0.20 * ny + 0.45 * nz) - 0.12 * indent_native, 0.0, 1.0)
            l_g = np.clip(0.51 + 0.68 * (-0.42 * nx + 0.78 * ny + 0.45 * nz) - 0.10 * indent_native, 0.0, 1.0)
            l_b = np.clip(0.58 + 0.68 * (-0.42 * nx - 0.78 * ny + 0.45 * nz) - 0.08 * indent_native, 0.0, 1.0)
            rgb_native = np.clip(np.stack([l_r, l_g, l_b], axis=-1) * 255.0, 0, 255).astype(np.uint8)
            marker_flow = np.zeros((1, 1, 2), dtype=np.float32)

        if self.out_size_wh is not None:
            rgb_out = np.asarray(
                Image.fromarray(rgb_native).resize(self.out_size_wh, Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            ind_out = np.asarray(
                Image.fromarray(indent_native).resize(self.out_size_wh, Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
        else:
            rgb_out = rgb_native
            ind_out = indent_native

        contact_frac = float((indent_native > 0.06).mean())
        area_mm2 = contact_frac * (self.pad_w * 1000.0) * (self.pad_h * 1000.0)
        peak_mm = float(indent_native.max())
        flow_magnitude = np.linalg.norm(marker_flow, axis=-1)
        return SimTactileRead(
            frame=TactileFrame(rgb=rgb_out),
            diagnostics=TactileDiagnostics(
                depth_m=(ind_out * 1e-3).astype(np.float32),
                marker_flow_mm=np.asarray(
                    marker_flow,
                    dtype=np.float32,
                ),
                metrics={
                    "peak_mm": peak_mm,
                    "area_mm2": float(area_mm2),
                    "force_n": float(force_n),
                    "max_flow_mm": (
                        float(flow_magnitude.max())
                        if flow_magnitude.size
                        else 0.0
                    ),
                },
                native_depth_m=(
                    indent_native * 1e-3
                ).astype(np.float32),
                native_rgb=np.asarray(rgb_native, dtype=np.uint8),
            ),
        )

    def read(
        self,
        model: Any,
        state: Any,
        scene: Any,
        force_n: float = 0.0,
        pad_forces: dict[str, float] | None = None,
        env_index: int = 0,
    ) -> dict[str, Any]:
        pf = pad_forces or {}
        if self.robot_mode == "franka_robotiq":
            art = scene["robot"]
            bnames = list(art.body_names)
            li = bnames.index("left_pad")
            ri = bnames.index("right_pad")
            poses = (
                art.data.body_link_pose_w.torch[env_index]
                .detach()
                .cpu()
                .numpy()
            )
            fl = float(pf.get("left", force_n))
            fr = float(pf.get("right", force_n))
            left = self._read_one_pad(
                "franka_l", model, state, poses[li], self.local_origins_l, self.local_dir_l, self.tan_axes_l, self.taxim_left, fl
            )
            right = self._read_one_pad(
                "franka_r", model, state, poses[ri], self.local_origins_r, self.local_dir_r, self.tan_axes_r, self.taxim_right, fr
            )
            return {
                "tactile_type": self.tactile_type,
                "hw_label": self.hw_label,
                "left": left,
                "right": right,
                "pads": {"left": left, "right": right},
                "active_arm": "robot",
            }

        # ALOHA 2 Bimanual: read ALL 4 pads every step!
        # Screen-Left (-Y_w) = `robot_right`; Screen-Right (+Y_w) = `robot_left`.
        arms_out: dict[str, dict[str, Any]] = {}
        for aname in ("robot_right", "robot_left"):
            art = scene[aname]
            bnames = list(art.body_names)
            li = bnames.index("aloha_left_finger_link")
            ri = bnames.index("aloha_right_finger_link")
            poses = (
                art.data.body_link_pose_w.torch[env_index]
                .detach()
                .cpu()
                .numpy()
            )
            fl = float(pf.get(f"{aname}_left", force_n))
            fr = float(pf.get(f"{aname}_right", force_n))
            l_rd = self._read_one_pad(
                f"{aname}_l", model, state, poses[li], self.local_origins_l, self.local_dir_l, self.tan_axes_l, self.taxim_left, fl
            )
            r_rd = self._read_one_pad(
                f"{aname}_r", model, state, poses[ri], self.local_origins_r, self.local_dir_r, self.tan_axes_r, self.taxim_right, fr
            )
            arms_out[aname] = {"left": l_rd, "right": r_rd}

        screen_left = arms_out["robot_right"]
        screen_right = arms_out["robot_left"]
        s_sl = (
            screen_left["left"].diagnostics.metrics["peak_mm"]
            + screen_left["right"].diagnostics.metrics["peak_mm"]
        )
        s_sr = (
            screen_right["left"].diagnostics.metrics["peak_mm"]
            + screen_right["right"].diagnostics.metrics["peak_mm"]
        )
        dom = screen_left if s_sl >= s_sr else screen_right
        dom_name = "robot_right" if s_sl >= s_sr else "robot_left"
        return {
            "tactile_type": self.tactile_type,
            "hw_label": self.hw_label,
            "left": dom["left"],
            "right": dom["right"],
            "screen_left_arm": screen_left,
            "screen_right_arm": screen_right,
            "pads": {
                "screen_left_l": screen_left["left"],
                "screen_left_r": screen_left["right"],
                "screen_right_l": screen_right["left"],
                "screen_right_r": screen_right["right"],
            },
            "active_arm": dom_name,
        }

    def render_tactile_panel(self, snap: dict[str, Any], out_path: Path, title: str = "") -> None:
        hw = snap.get("hw_label", self.hw_label)
        is_xense = snap.get("tactile_type", self.tactile_type) == "xense"
        tile_w, tile_h = (156, 273) if is_xense else (240, 180)
        hdr_h, sub_h = 34, 24

        if "screen_left_arm" in snap and "screen_right_arm" in snap:
            # 4-Pad Bimanual ALOHA 2 Diagnostic Card:
            # Top row: calibrated GPU-Taxim Optical RGB for all 4 pads (Screen-Left L/R | Screen-Right L/R)
            # Bottom row: co-registered Elastomer Indentation Depth [mm] for all 4 pads
            sl = snap["screen_left_arm"]
            sr = snap["screen_right_arm"]
            cols = [
                ("Screen-L Arm | L-Pad", sl["left"]),
                ("Screen-L Arm | R-Pad", sl["right"]),
                ("Screen-R Arm | L-Pad", sr["left"]),
                ("Screen-R Arm | R-Pad", sr["right"]),
            ]
            gap = 8
            mid_sep = 16
            W = 12 + 4 * tile_w + 2 * gap + mid_sep + 12
            H = hdr_h + sub_h + tile_h + sub_h + tile_h + 14
            canvas = Image.new("RGB", (W, H), (10, 13, 20))
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (12, 8),
                f"ALOHA 2 Quad {hw} GPU-Taxim Visuo-Tactile Array | {title}",
                fill=(241, 245, 249),
            )
            for idx, (lbl, pad) in enumerate(cols):
                x0 = 12 + idx * (tile_w + gap) + (mid_sep - gap if idx >= 2 else 0)
                rgb_im = Image.fromarray(
                    pad.diagnostics.native_rgb
                ).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
                native_depth_mm = (
                    pad.diagnostics.native_depth_m * 1000.0
                )
                dep_arr = _turbo_colormap(
                    native_depth_mm / self.max_indent_mm
                )
                dep_im = Image.fromarray(dep_arr).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
                y_rgb = hdr_h + sub_h
                y_dep = y_rgb + tile_h + sub_h
                canvas.paste(rgb_im, (x0, y_rgb))
                canvas.paste(dep_im, (x0, y_dep))
                draw.text(
                    (x0 + 2, hdr_h + 4),
                    f"{lbl} ({pad.diagnostics.metrics['peak_mm']:.2f}mm)",
                    fill=(244, 114, 182),
                )
                draw.text(
                    (x0 + 2, y_rgb + tile_h + 4),
                    f"Depth | {pad.diagnostics.metrics['area_mm2']:.0f}mm2 | "
                    f"{pad.diagnostics.metrics['force_n']:.1f}N",
                    fill=(56, 189, 248),
                )
            x_div = 12 + 2 * tile_w + gap + mid_sep // 2
            draw.line([(x_div, hdr_h + 4), (x_div, H - 8)], fill=(51, 65, 85), width=2)
            canvas.save(out_path)
            return

        # Single-arm (Franka+Robotiq) 4-column card
        left = snap["left"]
        right = snap["right"]
        items = [
            (
                left.diagnostics.native_rgb,
                f"Left {hw} ({left.diagnostics.metrics['peak_mm']:.2f}mm)",
                (244, 114, 182),
            ),
            (
                _turbo_colormap(
                    left.diagnostics.native_depth_m
                    * 1000.0
                    / self.max_indent_mm
                ),
                f"Left Depth ({left.diagnostics.metrics['area_mm2']:.0f}mm2)",
                (56, 189, 248),
            ),
            (
                right.diagnostics.native_rgb,
                f"Right {hw} ({right.diagnostics.metrics['peak_mm']:.2f}mm)",
                (244, 114, 182),
            ),
            (
                _turbo_colormap(
                    right.diagnostics.native_depth_m
                    * 1000.0
                    / self.max_indent_mm
                ),
                f"Right Depth ({right.diagnostics.metrics['area_mm2']:.0f}mm2)",
                (56, 189, 248),
            ),
        ]
        W = 12 + 4 * tile_w + 3 * 8 + 12
        H = hdr_h + tile_h + 12
        canvas = Image.new("RGB", (W, H), (10, 13, 20))
        draw = ImageDraw.Draw(canvas)
        for idx, (arr, label, col) in enumerate(items):
            im = Image.fromarray(arr).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
            x0 = 12 + idx * (tile_w + 8)
            canvas.paste(im, (x0, hdr_h))
            draw.text((x0 + 2, 8), label, fill=col)
        canvas.save(out_path)


# Backward-compatible alias
GelSightDualTactileSensor = VisuoTactileSensor
