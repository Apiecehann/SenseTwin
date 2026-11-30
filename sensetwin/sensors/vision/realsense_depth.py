"""Physics-grounded Intel RealSense D405 / D435i / D455 stereo depth noise & completion simulator.

Default OSL depth (`depth_profile="clean"` or `""`) outputs exact noise-free metric ray-distance depth.

When enabled via `depth_profile`:
  - `"d435"` (default for `scene` under `"realsense"`, matching real lab RealSense D435i S/N 348522071103):
    50 mm stereo IR baseline, quadratic axial noise sigma_z = z^2 / (f * B) * sigma_d, 1 mm z16 quantization,
    depth-dependent per-pixel stereo baseline occlusion shadows, calibrated Gaussian-quantile dark-surface dropout.
  - `"d455"`: 95 mm stereo IR baseline, 1 mm z16 quantization, min-range 0.40 m.
  - `"d405"` (default for `wrist` under `"realsense"`, matching real lab RealSense D405 S/N 352122270991):
    18 mm stereo baseline, 0.1 mm z16 quantization, sub-mm accuracy at 0.07-0.50 m.
  - `"*_completed"` / `"realsense_completed"`: FIRST generates real raw stereo holes (edge, per-pixel stereo
    shadow, dark dropout), THEN runs edge-preserving hole completion from valid neighbors + mild residual jitter.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.special import erf

from sensetwin.sensors.vision.lens import LensModel
from sensetwin.sensors.vision.rays import ray_grid

__all__ = [
    "RealSenseDepthSpec",
    "REALSENSE_SPECS",
    "resolve_depth_profile",
    "apply_realsense_depth_model",
]


@dataclass(frozen=True)
class RealSenseDepthSpec:
    name: str
    baseline_m: float          # Stereo IR baseline [m]
    subpixel_rms_px: float     # Disparity RMS [px]
    min_z_m: float             # Minimum valid optical-axis Z [m]
    max_z_m: float             # Maximum valid optical-axis Z [m]
    z_quantum_m: float         # z16 quantization step [m] (1 mm D435/D455, 0.1 mm D405)
    spatial_corr_px: float     # SGM block-matching spatial correlation sigma [px]
    edge_dropout_m: float      # Depth discontinuity gradient [m/px] triggering flying-pixel/edge hole
    dark_dropout_luma: float   # Luma [0..255] below which matte-dark dropout increases
    dark_dropout_prob: float   # Max dropout prob on very dark surfaces
    completed: bool = False    # True = complete real raw stereo holes + mild residual jitter
    base_raw_profile: str = "" # Base raw stereo spec used to generate holes before completion


REALSENSE_SPECS: dict[str, RealSenseDepthSpec] = {
    "d435": RealSenseDepthSpec(
        name="d435",
        baseline_m=0.050,
        subpixel_rms_px=0.08,
        min_z_m=0.28,
        max_z_m=4.50,
        z_quantum_m=0.001,
        spatial_corr_px=1.6,
        edge_dropout_m=0.032,
        dark_dropout_luma=28.0,
        dark_dropout_prob=0.20,
        completed=False,
    ),
    "d455": RealSenseDepthSpec(
        name="d455",
        baseline_m=0.095,
        subpixel_rms_px=0.08,
        min_z_m=0.40,
        max_z_m=6.00,
        z_quantum_m=0.001,
        spatial_corr_px=1.6,
        edge_dropout_m=0.035,
        dark_dropout_luma=28.0,
        dark_dropout_prob=0.18,
        completed=False,
    ),
    "d405": RealSenseDepthSpec(
        name="d405",
        baseline_m=0.018,
        subpixel_rms_px=0.06,
        min_z_m=0.07,
        max_z_m=0.85,
        z_quantum_m=0.0001,
        spatial_corr_px=1.3,
        edge_dropout_m=0.018,
        dark_dropout_luma=22.0,
        dark_dropout_prob=0.10,
        completed=False,
    ),
    "d435_completed": RealSenseDepthSpec(
        name="d435_completed",
        baseline_m=0.050,
        subpixel_rms_px=0.05,
        min_z_m=0.22,
        max_z_m=4.50,
        z_quantum_m=0.0005,
        spatial_corr_px=2.0,
        edge_dropout_m=0.032,
        dark_dropout_luma=28.0,
        dark_dropout_prob=0.20,
        completed=True,
        base_raw_profile="d435",
    ),
    "d455_completed": RealSenseDepthSpec(
        name="d455_completed",
        baseline_m=0.095,
        subpixel_rms_px=0.05,
        min_z_m=0.25,
        max_z_m=6.00,
        z_quantum_m=0.0005,
        spatial_corr_px=2.2,
        edge_dropout_m=0.035,
        dark_dropout_luma=28.0,
        dark_dropout_prob=0.18,
        completed=True,
        base_raw_profile="d455",
    ),
    "d405_completed": RealSenseDepthSpec(
        name="d405_completed",
        baseline_m=0.018,
        subpixel_rms_px=0.04,
        min_z_m=0.05,
        max_z_m=1.20,
        z_quantum_m=0.0001,
        spatial_corr_px=1.8,
        edge_dropout_m=0.018,
        dark_dropout_luma=22.0,
        dark_dropout_prob=0.10,
        completed=True,
        base_raw_profile="d405",
    ),
}


def resolve_depth_profile(profile: str | None, view_name: str = "") -> str:
    """Resolve a user depth profile (`clean`, `realsense`, `realsense_completed`, `d405`, `d435`, `d455`, ...)."""
    p = str(profile or "").strip().lower()
    if not p or p in ("clean", "gt", "ideal", "none"):
        return ""
    is_wrist = "wrist" in str(view_name).lower() or "d405" in str(view_name).lower()
    if p == "realsense":
        # Real lab rig: wrist = D405 (18 mm), fixed scene = D435i (50 mm)
        return "d405" if is_wrist else "d435"
    if p == "realsense_completed":
        return "d405_completed" if is_wrist else "d435_completed"
    if p in REALSENSE_SPECS:
        return p
    raise ValueError(
        f"unknown depth_profile {profile!r}; expected 'clean', 'realsense', 'realsense_completed', "
        f"or one of {sorted(REALSENSE_SPECS)}"
    )


def _compute_stereo_shadow_mask(
    z_fill: np.ndarray,
    focal_px: float,
    baseline_m: float,
) -> np.ndarray:
    """Depth-dependent per-pixel left-right stereo occlusion mask.

    A background pixel at `(y, x)` with depth `z_bg` is occluded in the right stereo camera if there is
    a nearer foreground pixel to its left at `x_fg = x - s` whose stereo disparity `d_fg = f*B / z_fg`
    reaches `s` (i.e. `s <= d_fg` and `z_bg - z_fg > thresh`).
    """
    h, w = z_fill.shape
    shadow = np.zeros((h, w), dtype=bool)
    z_min_scene = max(float(np.min(z_fill)), 0.06)
    max_shift = int(min(w - 1, max(1, math.ceil(focal_px * baseline_m / z_min_scene))))
    max_shift = min(max_shift, 48)
    fb = float(focal_px * baseline_m)
    # Vectorized sweep over integer horizontal shifts up to local max disparity
    # Sample dense shifts for small baselines and mild stride only past 16 px
    shifts = list(range(1, min(max_shift, 16) + 1)) + list(range(18, max_shift + 1, 2))
    for s in shifts:
        z_left = z_fill[:, :-s]
        z_cur = z_fill[:, s:]
        disp_left = fb / np.maximum(z_left, 0.06)
        occluded = (disp_left >= float(s)) & ((z_cur - z_left) > np.maximum(0.025, 0.04 * z_cur))
        shadow[:, s:] |= occluded
    return shadow


def _compute_raw_dropout_mask(
    z: np.ndarray,
    valid_in: np.ndarray,
    spec: RealSenseDepthSpec,
    focal_px: float,
    rgb_e: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return boolean mask of pixels dropped by raw stereo edge, per-pixel occlusion shadow, or matte-dark IR loss."""
    z_fill = np.where(valid_in, z, spec.max_z_m)
    gy, gx = np.gradient(z_fill)
    grad = np.hypot(gx, gy)
    edge_mask = grad > spec.edge_dropout_m
    shadow_mask = _compute_stereo_shadow_mask(z_fill, focal_px, spec.baseline_m)
    dropped = edge_mask | shadow_mask

    if rgb_e is not None and spec.dark_dropout_prob > 0.0:
        luma = 0.299 * rgb_e[..., 0] + 0.587 * rgb_e[..., 1] + 0.114 * rgb_e[..., 2]
        dark_frac = np.clip((spec.dark_dropout_luma - luma) / max(spec.dark_dropout_luma, 1.0), 0.0, 1.0)
        drop_p = dark_frac * spec.dark_dropout_prob
        # Spatially correlated Gaussian field normalized to unit variance -> exact Uniform[0, 1] marginal via Phi(z)!
        z_field = gaussian_filter(rng.standard_normal(z.shape).astype(np.float32), sigma=1.1)
        z_std = float(z_field.std())
        if z_std > 1e-6:
            z_field = z_field / z_std
        u_quantile = 0.5 * (1.0 + erf(z_field * (1.0 / math.sqrt(2.0))))
        dropped |= (drop_p > 0.0) & (u_quantile < drop_p)
    return dropped


def apply_realsense_depth_model(
    depth_ray_m: np.ndarray,
    lens: LensModel,
    *,
    profile: str,
    rgb: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Apply physical RealSense stereo noise/holes/completion/quantization to `(E, H, W)` or `(H, W)` depth [m]."""
    resolved = resolve_depth_profile(profile)
    if not resolved:
        return np.asarray(depth_ray_m, dtype=np.float32)

    spec = REALSENSE_SPECS[resolved]
    arr = np.asarray(depth_ray_m, dtype=np.float32)
    single = arr.ndim == 2
    if single:
        arr = arr[None, ...]
    rgb_b = None
    if rgb is not None:
        rgb_a = np.asarray(rgb, dtype=np.float32)
        rgb_b = rgb_a[None, ...] if rgb_a.ndim == 3 else rgb_a

    grid = ray_grid(lens)
    cos_theta = np.clip(np.asarray(grid.directions[..., 2], dtype=np.float32), 0.15, 1.0)
    focal_px = float(getattr(lens, "focal_px", 0.0) or 0.0)
    if focal_px <= 1e-3:
        focal_px = float(lens.width) * float(lens.focal_length) / max(float(lens.horizontal_aperture), 1e-6)

    out = np.zeros_like(arr, dtype=np.float32)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)

    for e in range(arr.shape[0]):
        d_ray = arr[e]
        valid_geom = np.isfinite(d_ray) & (d_ray > 1e-4)
        if not np.any(valid_geom):
            continue

        z = d_ray * cos_theta
        valid = valid_geom & (z >= spec.min_z_m) & (z <= spec.max_z_m)
        if not np.any(valid):
            continue

        # 1. Spatially-correlated quadratic stereo disparity noise: sigma_z = (z^2 / (f * B)) * sigma_d
        sigma_z = (z * z) * (spec.subpixel_rms_px / max(focal_px * spec.baseline_m, 1e-5))
        white = rng.standard_normal(z.shape).astype(np.float32)
        corr = gaussian_filter(white, sigma=spec.spatial_corr_px)
        corr_std = float(corr.std())
        if corr_std > 1e-6:
            corr = corr / corr_std
        z_noisy = z + corr * sigma_z

        rgb_e = None if rgb_b is None else rgb_b[e]
        if not spec.completed:
            dropped = _compute_raw_dropout_mask(z, valid, spec, focal_px, rgb_e, rng)
            valid &= ~dropped
        else:
            # True stereo hole completion: FIRST apply raw stereo holes, THEN reconstruct holes from valid stereo pixels!
            raw_spec = REALSENSE_SPECS.get(spec.base_raw_profile, spec)
            raw_valid = valid_geom & (z >= raw_spec.min_z_m) & (z <= raw_spec.max_z_m)
            dropped = _compute_raw_dropout_mask(z, raw_valid, raw_spec, focal_px, rgb_e, rng)
            known = raw_valid & (~dropped)
            if np.any(known) and np.any(valid & (~known)):
                # Nearest-valid completion fills stereo holes without peeking at GT depth inside shadows!
                _, (iy, ix) = distance_transform_edt(~known, return_indices=True)
                z_completed = np.where(known, z_noisy, z_noisy[iy, ix])
                # Edge-preserving gentle smoothing strictly avoiding depth cliffs
                z_fill = np.where(valid, z_completed, spec.max_z_m)
                gy, gx = np.gradient(z_fill)
                smooth_ok = valid & (np.hypot(gx, gy) < 0.015)
                z_sm = gaussian_filter(np.where(smooth_ok, z_completed, 0.0), sigma=0.7)
                w_sm = gaussian_filter(smooth_ok.astype(np.float32), sigma=0.7)
                z_cand = z_sm / np.maximum(w_sm, 1e-4)
                use_sm = smooth_ok & (w_sm > 0.65) & (np.abs(z_cand - z_completed) < 0.012)
                z_noisy = np.where(use_sm, z_cand, z_completed)
            elif not np.any(known):
                # No raw valid stereo anchors at all -> cannot hallucinate completion from thin air
                valid[:] = False

        # Quantize optical-axis Z to z16 unit and convert back to ray-distance [m]
        if spec.z_quantum_m > 0.0:
            z_noisy = np.round(z_noisy / spec.z_quantum_m) * spec.z_quantum_m
        valid &= np.isfinite(z_noisy) & (z_noisy >= spec.min_z_m * 0.85) & (z_noisy <= spec.max_z_m)
        d_out = np.where(valid, z_noisy / cos_theta, 0.0).astype(np.float32)
        out[e] = d_out

    return out[0] if single else out
