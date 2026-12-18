"""Pure-PyTorch CUDA GPU-Taxim optical tactile simulator for Observation-Scaling-Law.

Faithfully implements the calibrated polynomial photometric stereo & multi-scale Gaussian elastomer deformation
pipeline from Taxim / TacEx (`polycalib.npz` + `dataPack.npz` + `gelmap.npy` + `params.json`), with zero Isaac Sim
or `torch_scatter` dependencies so it runs directly inside Newton 1.6 / Warp environments at ~1–2 ms per batch.

Supports:
  - Real-hardware-aligned GelSight Mini `640x480` calibration (`assets/tactile/gelsight_mini/calibs/640x480/`,
    with Left `0_clean.png` / Right `0_clean_right.png` zero-load frames, calibrated tricolor LED azimuths, and
    `7x9` black ink dot geometry aligned to real Franka recordings).
  - Real OpenViTac XenseWS `400x700` calibrations (`assets/tactile/xense_ws/{OG000846,OG001512}/calibs/400x700/`)
    with separate Left (`OG000846`) and Right (`OG001512`) resting backgrounds and FOTS marker shear fields.
  - Resolution-invariant optical rendering at any target `(H, W)` (`640x480`, `320x240`, `200x350`, `120x160`, etc.).
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class TaximCalibrationError(RuntimeError):
    """A required Taxim calibration file is missing or invalid."""


def default_gelsight_calib_dir() -> Path:
    from sensetwin.paths import ASSETS_DIR
    return ASSETS_DIR / "tactile" / "gelsight_mini" / "calibs" / "640x480"


def default_xense_calib_dir(serial: str = "OG001512") -> Path:
    """Return the calibrated real XenseWS 400x700 Taxim directory for `serial` (`OG001512` or `OG000846`)."""
    from sensetwin.paths import ASSETS_DIR
    root = ASSETS_DIR / "tactile" / "xense_ws"
    return root / serial / "calibs" / "400x700"


def _calibration_file(directory: Path, name: str) -> Path:
    path = directory / name
    if not path.is_file():
        raise TaximCalibrationError(
            f"Taxim calibration file {name!r} not found at {directory}"
        )
    return path


def _resolve_device(device: str | torch.device) -> torch.device:
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Taxim requested CUDA device {resolved}, but CUDA is unavailable"
        )
    return resolved


def _optional_json(path: Path, label: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise TaximCalibrationError(
            f"failed to read Taxim {label} calibration at {path}"
        ) from exc


def _required_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        value["simulator"]
        value["sensor"]
        return value
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise TaximCalibrationError(
            f"failed to read Taxim params calibration at {path}"
        ) from exc


def _load_grid_array(path: Path) -> np.ndarray:
    try:
        return np.load(str(path)).astype(np.float32)
    except (OSError, ValueError) as exc:
        raise TaximCalibrationError(
            f"failed to read Taxim physical grid at {path}"
        ) from exc


def _fast_conv2d_fft(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """FFT-accelerated 2D correlation for arbitrary odd kernel sizes; input `(..., H, W)`, kernel `(KH, KW)`."""
    kh, kw = int(kernel.shape[-2]), int(kernel.shape[-1])
    kpy = int(x.shape[-2]) - kh
    kpx = int(x.shape[-1]) - kw
    kernel_padded = F.pad(kernel, (0, kpx, 0, kpy), mode="constant", value=0.0)
    x_ft = torch.fft.rfft2(x)
    k_ft = torch.fft.rfft2(kernel_padded)
    out = torch.fft.irfft2(x_ft * torch.conj(k_ft), s=(int(x.shape[-2]), int(x.shape[-1])))
    return out[..., : int(x.shape[-2]) - (kh - 1), : int(x.shape[-1]) - (kw - 1)]


def _gaussian_kernel1d(sigma: float, kernel_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    sigma = max(float(sigma), 1e-4)
    x = torch.linspace(-(kernel_size - 1) * 0.5, (kernel_size - 1) * 0.5, steps=kernel_size, device=device, dtype=dtype)
    pdf = torch.exp(-0.5 * (x / sigma).pow(2))
    return pdf / pdf.sum()


def _gaussian_blur_2d(img: torch.Tensor, sigma_wh: tuple[float, float]) -> torch.Tensor:
    """Separable/FFT 2D Gaussian blur matching TaximTorch's `sigma = (sigma_w, sigma_h)` convention."""
    sx = max(float(sigma_wh[0]), 0.15)
    sy = max(float(sigma_wh[1]), 0.15)
    eps = 1e-5
    kx = int(round(math.sqrt(max(0.0, -2.0 * math.log(min(0.999, eps * math.sqrt(2.0 * math.pi) * sx)))) * sx)) // 2 * 2 + 1
    ky = int(round(math.sqrt(max(0.0, -2.0 * math.log(min(0.999, eps * math.sqrt(2.0 * math.pi) * sy)))) * sy)) // 2 * 2 + 1
    kx = max(3, min(kx, int(img.shape[-1]) - 1 | 1))
    ky = max(3, min(ky, int(img.shape[-2]) - 1 | 1))
    if kx % 2 == 0:
        kx = max(3, kx - 1)
    if ky % 2 == 0:
        ky = max(3, ky - 1)

    px, py = (kx - 1) // 2, (ky - 1) // 2
    # Pad reflect only up to size - 1
    h_in, w_in = int(img.shape[-2]), int(img.shape[-1])
    pad_mode = "reflect" if (px < w_in and py < h_in) else "replicate"
    padded = F.pad(img, (px, px, py, py), mode=pad_mode)

    k1x = _gaussian_kernel1d(sx, kx, img.device, img.dtype)
    k1y = _gaussian_kernel1d(sy, ky, img.device, img.dtype)
    if max(kx, ky) >= 15:
        k2d = torch.outer(k1y, k1x)
        return _fast_conv2d_fft(padded, k2d)

    # Fast cuDNN-free separable 1D unfold convolution for small kernels
    out_w = (padded.unfold(-1, kx, 1) * k1x).sum(dim=-1)
    return (out_w.unfold(-2, ky, 1) * k1y).sum(dim=-1)


class TaximOpticalModel:
    """Calibrated GPU-Taxim photometric stereo optical tactile renderer."""

    def __init__(
        self,
        calib_dir: str | Path | None = None,
        *,
        bg_override_path: str | Path | None = None,
        use_clean_bg: bool = False,
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.calib_dir = Path(calib_dir) if calib_dir else default_gelsight_calib_dir()
        params_path = _calibration_file(self.calib_dir, "params.json")
        _calibration_file(self.calib_dir, "polycalib.npz")
        _calibration_file(self.calib_dir, "gelmap.npy")
        self.device = _resolve_device(device)

        params_raw = _required_json(params_path)
        self.sim_params: dict[str, Any] = params_raw["simulator"]
        self.sensor_params: dict[str, Any] = params_raw["sensor"]
        self.calib_w = int(self.sensor_params["w"])
        self.calib_h = int(self.sensor_params["h"])
        self.pixmm = float(self.sensor_params["pixmm"])
        self.num_bins = int(self.sensor_params["num_bins"])

        # Derive physical optical FOV directly from sensor calibration (`w * pixmm`, `h * pixmm`):
        #   - GelSight Mini 640x480 @ 0.0295 mm/px -> 18.88 x 14.16 mm
        #   - XenseWS       400x700 @ 0.04041 mm/px -> 16.16 x 28.29 mm (overridden identically by marker_calib.json)
        self.pad_w_mm: float = float(self.calib_w) * float(self.pixmm)
        self.pad_h_mm: float = float(self.calib_h) * float(self.pixmm)
        self.default_marker_grid: tuple[int, int] = (7, 9)
        self.dot_radius_rel: float = 0.0175
        self.k_normal: float = 0.55
        self.dot_opacity: float = 0.86
        self.mechanics: dict[str, Any] = {}
        self._physical_grid_norm_xy: torch.Tensor | None = None

        self._load_marker_calibration()
        self._load_mechanics_calibration()
        self._load_physical_grid()
        with torch.no_grad():
            self._load_photometric_calibration()
            f0 = self._load_background(
                bg_override_path, bool(use_clean_bg)
            )
            self.bg_proc_full = self._process_initial_frame(f0)

        self._bg_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._gel_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._feat_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _load_marker_calibration(self) -> None:
        path = self.calib_dir / "marker_calib.json"
        mk = _optional_json(path, "marker")
        if mk is None:
            return
        self._marker_grid(mk, path)
        self._marker_radius(mk)
        if "k_normal_mm_per_slope" in mk:
            self.k_normal = float(np.clip(
                float(mk["k_normal_mm_per_slope"]), 0.25, 0.85
            ))
        self.dot_opacity = 0.62

    def _marker_grid(self, mk: dict[str, Any], path: Path) -> None:
        grid = mk.get("nominal_grid_rows_cols")
        if grid is not None:
            if len(grid) != 2:
                raise TaximCalibrationError(
                    f"Taxim marker grid at {path} must have two values"
            )
            self.default_marker_grid = (int(grid[0]), int(grid[1]))

    def _marker_radius(self, mk: dict[str, Any]) -> None:
        if "median_dot_radius_px" in mk and "width" in mk:
            ratio = float(mk["median_dot_radius_px"]) / max(
                float(mk["width"]), 1.0
            )
            self.dot_radius_rel = float(np.clip(ratio, 0.005, 0.018))

    def _load_mechanics_calibration(self) -> None:
        path = self.calib_dir / "mechanics_calib.json"
        mechanics = _optional_json(path, "mechanics")
        if mechanics is None:
            return
        self.mechanics = mechanics
        self._apply_mechanics(mechanics)

    def _apply_mechanics(self, mechanics: dict[str, Any]) -> None:
        if "decoupled_k_normal_mm_per_slope" in mechanics:
            self.k_normal = float(np.clip(
                float(mechanics["decoupled_k_normal_mm_per_slope"]),
                0.25,
                1.15,
            ))
        if "physical_grid_20x11_median_radius_px" in mechanics:
            radius = float(mechanics["physical_grid_20x11_median_radius_px"])
            ratio = radius / max(float(self.calib_w), 1.0)
            self.dot_radius_rel = float(np.clip(ratio, 0.005, 0.016))

    def _load_physical_grid(self) -> None:
        path = self.calib_dir / "physical_grid_20x11_xy.npy"
        if not path.is_file():
            return
        gxy = _load_grid_array(path)
        if gxy.ndim != 3 or gxy.shape[-1] != 2:
            raise TaximCalibrationError(
                f"Taxim physical grid at {path} must have shape "
                f"(rows, cols, 2), got {gxy.shape}"
            )
        g_norm = np.stack(
            [gxy[..., 0] / float(self.calib_w),
             gxy[..., 1] / float(self.calib_h)],
            axis=-1,
        )
        self._physical_grid_norm_xy = torch.from_numpy(g_norm).to(self.device)
        self.default_marker_grid = (int(gxy.shape[0]), int(gxy.shape[1]))

    def _load_photometric_calibration(self) -> None:
        poly_path = _calibration_file(self.calib_dir, "polycalib.npz")
        gel_path = _calibration_file(self.calib_dir, "gelmap.npy")
        try:
            with np.load(str(poly_path)) as poly:
                gradients = np.stack(
                    [poly["grad_b"], poly["grad_g"], poly["grad_r"]],
                    axis=0,
                ) / 255.0
            gel_raw = torch.from_numpy(
                np.load(str(gel_path))
            ).float().to(self.device)
        except (OSError, ValueError, KeyError) as exc:
            raise TaximCalibrationError(
                "failed to load Taxim photometric calibration from "
                f"{self.calib_dir}"
            ) from exc
        self.poly_grad = torch.from_numpy(gradients).float().to(self.device)
        shape = (int(gel_raw.shape[0]), int(gel_raw.shape[1]))
        gel_sigma = self._rel_sigma("deform_final_sigma_rel", shape)
        gel_map = _gaussian_blur_2d(
            gel_raw.unsqueeze(0), gel_sigma
        )[0] * self.pixmm
        self.gel_map_shift = float(gel_map.max().item())
        self.gel_map_full_res = gel_map - self.gel_map_shift

    def _load_background(
        self,
        bg_override_path: str | Path | None,
        use_clean_bg: bool,
    ) -> torch.Tensor:
        if bg_override_path is not None:
            return self._override_background(Path(bg_override_path))
        clean_png = self.calib_dir / "0_clean.png"
        if use_clean_bg:
            return self._image_tensor(_calibration_file(
                self.calib_dir, clean_png.name
            ))
        return self._data_pack_background()

    def _override_background(self, path: Path) -> torch.Tensor:
        if not path.is_file():
            raise TaximCalibrationError(
                f"Taxim background override not found at {path}"
            )
        return self._image_tensor(path)

    def _data_pack_background(self) -> torch.Tensor:
        data_path = _calibration_file(self.calib_dir, "dataPack.npz")
        try:
            with np.load(str(data_path), allow_pickle=True) as pack:
                f0_rgb = pack["f0"][..., ::-1].copy().astype(np.float32)
        except (OSError, ValueError, KeyError) as exc:
            raise TaximCalibrationError(
                f"failed to read Taxim background at {data_path}"
            ) from exc
        return torch.from_numpy(f0_rgb / 255.0).permute(2, 0, 1).to(
            self.device
        )

    def _image_tensor(self, path: Path) -> torch.Tensor:
        try:
            image = Image.open(path).convert("RGB")
            array = np.asarray(image, dtype=np.float32) / 255.0
        except (OSError, ValueError) as exc:
            raise TaximCalibrationError(
                f"failed to read Taxim background image at {path}"
            ) from exc
        return torch.from_numpy(array).permute(2, 0, 1).to(self.device)

    def _rel_sigma(self, key: str, shape: tuple[int, int]) -> tuple[float, float]:
        val = self.sim_params[key]
        return (float(val[0]) * shape[1], float(val[1]) * shape[0])

    def _pyramid_sigmas(self, shape: tuple[int, int]) -> list[tuple[float, float]]:
        wx, hy = self.sim_params["deform_pyramid_sigma_rel"]
        return [(float(sx) * shape[1], float(sy) * shape[0]) for sx, sy in zip(wx, hy)]

    def _process_initial_frame(self, f0: torch.Tensor) -> torch.Tensor:
        sig = self._rel_sigma("initial_frame_sigma_rel", (int(f0.shape[1]), int(f0.shape[2])))
        f0_blur = _gaussian_blur_2d(f0, sig)
        d_i = torch.mean(f0_blur - f0, dim=0)
        fmp = float(self.sim_params["frame_mixing_percentage"])
        thresh = float(self.sim_params["diff_threshold"])
        return torch.where((d_i < thresh).unsqueeze(0), fmp * f0_blur + (1.0 - fmp) * f0, f0)

    def _get_bg(self, shape: tuple[int, int]) -> torch.Tensor:
        if shape not in self._bg_cache:
            self._bg_cache[shape] = F.interpolate(
                self.bg_proc_full.unsqueeze(0), size=shape, mode="bilinear", align_corners=False
            )[0]
        return self._bg_cache[shape]

    def _get_gel_map(self, shape: tuple[int, int]) -> torch.Tensor:
        if shape not in self._gel_cache:
            self._gel_cache[shape] = F.interpolate(
                self.gel_map_full_res.unsqueeze(0).unsqueeze(0), size=shape, mode="bilinear", align_corners=False
            )[0, 0]
        return self._gel_cache[shape]

    def _get_poly_features(self, shape: tuple[int, int]) -> torch.Tensor:
        if shape not in self._feat_cache:
            h, w = shape
            yy, xx = torch.meshgrid(
                torch.linspace(0.0, float(self.calib_h), h + 1, device=self.device)[:-1],
                torch.linspace(0.0, float(self.calib_w), w + 1, device=self.device)[:-1],
                indexing="ij",
            )
            xf = xx.reshape(-1)
            yf = yy.reshape(-1)
            self._feat_cache[shape] = torch.stack(
                [xf * xf, yf * yf, xf * yf, xf, yf, torch.ones_like(xf)], dim=-1
            )  # (H*W, 6)
        return self._feat_cache[shape]

    def _deform_gel(self, height_map_mm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Multi-scale Gaussian pyramid soft elastomer deformation matching TaximTorch."""
        shape = (int(height_map_mm.shape[1]), int(height_map_mm.shape[2]))
        gel_rest = self._get_gel_map(shape).unsqueeze(0)  # (1, H, W)
        press_depth = (-height_map_mm.amin(dim=(-2, -1))).clamp(min=0.0)  # (B,)

        contact_mask = height_map_mm < 0.0
        joined = torch.minimum(height_map_mm, gel_rest)
        contact_scale = float(self.sim_params["contact_scale"])
        inner_mask = (joined - gel_rest < -press_depth[:, None, None] * contact_scale) & contact_mask

        hm = joined
        for sigma in self._pyramid_sigmas(shape):
            hm = _gaussian_blur_2d(hm, sigma)
            hm = torch.where(inner_mask, joined, hm)
        hm = _gaussian_blur_2d(hm, self._rel_sigma("deform_final_sigma_rel", shape))
        return hm, inner_mask

    def _generate_normals(self, height_px: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = int(height_px.shape[-2]), int(height_px.shape[-1])
        top = height_px[..., 0 : h - 2, 1 : w - 1]
        bot = height_px[..., 2:h, 1 : w - 1]
        left = height_px[..., 1 : h - 1, 0 : w - 2]
        right = height_px[..., 1 : h - 1, 2:w]
        dzdx = (bot - top) * 0.5
        dzdy = (right - left) * 0.5

        dzdx_norm = dzdx * (float(h) / float(self.calib_h))
        dzdy_norm = dzdy * (float(w) / float(self.calib_w))

        mag_tan = torch.sqrt(dzdx_norm * dzdx_norm + dzdy_norm * dzdy_norm)
        grad_mag = torch.arctan(mag_tan)
        grad_dir = torch.zeros_like(mag_tan)
        valid = mag_tan > 1e-8
        grad_dir[valid] = torch.arctan2(dzdx_norm[valid] / mag_tan[valid], dzdy_norm[valid] / mag_tan[valid])

        grad_mag = F.pad(grad_mag, (1, 1, 1, 1), mode="replicate")
        grad_dir = F.pad(grad_dir, (1, 1, 1, 1), mode="replicate")
        return grad_mag, grad_dir

    def _smooth_vbd_coat(self, height_map_mm: torch.Tensor, sigma_px: float = 2.0) -> torch.Tensor:
        """Light C2 anti-aliasing filter for piecewise-linear FEM coat triangle raycasts (cuDNN-free)."""
        if sigma_px <= 0.0:
            return height_map_mm
        radius = max(1, int(math.ceil(2.5 * sigma_px)))
        ksize = 2 * radius + 1
        coords = torch.arange(-radius, radius + 1, device=height_map_mm.device, dtype=torch.float32)
        k1d = torch.exp(-0.5 * (coords / sigma_px) ** 2)
        k1d = k1d / k1d.sum()
        # Separable 1D Gaussian blur via unfold + matmul (avoids cuDNN sublibrary conflicts under OVRTX)
        x = F.pad(height_map_mm.unsqueeze(1), (radius, radius, 0, 0), mode="replicate").squeeze(1)
        x = torch.matmul(x.unfold(-1, ksize, 1), k1d)
        x = F.pad(x.unsqueeze(1), (0, 0, radius, radius), mode="replicate").squeeze(1)
        x = torch.matmul(x.unfold(-2, ksize, 1), k1d)
        return torch.clamp(x, max=0.0)

    @torch.no_grad()
    def render_batch(
        self,
        indent_mm: np.ndarray | torch.Tensor,
        *,
        draw_markers: bool = True,
        marker_grid: tuple[int, int] | None = None,
        shear_xy_mm: np.ndarray | None = None,
        pre_deformed: bool = False,
        explicit_marker_flow_mm: np.ndarray | torch.Tensor | None = None,
        return_deformed: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """Render calibrated optical tactile RGB from positive indentation depth `[mm]` `(B, H, W)`.

        Args:
            indent_mm: Non-negative indentation depth [mm], shape `(B, H, W)` (`0` = rest, `> 0` = pressed).
            draw_markers: Whether to composite realistic antialiased circular gelpad markers.
            marker_grid: Optional `(rows, cols)` marker layout (defaults to sensor's calibrated grid:
                `(7, 9)` for GelSight Mini, `(20, 11)` for XenseWS).
            shear_xy_mm: Optional `(B, 2)` tangential slip offset [mm] to modulate shear marker displacement.
            return_deformed: Whether to download the deformed indent
                diagnostic.

        Returns:
            `(rgb_uint8 (B, H, W, 3), deformed_indent_mm (B, H, W), marker_flow_mm (B, rows, cols, 2))`
        """
        if isinstance(indent_mm, np.ndarray):
            ind_t = torch.from_numpy(indent_mm).to(self.device, dtype=torch.float32)
        else:
            ind_t = indent_mm.to(self.device, dtype=torch.float32)
        if ind_t.ndim == 2:
            ind_t = ind_t.unsqueeze(0)

        bsz, h, w = int(ind_t.shape[0]), int(ind_t.shape[1]), int(ind_t.shape[2])
        shape = (h, w)
        bg = self._get_bg(shape)  # (3, H, W)
        gel_rest = self._get_gel_map(shape)  # (H, W)

        # Taxim height_map convention: <= 0 means pressed into gel
        height_map_mm = -ind_t.clamp(min=0.0)
        has_contact = (ind_t.amax(dim=(-2, -1)) > 1e-4)  # (B,)

        deformed_gel = gel_rest.unsqueeze(0).expand(bsz, h, w).clone()
        sim_img = bg.unsqueeze(0).expand(bsz, 3, h, w).clone()

        if bool(has_contact.any().item()):
            idx_c = torch.where(has_contact)[0]
            if pre_deformed:
                # Depth already comes from physically deformed Newton VBD elastomer coat;
                # apply only light anti-aliasing to remove linear tet-triangle facet creases.
                def_c = self._smooth_vbd_coat(height_map_mm[idx_c], sigma_px=2.0)
            else:
                def_c, _ = self._deform_gel(height_map_mm[idx_c])
            deformed_gel[idx_c] = def_c

            def_px = def_c / self.pixmm
            grad_mag, grad_dir = self._generate_normals(-def_px)

            x_binr = (0.5 * math.pi) / (self.num_bins - 1)
            y_binr = (2.0 * math.pi) / (self.num_bins - 1)
            # Continuous bilinear LUT interpolation over (grad_mag, grad_dir) — eliminates
            # the 0.726-deg floor-quantization deadzone on gentle/flat elastomer contact gradients.
            u_mag = (grad_mag / x_binr).clamp(0.0, float(self.num_bins - 1))
            u_dir = ((grad_dir + math.pi) / y_binr).clamp(0.0, float(self.num_bins - 1))

            m0 = torch.floor(u_mag).long().clamp(0, self.num_bins - 2)
            m1 = m0 + 1
            wm = (u_mag - m0.float()).unsqueeze(0).unsqueeze(-1)  # (1, Bc, H, W, 1)

            d0 = torch.floor(u_dir).long().clamp(0, self.num_bins - 2)
            d1 = d0 + 1
            wd = (u_dir - d0.float()).unsqueeze(0).unsqueeze(-1)  # (1, Bc, H, W, 1)

            p00 = self.poly_grad[:, m0, d0]
            p01 = self.poly_grad[:, m0, d1]
            p10 = self.poly_grad[:, m1, d0]
            p11 = self.poly_grad[:, m1, d1]
            params_grid = (
                (1.0 - wm) * ((1.0 - wd) * p00 + wd * p01)
                + wm * ((1.0 - wd) * p10 + wd * p11)
            )
            # params_grid: (3, Bc, H, W, 6) -> (Bc, 3, H*W, 6)
            params = params_grid.transpose(0, 1).reshape(len(idx_c), 3, h * w, 6)
            feats = self._get_poly_features(shape).view(1, 1, h * w, 6)
            residual = (params * feats).sum(dim=-1).view(len(idx_c), 3, h, w)
            sim_img[idx_c] = (residual + bg.unsqueeze(0)).clamp(0.0, 1.0)

        deformed_indent = (-deformed_gel).clamp(min=0.0)  # (B, H, W) in mm

        # Compute realistic FOTS-like radial + shear marker displacement and render antialiased dots
        grid_rc = self.default_marker_grid if marker_grid is None else marker_grid
        rows, cols = int(grid_rc[0]), int(grid_rc[1])
        flow_mm = np.zeros((bsz, rows, cols, 2), dtype=np.float32)

        if draw_markers:
            gy = torch.zeros_like(deformed_indent)
            gx = torch.zeros_like(deformed_indent)
            gy[:, 1:-1, :] = (deformed_indent[:, 2:, :] - deformed_indent[:, :-2, :]) * 0.5
            gx[:, :, 1:-1] = (deformed_indent[:, :, 2:] - deformed_indent[:, :, :-2]) * 0.5
            px_w_mm = self.pad_w_mm / max(w, 1)
            px_h_mm = self.pad_h_mm / max(h, 1)
            slope_x = gx / px_w_mm
            slope_y = gy / px_h_mm

            if (
                self._physical_grid_norm_xy is not None
                and int(self._physical_grid_norm_xy.shape[0]) == rows
                and int(self._physical_grid_norm_xy.shape[1]) == cols
            ):
                mx0 = self._physical_grid_norm_xy[..., 0] * float(w)
                my0 = self._physical_grid_norm_xy[..., 1] * float(h)
            else:
                margin_y = 0.055 if rows >= 14 else 0.175
                margin_x = 0.075 if cols >= 10 else 0.165
                ys = torch.linspace(margin_y * h, (1.0 - margin_y) * h, rows, device=self.device)
                xs = torch.linspace(margin_x * w, (1.0 - margin_x) * w, cols, device=self.device)
                my0, mx0 = torch.meshgrid(ys, xs, indexing="ij")  # (rows, cols)
            iy = my0.round().long().clamp(0, h - 1)
            ix = mx0.round().long().clamp(0, w - 1)

            if explicit_marker_flow_mm is not None:
                # True 3D VBD FEM barycentric marker displacement field (B, rows, cols, 2) [mm]
                ef = torch.as_tensor(explicit_marker_flow_mm, device=self.device, dtype=torch.float32)
                if ef.ndim == 3:
                    ef = ef.unsqueeze(0)
                if tuple(ef.shape) != (bsz, rows, cols, 2):
                    raise ValueError(
                        f"explicit_marker_flow_mm shape {tuple(ef.shape)} != expected {(bsz, rows, cols, 2)}"
                    )
                if not pre_deformed:
                    # Hybrid shapes + coarse 2-layer P1 VBD tet mesh: unlock P1 shear locking (1.85x)
                    # and restore missing nu:0.40->0.495 incompressible subgrid Poisson lateral bulge.
                    bulge_u = -slope_x[:, iy, ix] * (0.72 * self.k_normal)
                    bulge_v = -slope_y[:, iy, ix] * (0.72 * self.k_normal)
                    du_mm = (1.85 * ef[..., 0] + bulge_u).clamp(-2.8, 2.8)
                    dv_mm = (1.85 * ef[..., 1] + bulge_v).clamp(-2.8, 2.8)
                else:
                    du_mm = ef[..., 0].clamp(-2.8, 2.8)
                    dv_mm = ef[..., 1].clamp(-2.8, 2.8)
            else:
                du_mm = -slope_x[:, iy, ix] * self.k_normal  # (B, rows, cols)
                dv_mm = -slope_y[:, iy, ix] * self.k_normal
                if shear_xy_mm is not None:
                    sh = torch.as_tensor(shear_xy_mm, device=self.device, dtype=torch.float32).view(bsz, 2)
                    c_w = (deformed_indent[:, iy, ix] / 0.35).clamp(0.0, 1.0)
                    du_mm = du_mm + sh[:, 0:1, None] * c_w
                    dv_mm = dv_mm + sh[:, 1:2, None] * c_w
                du_mm = du_mm.clamp(-1.8, 1.8)
                dv_mm = dv_mm.clamp(-1.8, 1.8)
            flow_mm = torch.stack([du_mm, dv_mm], dim=-1).cpu().numpy().astype(np.float32)

            # Chunked antialiased sub-pixel circular dot rendering on GPU (low VRAM even for 220 Xense dots @ 700x400!)
            mx = mx0.unsqueeze(0) + du_mm / px_w_mm
            my = my0.unsqueeze(0) + dv_mm / px_h_mm
            radius_px = max(1.05, self.dot_radius_rel * float(w))
            soft_px = max(0.55, 0.32 * radius_px)

            grid_y = torch.arange(h, device=self.device, dtype=torch.float32).view(1, h, 1, 1)
            grid_x = torch.arange(w, device=self.device, dtype=torch.float32).view(1, 1, w, 1)
            m_tot = rows * cols
            mx_f = mx.reshape(bsz, 1, 1, m_tot)
            my_f = my.reshape(bsz, 1, 1, m_tot)
            min_dist2 = torch.full((bsz, h, w), 1e9, device=self.device, dtype=torch.float32)
            chunk = 32
            for s in range(0, m_tot, chunk):
                d2 = (grid_x - mx_f[..., s : s + chunk]).pow(2) + (grid_y - my_f[..., s : s + chunk]).pow(2)
                min_dist2 = torch.minimum(min_dist2, d2.amin(dim=-1))
            min_dist = torch.sqrt(min_dist2 + 1e-8)
            dot_alpha = torch.clamp((radius_px + 0.5 * soft_px - min_dist) / soft_px, 0.0, 1.0) * self.dot_opacity
            dc_rgb = [0.11, 0.12, 0.14] if rows >= 14 else [0.065, 0.075, 0.085]
            dot_color = torch.tensor(dc_rgb, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
            sim_img = sim_img * (1.0 - dot_alpha.unsqueeze(1)) + dot_color * dot_alpha.unsqueeze(1)

        rgb_u8 = (sim_img.clamp(0.0, 1.0).permute(0, 2, 3, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
        def_mm_np = (
            deformed_indent.cpu().numpy().astype(np.float32)
            if return_deformed
            else None
        )
        return rgb_u8, def_mm_np, flow_mm


@lru_cache(maxsize=12)
def get_cached_taxim_model(
    calib_dir: str = "",
    bg_override_path: str = "",
    use_clean_bg: bool = False,
    device: str = "cuda:0",
) -> TaximOpticalModel:
    """Return a shared calibrated model, failing when calibration is absent."""
    cdir = Path(calib_dir) if calib_dir else default_gelsight_calib_dir()
    if not (cdir / "polycalib.npz").is_file():
        raise TaximCalibrationError(
            f"Taxim calibration file 'polycalib.npz' not found at {cdir}"
        )
    return TaximOpticalModel(
        calib_dir=cdir,
        bg_override_path=bg_override_path or None,
        use_clean_bg=bool(use_clean_bg),
        device=device,
    )
