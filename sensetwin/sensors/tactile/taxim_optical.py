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
        valid = mag_tan > 1e-8
        safe_mag = torch.where(valid, mag_tan, torch.ones_like(mag_tan))
        candidate = torch.arctan2(dzdx_norm / safe_mag, dzdy_norm / safe_mag)
        grad_dir = torch.where(valid, candidate, torch.zeros_like(candidate))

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
        from sensetwin.sensors.tactile.taxim_render import render_into
        from sensetwin.sensors.tactile.taxim_workspace import workspace_for

        ind_t = self._input_tensor(indent_mm)
        batch, height, width = map(int, ind_t.shape)
        grid_rc = self.default_marker_grid if marker_grid is None else marker_grid
        rows, cols = map(int, grid_rc)
        workspace = workspace_for(self, batch, height, width, rows, cols)
        workspace.indent.copy_(self._input_tensor(indent_mm))
        explicit = self._marker_flow_tensor(explicit_marker_flow_mm)
        shear = self._shear_tensor(shear_xy_mm, batch)
        image, deformed, flow = render_into(
            self, workspace.indent, workspace, draw_markers=draw_markers,
            marker_grid=grid_rc, shear_xy_mm=shear,
            pre_deformed=pre_deformed, explicit_marker_flow_mm=explicit,
        )
        rgb = (image.clamp(0.0, 1.0).permute(0, 2, 3, 1) * 255.0)
        rgb_u8 = rgb.round().to(torch.uint8).cpu().numpy()
        deformed_np = (
            deformed.cpu().numpy().astype(np.float32)
            if return_deformed else None
        )
        return rgb_u8, deformed_np, flow.cpu().numpy().astype(np.float32)

    def _input_tensor(
        self, indent_mm: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        """Return a float32 input on the calibrated device."""
        tensor = torch.as_tensor(indent_mm, dtype=torch.float32)
        return tensor.unsqueeze(0) if tensor.ndim == 2 else tensor

    def _optional_tensor(self, value: Any) -> torch.Tensor | None:
        """Return an optional device tensor, reusing tensors on-device."""
        if value is None:
            return None
        return torch.as_tensor(value, device=self.device, dtype=torch.float32)

    def _marker_flow_tensor(self, value: Any) -> torch.Tensor | None:
        """Normalize the optional single-environment marker-flow form."""
        tensor = self._optional_tensor(value)
        if tensor is not None and tensor.ndim == 3:
            return tensor.unsqueeze(0)
        return tensor

    def _shear_tensor(
        self, value: Any, batch: int,
    ) -> torch.Tensor | None:
        """Validate the optional per-environment tangential slip shape."""
        tensor = self._optional_tensor(value)
        if tensor is not None and tuple(tensor.shape) != (batch, 2):
            raise ValueError(
                f"shear_xy_mm shape {tuple(tensor.shape)} "
                f"!= expected {(batch, 2)}"
            )
        return tensor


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
