"""Fixed-mask Taxim shading and marker composition over persistent scratch."""

from __future__ import annotations

import math
from typing import Any

import torch

from sensetwin.sensors.tactile.taxim_workspace import TaximWorkspace


def prepare_surface(
    model: Any, indent: torch.Tensor, *, pre_deformed: bool,
    workspace: TaximWorkspace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return contact height, deformed indent and the unshaded image."""
    batch, height, width = workspace.shape
    torch.mul(indent.clamp(min=0.0), -1.0, out=workspace.height_map)
    contact = indent.amax(dim=(-2, -1)) > 1e-4
    rest = model._get_gel_map((height, width)).unsqueeze(0)
    if pre_deformed:
        deformed = model._smooth_vbd_coat(workspace.height_map, sigma_px=2.0)
    else:
        deformed, _inner = model._deform_gel(workspace.height_map)
    torch.where(
        contact[:, None, None], deformed, rest,
        out=workspace.deformed_gel,
    )
    torch.neg(workspace.deformed_gel, out=workspace.deformed_indent)
    workspace.deformed_indent.clamp_(min=0.0)
    background = model._get_bg((height, width)).unsqueeze(0)
    workspace.sim_img.copy_(background.expand(batch, 3, height, width))
    return workspace.height_map, workspace.deformed_indent, contact


def shade_surface(
    model: Any, workspace: TaximWorkspace, contact: torch.Tensor,
) -> None:
    """Interpolate calibrated photometric stereo without host decisions."""
    batch, height, width = workspace.shape
    mag, direction = model._generate_normals(
        -workspace.deformed_gel / model.pixmm,
    )
    workspace.grad_mag.copy_(mag)
    workspace.grad_dir.copy_(direction)
    mag_bin = (0.5 * math.pi) / (model.num_bins - 1)
    dir_bin = (2.0 * math.pi) / (model.num_bins - 1)
    torch.div(workspace.grad_mag, mag_bin, out=workspace.u_mag)
    workspace.u_mag.clamp_(0.0, float(model.num_bins - 1))
    torch.add(workspace.grad_dir, math.pi, out=workspace.u_dir)
    workspace.u_dir.div_(dir_bin).clamp_(0.0, float(model.num_bins - 1))
    m0 = torch.floor(workspace.u_mag).long().clamp(0, model.num_bins - 2)
    m1 = m0 + 1
    wm = (workspace.u_mag - m0.float()).unsqueeze(0).unsqueeze(-1)
    d0 = torch.floor(workspace.u_dir).long().clamp(0, model.num_bins - 2)
    d1 = d0 + 1
    wd = (workspace.u_dir - d0.float()).unsqueeze(0).unsqueeze(-1)
    params_grid = interpolate_lut(
        model.poly_grad, m0, m1, d0, d1, wm, wd,
    )
    params = params_grid.transpose(0, 1).reshape(batch, 3, height * width, 6)
    features = model._get_poly_features((height, width)).view(1, 1, -1, 6)
    residual = (params * features).sum(dim=-1).view(batch, 3, height, width)
    background = model._get_bg((height, width)).unsqueeze(0)
    shaded = (residual + background).clamp(0.0, 1.0)
    torch.where(
        contact[:, None, None, None], shaded, background,
        out=workspace.sim_img,
    )


def interpolate_lut(
    poly: torch.Tensor, m0: torch.Tensor, m1: torch.Tensor,
    d0: torch.Tensor, d1: torch.Tensor,
    wm: torch.Tensor, wd: torch.Tensor,
) -> torch.Tensor:
    """Bilinearly interpolate the four calibrated LUT corners."""
    p00 = poly[:, m0, d0]
    p01 = poly[:, m0, d1]
    p10 = poly[:, m1, d0]
    p11 = poly[:, m1, d1]
    return (1.0 - wm) * ((1.0 - wd) * p00 + wd * p01) + wm * (
        (1.0 - wd) * p10 + wd * p11
    )


def marker_flow(
    model: Any, workspace: TaximWorkspace, *, grid_rc: tuple[int, int],
    explicit: torch.Tensor | None, shear: torch.Tensor | None,
    pre_deformed: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Compute FEM flow with the established shear factor and bulge."""
    _, height, width = workspace.shape
    workspace.grad_mag.zero_()
    workspace.grad_dir.zero_()
    gy = workspace.grad_mag[:, 1:-1, :]
    gx = workspace.grad_dir[:, :, 1:-1]
    gy.copy_((
        workspace.deformed_indent[:, 2:, :]
        - workspace.deformed_indent[:, :-2, :]
    ) * 0.5)
    gx.copy_((
        workspace.deformed_indent[:, :, 2:]
        - workspace.deformed_indent[:, :, :-2]
    ) * 0.5)
    px_w = model.pad_w_mm / max(width, 1)
    px_h = model.pad_h_mm / max(height, 1)
    slope_x = workspace.slope_x.copy_(workspace.grad_dir / px_w)
    slope_y = workspace.slope_y.copy_(workspace.grad_mag / px_h)
    mx0, my0 = marker_centers(model, grid_rc, height, width)
    iy = my0.round().long().clamp(0, height - 1)
    ix = mx0.round().long().clamp(0, width - 1)
    du, dv = flow_components(
        model, workspace, slope_x, slope_y, iy, ix,
        explicit=explicit, shear=shear, pre_deformed=pre_deformed,
    )
    torch.stack((du, dv), dim=-1, out=workspace.flow)
    return workspace.flow, mx0, my0, px_w, px_h


def marker_centers(
    model: Any, grid_rc: tuple[int, int], height: int, width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return calibrated or nominal marker centers in pixel coordinates."""
    rows, cols = grid_rc
    physical = model._physical_grid_norm_xy
    if physical is not None and tuple(physical.shape[:2]) == grid_rc:
        return physical[..., 0] * width, physical[..., 1] * height
    margin_y, margin_x = nominal_margins(rows, cols)
    ys = torch.linspace(
        margin_y * height, (1.0 - margin_y) * height,
        rows, device=model.device,
    )
    xs = torch.linspace(
        margin_x * width, (1.0 - margin_x) * width,
        cols, device=model.device,
    )
    return torch.meshgrid(ys, xs, indexing="ij")


def nominal_margins(rows: int, cols: int) -> tuple[float, float]:
    """Return the calibrated small-dot or FOTS marker margins."""
    return (0.055 if rows >= 14 else 0.175,
            0.075 if cols >= 10 else 0.165)


def flow_components(
    model: Any, workspace: TaximWorkspace,
    slope_x: torch.Tensor, slope_y: torch.Tensor,
    iy: torch.Tensor, ix: torch.Tensor, *, explicit: torch.Tensor | None,
    shear: torch.Tensor | None, pre_deformed: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve explicit FEM flow, calibrated bulge or geometric flow."""
    if explicit is not None:
        return explicit_flow(
            explicit, slope_x, slope_y, iy, ix,
            model=model, batch=workspace.shape[0], pre_deformed=pre_deformed,
        )
    return nominal_flow(
        model, workspace, slope_x, slope_y, iy, ix, shear=shear,
    )


def explicit_flow(
    explicit: torch.Tensor, slope_x: torch.Tensor,
    slope_y: torch.Tensor, iy: torch.Tensor, ix: torch.Tensor, *,
    model: Any, batch: int, pre_deformed: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply pass-through VBD flow or 1.85x FEM shear plus bulge."""
    expected = (batch, *iy.shape, 2)
    if tuple(explicit.shape) != expected:
        raise ValueError(
            f"explicit_marker_flow_mm shape {tuple(explicit.shape)} "
            f"!= expected {expected}"
        )
    if pre_deformed:
        return (
            explicit[..., 0].clamp(-2.8, 2.8),
            explicit[..., 1].clamp(-2.8, 2.8),
        )
    du = 1.85 * explicit[..., 0] - slope_x[:, iy, ix] * (0.72 * model.k_normal)
    dv = 1.85 * explicit[..., 1] - slope_y[:, iy, ix] * (0.72 * model.k_normal)
    return du.clamp(-2.8, 2.8), dv.clamp(-2.8, 2.8)


def nominal_flow(
    model: Any, workspace: TaximWorkspace,
    slope_x: torch.Tensor, slope_y: torch.Tensor,
    iy: torch.Tensor, ix: torch.Tensor, *, shear: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve geometric marker flow with optional tangential slip."""
    du = -slope_x[:, iy, ix] * model.k_normal
    dv = -slope_y[:, iy, ix] * model.k_normal
    if shear is not None:
        weight = (workspace.deformed_indent[:, iy, ix] / 0.35).clamp(0.0, 1.0)
        du = du + shear[:, 0:1, None] * weight
        dv = dv + shear[:, 1:2, None] * weight
    return du.clamp(-1.8, 1.8), dv.clamp(-1.8, 1.8)


def composite_markers(
    model: Any, workspace: TaximWorkspace,
    mx0: torch.Tensor, my0: torch.Tensor,
    px_w: float, px_h: float, rows: int,
) -> None:
    """Composite antialiased dots in marker chunks over persistent scratch."""
    batch, height, width = workspace.shape
    mx = mx0.unsqueeze(0) + workspace.flow[..., 0] / px_w
    my = my0.unsqueeze(0) + workspace.flow[..., 1] / px_h
    radius = max(1.05, model.dot_radius_rel * float(width))
    soft = max(0.55, 0.32 * radius)
    grid_y = torch.arange(height, device=model.device).view(1, height, 1, 1)
    grid_x = torch.arange(width, device=model.device).view(1, 1, width, 1)
    count = rows * workspace.flow.shape[2]
    workspace.min_dist2.fill_(1e9)
    for start in range(0, count, 32):
        stop = start + 32
        dx = grid_x - mx.reshape(batch, 1, 1, count)[..., start:stop]
        dy = grid_y - my.reshape(batch, 1, 1, count)[..., start:stop]
        torch.minimum(
            workspace.min_dist2, (dx.pow(2) + dy.pow(2)).amin(dim=-1),
            out=workspace.min_dist2,
        )
    torch.sqrt(workspace.min_dist2 + 1e-8, out=workspace.min_dist)
    torch.sub(radius + 0.5 * soft, workspace.min_dist, out=workspace.dot_alpha)
    workspace.dot_alpha.div_(soft).clamp_(0.0, 1.0).mul_(model.dot_opacity)
    color = [0.11, 0.12, 0.14] if rows >= 14 else [0.065, 0.075, 0.085]
    dot_color = torch.tensor(color, device=model.device).view(1, 3, 1, 1)
    alpha = workspace.dot_alpha.unsqueeze(1)
    torch.mul(dot_color, alpha, out=workspace.dot_rgb)
    workspace.sim_img.mul_(1.0 - alpha).add_(workspace.dot_rgb)


def render_into(
    model: Any, indent: torch.Tensor, workspace: TaximWorkspace, *,
    draw_markers: bool, marker_grid: tuple[int, int] | None,
    shear_xy_mm: torch.Tensor | None, pre_deformed: bool,
    explicit_marker_flow_mm: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Render into workspace and return image, deformed indent and flow."""
    _height, deformed, contact = prepare_surface(
        model, indent, pre_deformed=pre_deformed, workspace=workspace,
    )
    shade_surface(model, workspace, contact)
    grid_rc = model.default_marker_grid if marker_grid is None else marker_grid
    rows, cols = map(int, grid_rc)
    flow = workspace.flow
    if draw_markers:
        flow, mx0, my0, px_w, px_h = marker_flow(
            model, workspace, grid_rc=grid_rc,
            explicit=explicit_marker_flow_mm,
            shear=shear_xy_mm, pre_deformed=pre_deformed,
        )
        composite_markers(model, workspace, mx0, my0, px_w, px_h, rows)
    else:
        flow.zero_()
    return workspace.sim_img, deformed, flow
