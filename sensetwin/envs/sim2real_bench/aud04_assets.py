"""Build the A04 spatula, patty, riser and rest meshes."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .mesh_kit import ASSET_OUT_DIR, MeshAsset, bind_pbr_material
from .sim26_common import add_vis_cylinder
from .tac_01_fragile_chip import _plate

TASK_ID = "aud_04_spatula_scrape"
HIDDEN_PADS_MM = (8.0, 0.0, 12.0, 4.0)
BLADE_Z_OFFSET = -0.0460
BLADE_TIP_X = 0.144
HANDLE_REST_Z = 0.050


def _beech_patty_texture() -> Path:
    ASSET_OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = ASSET_OUT_DIR / "aud04_beech_patty_512.png"
    if path.is_file():
        return path
    rng = np.random.default_rng(4041)
    n = 512
    y, x = np.mgrid[-1 : 1 : complex(n), -1 : 1 : complex(n)]
    grain = gaussian_filter(rng.standard_normal((n, n)), (1.8, 22.0))
    grain = (grain - grain.mean()) / (grain.std() + 1e-8)
    fleck = gaussian_filter(rng.standard_normal((n, n)), (0.9, 5.5))
    base = np.array([212.0, 174.0, 126.0])[None, None, :]
    rgb = base + 8.5 * grain[..., None] + 4.0 * fleck[..., None]
    tmp = path.with_suffix(f".{os.getpid()}.png")
    Image.fromarray(np.uint8(np.clip(rgb, 0, 255))).save(tmp)
    os.replace(tmp, path)
    return path


def _pad(vid, pad_h):
    pad = MeshAsset(f"HiddenSiliconePad_v{vid}", kinematic=True)
    m_sil = pad.mat("black_silicone", (0.09, 0.095, 0.10), roughness=0.92)
    add_vis_cylinder(
        pad,
        "pad_disc",
        (0.0, 0.0, 0.5 * pad_h),
        0.083,
        pad_h,
        m_sil,
        bevel=0.0004,
    )
    pad.add_col_cylinder("col_pad", (0.0, 0.0, 0.5 * pad_h), 0.083, pad_h)
    return pad.export(f"aud04_hidden_pad_v{vid}")


def _patty():
    pt = MeshAsset("BeechThinPatty", mass_kg=0.026)
    pt.set_friction(0.62, 0.50, 0.0)
    m_beech = bind_pbr_material(
        pt.stage,
        f"{pt.mat_root}/Beech",
        (0.72, 0.55, 0.36),
        texture_file=_beech_patty_texture(),
        roughness=0.72,
    )
    # The turned beech disc has a recessed underside around an integral
    # circular foot. Both the rest surface and the lip are collision geometry.
    r_p, h_p = 0.022, 0.0082
    prof_p = [
        (0.0, 0.0),
        (0.0075, 0.0),
        (0.0085, 0.0010),
        (0.0085, 0.0052),
        (0.0185, 0.0052),
        (r_p, 0.0061),
        (r_p, h_p - 0.0008),
        (r_p - 0.0008, h_p),
        (0.0, h_p),
    ]
    pt.add_lathe("patty_vis", prof_p, m_beech, segments=48)
    pt.add_col_cylinder("foot", (0, 0, 0.0026), 0.0081, 0.0052)
    pt.add_col_cylinder("lower_face", (0, 0, 0.00565), 0.0185, 0.0009)
    pt.add_col_cylinder("edge", (0, 0, 0.00715), r_p, 0.0021)
    return pt.export("aud04_beech_patty_v34")


def _spatula_handle(sp, m_walnut, m_rivet):
    sp.add_beveled_box(
        "handle_wood",
        (0.0, 0.0, 0.0),
        (0.088, 0.022, 0.014),
        m_walnut,
        bevel=0.0022,
    )
    sp.add_col_box("col_handle", (0.0, 0.0, 0.0), (0.088, 0.022, 0.014))
    for bx_g, btag in ((-0.0142, "rear"), (+0.0142, "front")):
        sp.add_beveled_box(
            f"bolster_{btag}",
            (bx_g, 0.0, 0.0),
            (0.0052, 0.038, 0.030),
            m_walnut,
            bevel=0.0012,
        )
        sp.add_col_box(
            f"col_bolster_{btag}", (bx_g, 0.0, 0.0), (0.0052, 0.038, 0.030)
        )
    for rx, label in ((-0.026, "a"), (+0.026, "b")):
        add_vis_cylinder(
            sp,
            f"rivet_{label}",
            (rx, 0.0, 0.0),
            0.0026,
            0.0146,
            m_rivet,
        )


def _spatula():
    sp = MeshAsset("ThinSteelSpatula", mass_kg=0.062)
    sp.set_friction(0.08, 0.06, 0.0)
    m_steel = sp.mat(
        "brushed_304_steel", (0.77, 0.79, 0.82), roughness=0.27, metallic=0.91
    )
    m_walnut = sp.mat("wood_handle", (0.36, 0.23, 0.14), roughness=0.64)
    m_rivet = sp.mat(
        "brass_rivet", (0.82, 0.70, 0.42), roughness=0.32, metallic=0.88
    )

    _spatula_handle(sp, m_walnut, m_rivet)

    sp.add_beveled_box(
        "tang_upper",
        (0.071, 0.0, 0.0),
        (0.056, 0.016, 0.0034),
        m_steel,
        bevel=0.0008,
    )
    sp.add_col_box("col_tang_upper", (0.071, 0.0, 0.0), (0.054, 0.016, 0.0034))
    sp.add_beveled_box(
        "tang_drop",
        (0.098, 0.0, -0.0225),
        (0.0030, 0.036, 0.046),
        m_steel,
        bevel=0.0008,
    )
    sp.add_beveled_box(
        "rear_lip",
        (0.098, 0.0, BLADE_Z_OFFSET + 0.0120),
        (0.0026, 0.060, 0.023),
        m_steel,
        bevel=0.0004,
    )
    sp.add_col_box(
        "col_rear_lip",
        (0.098, 0.0, BLADE_Z_OFFSET + 0.0185),
        (0.0030, 0.060, 0.036),
    )
    # Shallow side lips retain the disc during carry. An open front section
    # gives the bevel room to climb onto the continuous steel blade.
    for sy, side in ((-0.031, "r"), (0.031, "l")):
        center = (0.113, sy, BLADE_Z_OFFSET + 0.0032)
        size = (0.030, 0.0018, 0.0058)
        sp.add_beveled_box(
            f"blade_side_{side}", center, size, m_steel, bevel=0.0004
        )
        sp.add_col_box(f"col_side_{side}", center, size)
    # The two sides of the slotted turner slide under the recessed underside
    # while the central slot clears the foot. The solid heel supports the load.
    blade_z = BLADE_Z_OFFSET + 0.00023
    for label, cx, cy, dx, dy in (
        ("heel", 0.104, 0.0, 0.012, 0.064),
        ("left_tine", 0.127, 0.024, 0.034, 0.016),
        ("right_tine", 0.127, -0.024, 0.034, 0.016),
    ):
        sp.add_beveled_box(
            label, (cx, cy, blade_z), (dx, dy, 0.00046), m_steel, bevel=0.00016
        )
        sp.add_col_box("col_" + label, (cx, cy, blade_z), (dx, dy, 0.00046))
    return sp.export("aud04_thin_spatula_v56")


def _rack_cheeks(rack, x, pillar, material):
    size = (0.010, 0.004, 0.012)
    for y, side in ((-0.016, "r"), (+0.016, "l")):
        name = f"{pillar}_cheek_{side}"
        center = (x, y, 0.048)
        rack.add_beveled_box(name, center, size, material, bevel=0.0008)
        rack.add_col_box(f"col_{name}", center, size)


def _rack():
    rk = MeshAsset("SpatulaRestRack", kinematic=True)
    m_base = rk.mat("rack_base", (0.16, 0.17, 0.19), roughness=0.62)
    m_rk_steel = rk.mat(
        "rack_brushed_steel", (0.76, 0.78, 0.81), roughness=0.28, metallic=0.90
    )
    rk.add_beveled_box(
        "base_bar",
        (0.0, 0.0, 0.004),
        (0.105, 0.056, 0.008),
        m_base,
        bevel=0.0015,
    )
    rk.add_col_box("col_base", (0.0, 0.0, 0.004), (0.105, 0.056, 0.008))
    for sx_p, ptag in ((-0.036, "rear"), (+0.036, "front")):
        rk.add_beveled_box(
            f"{ptag}_cradle",
            (sx_p, 0.0, 0.025),
            (0.010, 0.038, 0.036),
            m_rk_steel,
            bevel=0.0012,
        )
        rk.add_col_box(
            f"col_{ptag}", (sx_p, 0.0, 0.025), (0.010, 0.038, 0.036)
        )
        _rack_cheeks(rk, sx_p, ptag, m_rk_steel)
    return rk.export("aud04_spatula_rack_v4")


@lru_cache(maxsize=len(HIDDEN_PADS_MM))
def _make_a04_assets(vid: int) -> tuple[str, str, str, str, str, str]:
    pad_h = max(0.0006, HIDDEN_PADS_MM[vid] / 1000.0)
    return (
        _pad(vid, pad_h),
        _plate("Aud04SourcePlate", dark=True),
        _plate("Aud04TargetPlate", dark=False),
        _patty(),
        _spatula(),
        _rack(),
    )
