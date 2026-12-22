"""Clamped interpolation of the pinned L40 solver calibration surfaces."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path

from .numeric import numeric

TABLE_PATH = (
    Path(__file__).resolve().parents[1] / "data"
    / "sim_calibration_tables.json"
)
TABLE_SHA256 = (
    "56d7439fad20b882ff9174cc36dcfb1ab7c0acb2c0926ce9edb6c5bd106fa63a"
)


@lru_cache(maxsize=1)
def _tables():
    raw = TABLE_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TABLE_SHA256:
        raise ValueError("SimBridge calibration SHA-256 mismatch")
    return json.loads(raw)


def _number(x, expected):
    if isinstance(x, bool) or not isinstance(x, expected):
        raise ValueError(f"Invalid solver parameter {x!r}")
    try:
        return float(x)
    except OverflowError as exc:
        raise ValueError(
            f"Unrepresentable solver parameter {x!r}") from exc


def _value(x, *, positive=False, integral=False):
    fx = _number(x, Integral if integral else Real)
    if not math.isfinite(fx) or fx < 0.0 or (positive and fx == 0.0):
        raise ValueError(f"Invalid solver parameter {x!r}")
    return x


def _surface(table, xkey, ykey, zkey, x, y, *, log_x=False, log_y=False):
    grid = _tables()[table]
    xs, ys = grid[xkey], grid[ykey]
    params = (len(xs), len(ys), float(x), float(y), log_x, log_y)
    values = [z for row in grid[zkey] for z in row]
    return float(numeric(1000, params, [*xs, *ys, *values], 1)[0])


def _wake_viscosity(wake):
    w = float(wake)
    if not math.isfinite(w) or w < 1.0:
        raise ValueError(
            f"Invalid wake ratio {wake!r}; expected finite value >= 1.0")
    return 10.0 ** min(
        3.5, 2.65 * math.log10(w) * (1.0 + 0.85 * ((w - 1.0) ** 0.35)))


def infer_pbf_viscosity_cst(particle_count: int,
                            xsph_viscosity: float) -> float:
    return _wake_viscosity(_surface(
        "warp_pbf", "particle_counts", "xsph_grid", "lambda_hat_grid",
        _value(particle_count, positive=True, integral=True),
        _value(xsph_viscosity), log_x=True))


def infer_mpm_viscosity_cst(voxel_size_m: float, mpm_viscosity_pa_s: float, *,
                            legacy_post_init_noop: bool = False) -> float:
    viscosity = _value(mpm_viscosity_pa_s)
    if not isinstance(legacy_post_init_noop, bool):
        raise ValueError("legacy_post_init_noop must be boolean")
    return _wake_viscosity(_surface(
        "warp_implicit_mpm", "voxel_sizes_m", "mpm_viscosity_pa_s_grid",
        "lambda_hat_grid", _value(voxel_size_m, positive=True),
        0 if legacy_post_init_noop else viscosity))


def infer_vbd_excitation_scale(youngs_pa: float,
                               vbd_iterations: int) -> float:
    return _surface(
        "newton_vbd_soft", "E_grid_pa", "vbd_iterations_grid",
        "rms_speed_compensation_vs_96_grid",
        _value(youngs_pa, positive=True),
        _value(vbd_iterations, positive=True, integral=True),
        log_x=True, log_y=True)


def infer_coarse_dem_rate_scale(sim_grain_radius_m: float,
                                true_grain_radius_m: float) -> float:
    _tables()
    r_sim = float(_value(sim_grain_radius_m, positive=True))
    r_true = float(_value(true_grain_radius_m, positive=True))
    try:
        scale = (r_sim / r_true) ** 3
    except OverflowError as exc:
        raise ValueError(
            "Coarse DEM rate scale overflow for "
            f"({sim_grain_radius_m!r}, {true_grain_radius_m!r})") from exc
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"Unrepresentable coarse DEM rate scale {scale!r}")
    return scale


def _measurement(src):
    for key, factor, unit in (
        ("kinematic_viscosity_m2_s", 1e6, "m^2/s"),
        ("viscosity_cst", 1., "cSt"),
    ):
        value = src.get(key)
        if _positive_real(value):
            return _convert_viscosity(value, factor, unit)
    return None


def _positive_real(value):
    return (not isinstance(value, bool) and isinstance(value, Real)
            and value > 0)


def _convert_viscosity(value, factor, unit):
    cst = float(_value(value, positive=True)) * factor
    if not math.isfinite(cst) or cst <= 0.0:
        raise ValueError(f"Unrepresentable viscosity {value!r} {unit}")
    return cst


def _control_pair(src):
    if "voxel_size_m" in src and "mpm_viscosity_pa_s" in src:
        return infer_mpm_viscosity_cst(
            src["voxel_size_m"], src["mpm_viscosity_pa_s"],
            legacy_post_init_noop=src.get("legacy_post_init_noop", False))
    if "particle_count" in src and "xsph_viscosity" in src:
        return infer_pbf_viscosity_cst(
            src["particle_count"], src["xsph_viscosity"])
    return None


def _first_value(sources, resolve):
    for src in sources:
        value = resolve(src)
        if value is not None:
            return value
    return None


def fluid_viscosity_from_metadata(*sources):
    """Prefer dimensional measurements over complete solver control pairs."""
    records = [src for src in sources if isinstance(src, dict)]
    return _first_value(records, _measurement) or _first_value(
        records, _control_pair)


class SDTFluidControls:
    """Native amplitudes for phase-free bubble and shear streams."""

    shear_source = .175
    bubble_source = .580
    SHEAR_SOURCE_AMP = shear_source
    BUBBLE_SOURCE_AMP = bubble_source
