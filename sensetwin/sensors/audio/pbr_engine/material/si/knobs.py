"""SI material knob ranges, helpers and category tables."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from math import isfinite, isinf, log10, sqrt
import re


_KNOB_LOG_RANGES: dict[str, tuple[float, float]] = {
    "rigidity": (0.7, 3.5),             # wave speed c_L = sqrt(E/rho): 5.01 .. 15,849 m/s
    "density": (1.4, 3.0),              # rho: 25.1 .. 25,119 kg/m^3
    "internal_damping": (-4.0, 4.2),    # loss factor eta: 1e-4 .. 1.585
    "surface_roughness": (-6.5, 4.0),   # correlation length: 0.316 um .. 3.16 mm
    "contact_hardness": (4.5, 7.5),     # local contact modulus E_loc: 31.6 kPa .. 1.0 TPa
    "fluid_viscosity": (-0.5, 4.5),     # kinematic viscosity: 0.316 .. 10,000 cSt (0 => solid)
    "granular_coarseness": (-4.5, 3.0), # grain radius: 31.6 um .. 31.6 mm (0 => continuum)
    "fracture_toughness": (-0.5, 4.5),  # Griffith energy G_c: 0.316 .. 10,000 J/m^2 (0 => intact)
}

_KNOB_NAMES = (
    "rigidity",
    "density",
    "internal_damping",
    "surface_roughness",
    "contact_hardness",
    "porosity_fibrous",
    "friction",
    "fluid_viscosity",
    "granular_coarseness",
    "fracture_toughness",
    "shell_hollowness",
)

_OPTIONAL_POS_FLOOR = 1.0e-12

_MU_MIN = 0.02

_MU_SPAN = 0.98

_MU_STATIC_MAX = 2.0

_DEFAULT_MU_RATIO = 0.42 / 0.32

_HOLLOWNESS_DECADE_SPAN = 2.7

def _knob(value: float, origin: float, span: float) -> float:
    if not isfinite(value) or value <= 0.0:
        return 0.0
    from ...core.numeric import numeric
    return float(numeric(610, [origin, span, 0.], [value], 1)[0])

def _knob_optional(value: float, origin: float, span: float) -> float:
    """Zero-preserving optional-trait knob: 0.0 iff absent, strictly > 0.0 for any positive SI value."""
    if not isfinite(value) or value <= 0.0:
        return 0.0
    params = [origin, span, _OPTIONAL_POS_FLOOR]
    from ...core.numeric import numeric
    return float(numeric(610, params, [value], 1)[0])

def _inv_knob(knob: float, origin: float, span: float, *, zero_means_absent: bool = False) -> float:
    k = _validate_unit("knob", knob)
    if zero_means_absent and k == 0.0:
        return 0.0
    from ...core.numeric import numeric
    return float(numeric(611, [origin, span], [k], 1)[0])

def _validate_unit(name: str, value: float) -> float:
    v = float(value)
    if not isfinite(v) or v < 0.0 or v > 1.0:
        raise ValueError(f"Principled knob {name!r} must be finite and in [0, 1], got {value!r}")
    return v

def _infer_category(knobs: "PrincipledAcousticKnobs") -> str:
    if knobs.fluid_viscosity > 0.0:
        return "liquid"
    if knobs.granular_coarseness > 0.0:
        return "granular"
    if knobs.porosity_fibrous >= 0.55 and knobs.rigidity < 0.45:
        return "porous_soft"
    if knobs.porosity_fibrous >= 0.40 and knobs.rigidity < 0.70:
        return "fabric"
    if knobs.rigidity < 0.35 and knobs.internal_damping >= 0.55:
        return "elastomer"
    if knobs.rigidity >= 0.72 and knobs.density >= 0.675 and knobs.internal_damping < 0.35:
        return "metal"
    if knobs.rigidity >= 0.70 and knobs.internal_damping < 0.35:
        return "ceramic"
    if knobs.rigidity >= 0.65 and knobs.porosity_fibrous >= 0.05:
        return "wood"
    return "polymer"

_CATEGORY_POISSON = {
    "liquid": 0.50,
    "elastomer": 0.48,
    "ceramic": 0.23,
    "glass": 0.23,
    "stone": 0.25,
    "metal": 0.32,
    "paper": 0.30,
    "porous_soft": 0.32,
    "granular": 0.30,
    "wood": 0.35,
    "fabric": 0.35,
    "polymer": 0.35,
}

_CATEGORY_ETA_EXP = {"wood": 0.15, "elastomer": 0.35, "porous_soft": 0.35, "fabric": 0.35}

_CATEGORY_STRIP = {
    "liquid": "",
    "fabric": "fabric",
    "porous_soft": "fabric",
    "elastomer": "vinyl",
    "ceramic": "ceramic",
    "glass": "ceramic",
    "wood": "poplar_wood",
    "paper": "cardboard",
    "stone": "sandpaper",
    "granular": "poplar_wood",
    "metal": "sanded_acrylic",
    "polymer": "sanded_acrylic",
}


def _friction(value, ref):
    params = [_MU_MIN, _MU_SPAN, _MU_STATIC_MAX]
    pair = (ref.mu_static, ref.mu_dynamic) if ref else (_DEFAULT_MU_RATIO, 1.)
    from ...core.numeric import numeric
    return tuple(map(float, numeric(612, params, [value, *pair], 2)))


def _youngs(rho, speed):
    from ...core.numeric import numeric
    return float(numeric(613, [0], [rho, speed], 1)[0])


def _tension(value):
    from ...core.numeric import numeric
    return float(numeric(614, [0], [value], 1)[0])
