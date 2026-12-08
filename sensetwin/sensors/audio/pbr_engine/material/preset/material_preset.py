"""Material preset record."""
from __future__ import annotations
from dataclasses import dataclass
import math
import os
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d


@dataclass(frozen=True)
class PBRMaterialPreset:
    name: str
    category: str  # "wood", "metal", "ceramic", "glass", "stone", "polymer", "elastomer", "fabric", "paper", "soft", "granular", "liquid"
    density_kg_m3: float
    youngs_pa: float
    contact_modulus_pa: float
    loss_factor_eta: float
    scrape_strip: str = ""
    viscosity_cst: float = 1.0
    surface_tension_n_m: float = 0.072
    # LuGre tribological parameters (used by C++ SDTFriction)
    mu_static: float = 0.42
    mu_dynamic: float = 0.32
    stribeck_v_m_s: float = 0.035
    bristle_stiffness: float = 1800.0
    bristle_dissipation: float = 28.0
    lugre_viscosity: float = 1.2
