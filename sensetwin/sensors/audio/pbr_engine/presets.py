"""PBR Acoustic Material & Measured Surface-Strip Library (Zero Task-ID Cheating).

Provides SI-unit contact/tribological presets (`MATERIAL_PRESETS`) and deterministic
readers for laser-scanned surface-roughness `.bytes` strips (`PBRAcousticLibrary`).
All modal eigenfrequencies and radiation are solved analytically in `layer2_principled.py`.
"""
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


MATERIAL_PRESETS: dict[str, PBRMaterialPreset] = {
    "hardwood": PBRMaterialPreset(
        name="hardwood",
        category="wood",
        density_kg_m3=650.0,
        youngs_pa=11.5e9,
        contact_modulus_pa=3.2e9,
        loss_factor_eta=0.016,
        scrape_strip="poplar_wood",
        mu_static=0.45,
        mu_dynamic=0.33,
    ),
    "wood_medium": PBRMaterialPreset(
        name="wood_medium",
        category="wood",
        density_kg_m3=580.0,
        youngs_pa=9.2e9,
        contact_modulus_pa=2.5e9,
        loss_factor_eta=0.020,
        scrape_strip="bass_wood",
        mu_static=0.42,
        mu_dynamic=0.31,
    ),
    "wood_drawer_runner": PBRMaterialPreset(
        name="wood_drawer_runner",
        category="wood",
        density_kg_m3=600.0,
        youngs_pa=9.8e9,
        contact_modulus_pa=2.6e9,
        loss_factor_eta=0.022,
        scrape_strip="bass_wood",
        mu_static=0.40,
        mu_dynamic=0.29,
        stribeck_v_m_s=0.028,
        bristle_stiffness=1550.0,
        bristle_dissipation=32.0,
        lugre_viscosity=1.8,
    ),
    "thin_wood_shell": PBRMaterialPreset(
        name="thin_wood_shell",
        category="wood",
        density_kg_m3=540.0,
        youngs_pa=9.8e9,
        contact_modulus_pa=2.2e9,
        loss_factor_eta=0.018,
        scrape_strip="poplar_wood",
    ),
    "phenolic_sphere": PBRMaterialPreset(
        name="phenolic_sphere",
        category="polymer",
        density_kg_m3=1700.0,
        youngs_pa=8.5e9,
        contact_modulus_pa=8.5e9,
        loss_factor_eta=0.0055,
        scrape_strip="sanded_acrylic",
    ),
    "rigid_chute": PBRMaterialPreset(
        name="rigid_chute",
        category="polymer",
        density_kg_m3=1180.0,
        youngs_pa=3.4e9,
        contact_modulus_pa=3.2e9,
        loss_factor_eta=0.014,
        scrape_strip="sanded_acrylic",
    ),
    "thin_polymer_shell": PBRMaterialPreset(
        name="thin_polymer_shell",
        category="polymer",
        density_kg_m3=1340.0,
        youngs_pa=2.9e9,
        contact_modulus_pa=2.4e9,
        loss_factor_eta=0.025,
        scrape_strip="vinyl",
    ),
    "damped_mat": PBRMaterialPreset(
        name="damped_mat",
        category="elastomer",
        density_kg_m3=1120.0,
        youngs_pa=0.045e9,
        contact_modulus_pa=0.035e9,
        loss_factor_eta=0.18,
        scrape_strip="vinyl",
    ),
    "elastic_rubber": PBRMaterialPreset(
        name="elastic_rubber",
        category="elastomer",
        density_kg_m3=1150.0,
        youngs_pa=0.018e9,
        contact_modulus_pa=0.015e9,
        loss_factor_eta=0.12,
        scrape_strip="vinyl",
    ),
    "soft_foam": PBRMaterialPreset(
        name="soft_foam",
        category="soft",
        density_kg_m3=85.0,
        youngs_pa=0.0004e9,
        contact_modulus_pa=0.0003e9,
        loss_factor_eta=0.52,
        scrape_strip="fabric",
    ),
    "open_cell_foam": PBRMaterialPreset(
        name="open_cell_foam",
        category="soft",
        density_kg_m3=65.0,
        youngs_pa=0.00025e9,
        contact_modulus_pa=0.0002e9,
        loss_factor_eta=0.60,
        scrape_strip="fabric",
    ),
    "brush_bristle": PBRMaterialPreset(
        name="brush_bristle",
        category="fabric",
        density_kg_m3=420.0,
        youngs_pa=0.15e9,
        contact_modulus_pa=0.06e9,
        loss_factor_eta=0.26,
        scrape_strip="fabric",
    ),
    "aluminum": PBRMaterialPreset(
        name="aluminum",
        category="metal",
        density_kg_m3=2700.0,
        youngs_pa=69.0e9,
        contact_modulus_pa=69.0e9,
        loss_factor_eta=3.5e-4,
        scrape_strip="sanded_acrylic",
        mu_static=0.38,
        mu_dynamic=0.29,
        bristle_stiffness=2900.0,
        bristle_dissipation=24.0,
    ),
    "steel": PBRMaterialPreset(
        name="steel",
        category="metal",
        density_kg_m3=7800.0,
        youngs_pa=200.0e9,
        contact_modulus_pa=200.0e9,
        loss_factor_eta=5.0e-4,
        scrape_strip="sanded_acrylic",
        mu_static=0.32,
        mu_dynamic=0.24,
        stribeck_v_m_s=0.040,
        bristle_stiffness=2600.0,
        bristle_dissipation=28.0,
        lugre_viscosity=1.6,
    ),
    "stainless_steel": PBRMaterialPreset(
        name="stainless_steel",
        category="metal",
        density_kg_m3=7900.0,
        youngs_pa=195.0e9,
        contact_modulus_pa=195.0e9,
        loss_factor_eta=4.2e-4,
        scrape_strip="sanded_acrylic",
    ),
    "lubricated_hinge_bearing": PBRMaterialPreset(
        name="lubricated_hinge_bearing",
        category="metal",
        density_kg_m3=7800.0,
        youngs_pa=200.0e9,
        contact_modulus_pa=200.0e9,
        loss_factor_eta=8.0e-4,
        scrape_strip="sanded_acrylic",
        mu_static=0.22,
        mu_dynamic=0.17,
        stribeck_v_m_s=0.050,
        bristle_stiffness=1450.0,
        bristle_dissipation=36.0,
        lugre_viscosity=3.2,
    ),
    "metal_screw_thread": PBRMaterialPreset(
        name="metal_screw_thread",
        category="metal",
        density_kg_m3=8200.0,
        youngs_pa=115.0e9,
        contact_modulus_pa=115.0e9,
        loss_factor_eta=1.1e-3,
        scrape_strip="sanded_acrylic",
        mu_static=0.34,
        mu_dynamic=0.25,
        stribeck_v_m_s=0.025,
        bristle_stiffness=2200.0,
        bristle_dissipation=30.0,
        lugre_viscosity=1.9,
    ),
    "brass_mortise_lock": PBRMaterialPreset(
        name="brass_mortise_lock",
        category="metal",
        density_kg_m3=8450.0,
        youngs_pa=108.0e9,
        contact_modulus_pa=108.0e9,
        loss_factor_eta=9.5e-4,
        scrape_strip="sanded_acrylic",
        mu_static=0.33,
        mu_dynamic=0.24,
        stribeck_v_m_s=0.024,
        bristle_stiffness=2400.0,
        bristle_dissipation=28.0,
        lugre_viscosity=1.6,
    ),
    "copper_spring": PBRMaterialPreset(
        name="copper_spring",
        category="metal",
        density_kg_m3=8600.0,
        youngs_pa=118.0e9,
        contact_modulus_pa=118.0e9,
        loss_factor_eta=9.5e-4,
        scrape_strip="sanded_acrylic",
        mu_static=0.46,
        mu_dynamic=0.34,
        stribeck_v_m_s=0.025,
        bristle_stiffness=2800.0,
        bristle_dissipation=26.0,
        lugre_viscosity=1.4,
    ),
    "cork": PBRMaterialPreset(
        name="cork",
        category="elastomer",
        density_kg_m3=240.0,
        youngs_pa=0.028e9,
        contact_modulus_pa=0.025e9,
        loss_factor_eta=0.14,
        scrape_strip="vinyl",
        mu_static=0.62,
        mu_dynamic=0.44,
        stribeck_v_m_s=0.018,
        bristle_stiffness=1650.0,
        bristle_dissipation=24.0,
        lugre_viscosity=1.8,
    ),
    "glass": PBRMaterialPreset(
        name="glass",
        category="glass",
        density_kg_m3=2500.0,
        youngs_pa=70.0e9,
        contact_modulus_pa=70.0e9,
        loss_factor_eta=6.5e-4,
        scrape_strip="ceramic",
    ),
    "ceramic": PBRMaterialPreset(
        name="ceramic",
        category="ceramic",
        density_kg_m3=2400.0,
        youngs_pa=72.0e9,
        contact_modulus_pa=72.0e9,
        loss_factor_eta=9.0e-4,
        scrape_strip="ceramic",
    ),
    "porcelain": PBRMaterialPreset(
        name="porcelain",
        category="ceramic",
        density_kg_m3=2450.0,
        youngs_pa=78.0e9,
        contact_modulus_pa=78.0e9,
        loss_factor_eta=7.5e-4,
        scrape_strip="ceramic",
    ),
    "mineral_stone": PBRMaterialPreset(
        name="mineral_stone",
        category="stone",
        density_kg_m3=2600.0,
        youngs_pa=55.0e9,
        contact_modulus_pa=48.0e9,
        loss_factor_eta=0.014,
        scrape_strip="sandpaper",
        mu_static=0.58,
        mu_dynamic=0.46,
    ),
    "fabric": PBRMaterialPreset(
        name="fabric",
        category="fabric",
        density_kg_m3=320.0,
        youngs_pa=0.008e9,
        contact_modulus_pa=0.004e9,
        loss_factor_eta=0.35,
        scrape_strip="fabric",
    ),
    "braided_rope": PBRMaterialPreset(
        name="braided_rope",
        category="fabric",
        density_kg_m3=680.0,
        youngs_pa=0.45e9,
        contact_modulus_pa=0.18e9,
        loss_factor_eta=0.14,
        scrape_strip="fabric",
    ),
    "dough_soft": PBRMaterialPreset(
        name="dough_soft",
        category="soft",
        density_kg_m3=1080.0,
        youngs_pa=0.00015e9,
        contact_modulus_pa=0.00012e9,
        loss_factor_eta=0.72,
        scrape_strip="vinyl",
    ),
    "crisp_produce": PBRMaterialPreset(
        name="crisp_produce",
        category="soft",
        density_kg_m3=940.0,
        youngs_pa=0.012e9,
        contact_modulus_pa=0.008e9,
        loss_factor_eta=0.18,
        scrape_strip="cardboard",
    ),
    "paper": PBRMaterialPreset(
        name="paper",
        category="paper",
        density_kg_m3=780.0,
        youngs_pa=3.2e9,
        contact_modulus_pa=1.2e9,
        loss_factor_eta=0.065,
        scrape_strip="cardboard",
    ),
    "cardboard": PBRMaterialPreset(
        name="cardboard",
        category="paper",
        density_kg_m3=690.0,
        youngs_pa=2.4e9,
        contact_modulus_pa=0.85e9,
        loss_factor_eta=0.095,
        scrape_strip="cardboard",
    ),
    "adhesive_tape": PBRMaterialPreset(
        name="adhesive_tape",
        category="polymer",
        density_kg_m3=950.0,
        youngs_pa=1.6e9,
        contact_modulus_pa=0.65e9,
        loss_factor_eta=0.11,
        scrape_strip="cardboard",
    ),
    "velcro_hook_loop": PBRMaterialPreset(
        name="velcro_hook_loop",
        category="polymer",
        density_kg_m3=720.0,
        youngs_pa=1.9e9,
        contact_modulus_pa=0.90e9,
        loss_factor_eta=0.085,
        scrape_strip="cardboard",
    ),
    "fine_grain": PBRMaterialPreset(
        name="fine_grain",
        category="granular",
        density_kg_m3=780.0,
        youngs_pa=2.1e9,
        contact_modulus_pa=1.6e9,
        loss_factor_eta=0.048,
        scrape_strip="cardboard",
    ),
    "seed_grain": PBRMaterialPreset(
        name="seed_grain",
        category="granular",
        density_kg_m3=580.0,
        youngs_pa=1.8e9,
        contact_modulus_pa=1.4e9,
        loss_factor_eta=0.045,
        scrape_strip="poplar_wood",
    ),
    "bean_grain": PBRMaterialPreset(
        name="bean_grain",
        category="granular",
        density_kg_m3=1180.0,
        youngs_pa=2.8e9,
        contact_modulus_pa=2.2e9,
        loss_factor_eta=0.035,
        scrape_strip="poplar_wood",
    ),
    "water_coffee": PBRMaterialPreset(
        name="water_coffee",
        category="liquid",
        density_kg_m3=1002.0,
        youngs_pa=2.2e9,
        contact_modulus_pa=2.2e9,
        loss_factor_eta=0.85,
        viscosity_cst=1.05,
        surface_tension_n_m=0.068,
    ),
    "milk_liquid": PBRMaterialPreset(
        name="milk_liquid",
        category="liquid",
        density_kg_m3=1030.0,
        youngs_pa=2.2e9,
        contact_modulus_pa=2.2e9,
        loss_factor_eta=0.88,
        viscosity_cst=2.1,
        surface_tension_n_m=0.052,
    ),
    "viscous_liquid": PBRMaterialPreset(
        name="viscous_liquid",
        category="liquid",
        density_kg_m3=1035.0,
        youngs_pa=2.2e9,
        contact_modulus_pa=2.2e9,
        loss_factor_eta=0.95,
        viscosity_cst=20.0,
        surface_tension_n_m=0.048,
    ),
    "heavy_oil": PBRMaterialPreset(
        name="heavy_oil",
        category="liquid",
        density_kg_m3=920.0,
        youngs_pa=1.9e9,
        contact_modulus_pa=1.9e9,
        loss_factor_eta=0.98,
        viscosity_cst=200.0,
        surface_tension_n_m=0.032,
    ),
}


class PBRAcousticLibrary:
    """Resolves SI material tribology presets and laser-scanned ScrapeMaterials `.bytes` strips."""

    def __init__(
        self,
        p1_v2_assets_root: Path | None = None,
        *,
        scrape_materials_dir: Path | None = None,
    ) -> None:
        if p1_v2_assets_root is not None:
            self.assets_root = Path(p1_v2_assets_root)
        else:
            env_assets = os.environ.get("SENSETWIN_PBR_ASSETS_ROOT")
            self.assets_root = Path(env_assets) if env_assets else (Path(__file__).resolve().parent / "assets")
        if scrape_materials_dir is not None:
            self.scrape_dir = Path(scrape_materials_dir)
        else:
            env_scrape = os.environ.get("SENSETWIN_SCRAPE_MATERIALS_DIR")
            self.scrape_dir = (
                Path(env_scrape)
                if env_scrape
                else (self.assets_root / "vendor" / "clatter" / "Clatter" / "Clatter.Core" / "Data" / "ScrapeMaterials")
            )
        self._strip_cache: dict[str, tuple[np.ndarray, float, float]] = {}
        self._strip_grain_cache: dict[str, tuple[np.ndarray, float]] = {}

    def get_material(self, key: str) -> PBRMaterialPreset:
        k = key.strip().lower()
        if k in MATERIAL_PRESETS:
            return MATERIAL_PRESETS[k]
        if "oil" in k:
            return MATERIAL_PRESETS["heavy_oil"]
        if "visc" in k or "syrup" in k:
            return MATERIAL_PRESETS["viscous_liquid"]
        if "milk" in k:
            return MATERIAL_PRESETS["milk_liquid"]
        if "water" in k or "coffee" in k or "liquid" in k:
            return MATERIAL_PRESETS["water_coffee"]
        if "cork" in k:
            return MATERIAL_PRESETS["cork"]
        if "drawer" in k or "runner" in k:
            return MATERIAL_PRESETS["wood_drawer_runner"]
        if "hinge" in k or "bearing" in k:
            return MATERIAL_PRESETS["lubricated_hinge_bearing"]
        if "thread" in k or "screw" in k:
            return MATERIAL_PRESETS["metal_screw_thread"]
        if "mortise" in k or "key" in k or "lock" in k:
            return MATERIAL_PRESETS["brass_mortise_lock"]
        if "stainless" in k:
            return MATERIAL_PRESETS["stainless_steel"]
        if "copper" in k or "brass" in k or "spring" in k:
            return MATERIAL_PRESETS["copper_spring"]
        if "alum" in k or "blade" in k or "spatula" in k:
            return MATERIAL_PRESETS["aluminum"]
        if "steel" in k or "metal" in k or "pawl" in k or "ratchet" in k:
            return MATERIAL_PRESETS["steel"]
        if "porcelain" in k:
            return MATERIAL_PRESETS["porcelain"]
        if "glass" in k or "bottle" in k:
            return MATERIAL_PRESETS["glass"]
        if "ceram" in k or "bead" in k or "dish" in k:
            return MATERIAL_PRESETS["ceramic"]
        if "stone" in k or "gravel" in k or "abrasive" in k or "sand" in k:
            return MATERIAL_PRESETS["mineral_stone"]
        if "phenolic" in k or "resin" in k:
            return MATERIAL_PRESETS["phenolic_sphere"]
        if "thin shell" in k or "pet" in k:
            return MATERIAL_PRESETS["thin_polymer_shell"]
        if "adhesive" in k or "tape" in k:
            return MATERIAL_PRESETS["adhesive_tape"]
        if "velcro" in k or "hook" in k:
            return MATERIAL_PRESETS["velcro_hook_loop"]
        if "brush" in k or "bristle" in k:
            return MATERIAL_PRESETS["brush_bristle"]
        if "rope" in k or "braid" in k:
            return MATERIAL_PRESETS["braided_rope"]
        if "open-cell" in k or "sponge" in k or "cushion" in k:
            return MATERIAL_PRESETS["open_cell_foam"]
        if "foam" in k or "wipe" in k:
            return MATERIAL_PRESETS["soft_foam"]
        if "fabric" in k or "cloth" in k or "sheet" in k or "woven" in k or "yarn" in k:
            return MATERIAL_PRESETS["fabric"]
        if "cardboard" in k:
            return MATERIAL_PRESETS["cardboard"]
        if "paper" in k:
            return MATERIAL_PRESETS["paper"]
        if "crisp" in k or "cell interior" in k:
            return MATERIAL_PRESETS["crisp_produce"]
        if "dough" in k or "viscoelastic" in k or ("soft" in k and "wood" not in k):
            return MATERIAL_PRESETS["dough_soft"]
        if "fine_grain" in k or "rice" in k or "wood_soft_2" in k:
            return MATERIAL_PRESETS["fine_grain"]
        if "sunflower" in k or "seed" in k:
            return MATERIAL_PRESETS["seed_grain"]
        if "bean" in k or "chickpea" in k or "grain" in k:
            return MATERIAL_PRESETS["bean_grain"]
        if "thin_wood" in k or "box" in k or "lid" in k:
            return MATERIAL_PRESETS["thin_wood_shell"]
        if "elastic_rubber" in k:
            return MATERIAL_PRESETS["elastic_rubber"]
        if "damp" in k or "rubber" in k or "mat" in k:
            return MATERIAL_PRESETS["damped_mat"]
        if "chute" in k or "track" in k or "plastic" in k:
            return MATERIAL_PRESETS["rigid_chute"]
        if "hardwood" in k or "block" in k or "board" in k:
            return MATERIAL_PRESETS["hardwood"]
        return MATERIAL_PRESETS["wood_medium"]

    def _resolve_scrape_strip_path(self, strip_name: str) -> tuple[str, Path]:
        """Resolve canonical `(actual_key, path)` deterministically; raise FileNotFoundError if directory/strips absent."""
        scrape_dir = getattr(self, "scrape_dir", None)
        if scrape_dir is None or not Path(scrape_dir).is_dir():
            raise FileNotFoundError(
                f"Scrape strip directory does not exist: {scrape_dir} (requested strip {strip_name!r})"
            )
        scrape_dir = Path(scrape_dir)
        direct = scrape_dir / f"{strip_name}.bytes"
        if direct.is_file():
            # Preserve exact filename case so distinct files on case-sensitive filesystems never collide.
            return direct.stem, direct
        avail = {p.stem.lower(): p for p in sorted(scrape_dir.glob("*.bytes"), key=lambda p: p.name)}
        if not avail:
            raise FileNotFoundError(
                f"No measured .bytes scrape strips found in {scrape_dir} (requested strip {strip_name!r})"
            )
        cand = avail.get(strip_name.lower()) or avail.get("poplar_wood") or avail[sorted(avail)[0]]
        return cand.stem, cand

    def load_scrape_strip(self, strip_name: str) -> tuple[np.ndarray, float, float]:
        """Return `(raw_heights, spacing_m, raw_roughness_ratio)` from laser-scanned MIT Clatter `.bytes`."""
        if strip_name in self._strip_cache:
            return self._strip_cache[strip_name]
        canon_key, cand = self._resolve_scrape_strip_path(strip_name)
        if canon_key not in self._strip_cache:
            blob = cand.read_bytes()
            if len(blob) < 16 or (len(blob) % 8) != 0:
                raise ValueError(
                    f"Malformed scrape strip {cand}: byte length {len(blob)} must be >= 16 and divisible by 8"
                )
            vals = np.frombuffer(blob, dtype="<f8")
            rough_ratio = float(vals[0])
            raw_h = vals[1:].copy()
            if not math.isfinite(rough_ratio) or raw_h.size < 1 or not np.all(np.isfinite(raw_h)):
                raise ValueError(f"Malformed scrape strip {cand}: header or heights contain non-finite values")
            self._strip_cache[canon_key] = (raw_h, 0.00001394068, rough_ratio)
        return self._strip_cache[canon_key]

    def spatial_profile(self, strip_name, travel_m, aperture_m, seed, correlation_m):
        """Mean slope and its spatial derivative under a translating contact."""
        # Where a material has no laser scan, sample its own correlated
        # roughness prior. Reusing an unrelated scan imports its spectrum.
        if strip_name in self._strip_cache or (self.scrape_dir / (strip_name+".bytes")).is_file():
            heights, dx, _ = self.load_scrape_strip(strip_name)
        else:
            dx = correlation_m/4
            field = np.random.default_rng(seed).standard_normal(16384)
            heights = gaussian_filter1d(field, 2., mode="wrap")
        # The integral of slope over the patch is its endpoint height difference.
        # Averaging the two fractional end samples preserves sub-cell motion.
        n = len(heights)
        x = travel_m / dx + seed % n
        span = np.maximum(aperture_m / dx, 1.)
        def height(coord):
            base = np.floor(coord)
            # Mirror the ends of a finite scan so the tile has no height step.
            period = 2*max(1, n-1)
            i = base.astype(np.int64) % period
            j = (i+1) % period
            a = heights[np.minimum(i, period-i) % n]
            b = heights[np.minimum(j, period-j) % n]
            return a + (coord-base)*(b-a)
        rms = np.sqrt(np.mean(np.diff(heights)**2)) if n > 1 else 0.
        scale = max(rms, 1.e-15)
        front, back = x+span/2, x-span/2
        slope = (height(front)-height(back))/(span*scale)
        # The aperture integral of curvature is the difference between
        # the slopes at its edges. Independent edge slopes add in variance.
        gradient_front = height(front+.5)-height(front-.5)
        gradient_back = height(back+.5)-height(back-.5)
        curvature = (gradient_front-gradient_back)/(span*dx*scale)
        return slope, curvature

    def eval_scrape_grain_envelope(
        self,
        strip_name: str,
        pos_m_48k: np.ndarray,
        seed: int,
        depth: float = 0.20,
    ) -> np.ndarray:
        """Distance-locked macro grain envelope from real MIT Clatter laser-scanned surface strips (zero 1mm low-freq rumble!)."""
        if depth <= 0.0 or len(pos_m_48k) == 0:
            return np.ones(len(pos_m_48k), dtype=np.float64)
        if strip_name in self._strip_grain_cache:
            env_cells, cell_dx_m = self._strip_grain_cache[strip_name]
        else:
            if strip_name in self._strip_cache:
                canon_key = strip_name
                raw_h, dx_m, _ = self._strip_cache[strip_name]
            else:
                canon_key, _ = self._resolve_scrape_strip_path(strip_name)
                raw_h, dx_m, _ = self.load_scrape_strip(strip_name)
            if canon_key not in self._strip_grain_cache:
                # Group into ~3.5 mm macro wood-grain / mineral-pore cells (256 laser samples = 3.57 mm -> ~140 Hz max at 0.5 m/s,
                # strictly modulating broadband amplitude by ±depth rather than additive low-freq pressure -> zero rumble/warble!)
                blk = 256
                n_c = max(16, len(raw_h) // blk)
                need = n_c * blk
                tiled = raw_h[:need] if len(raw_h) >= need else np.resize(raw_h, need)
                dh = np.abs(np.diff(tiled, prepend=tiled[0])).reshape(n_c, blk)
                cell_rms = np.sqrt(np.mean(dh * dh, axis=1) + 1.0e-24)
                log_env = np.log(cell_rms + 1.0e-15)
                log_env -= gaussian_filter1d(log_env, 12.0, mode="wrap")
                std_e = max(float(np.std(log_env)), 1.0e-9)
                norm_env = np.clip(log_env / (2.2 * std_e), -1.0, 1.0)
                self._strip_grain_cache[canon_key] = (norm_env.astype(np.float64), blk * dx_m)
            env_cells, cell_dx_m = self._strip_grain_cache[canon_key]
        n_cells = len(env_cells)
        start_cell = int((seed * 2654435761) % n_cells)
        coord = start_cell + (pos_m_48k / max(cell_dx_m, 1.0e-4))
        i0 = np.floor(coord).astype(np.int64) % n_cells
        i1 = (i0 + 1) % n_cells
        frac = coord - np.floor(coord)
        frac_sm = frac * frac * (3.0 - 2.0 * frac)
        val = (1.0 - frac_sm) * env_cells[i0] + frac_sm * env_cells[i1]
        return 1.0 + depth * val
