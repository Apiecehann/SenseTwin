"""SI material catalog and name resolution."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from math import isfinite, isinf, log10, sqrt
import re

from .knob_types import PrincipledAcousticKnobs
from .prior import SIMaterialPrior


def _prior(name, category, youngs, local, nu, rho, eta, porosity, roughness, strip, **kw):
    exponent = {"wood": .15, "elastomer": .35, "porous_soft": .35, "fabric": .35}.get(category, 0.)
    return SIMaterialPrior(name, category, youngs, local, nu, rho, eta, porosity, roughness,
                           strip, exponent, **kw)

SI_MATERIALS = {p.name: p for p in (
    _prior("hardwood", "wood", 12e9, 9.5e9, .35, 720, .015, .08, 1.8e-4, "poplar_wood", mu_static=.45, mu_dynamic=.33, fracture_energy_j_m2=250.),
    _prior("thin_wood_shell", "wood", 10.2e9, 8e9, .35, 610, .018, .10, 1.4e-4, "poplar_wood"),
    _prior("wood_medium", "wood", 9.2e9, 6e9, .35, 580, .020, .15, 1.6e-4, "bass_wood"),
    _prior("softwood", "wood", 8e9, 4e9, .35, 460, .026, .2, 2e-4, "bass_wood"),
    _prior("wood_drawer_runner", "wood", 9.8e9, 2.6e9, .35, 600, .022, .14, 1.2e-4, "bass_wood"),
    _prior("vulcanized_rubber", "elastomer", 9e6, 8.5e6, .49, 1150, .20, .02, 2.2e-5, "vinyl"),
    _prior("elastic_rubber", "elastomer", 6.5e6, 6e6, .49, 1120, .15, .02, 1.8e-5, "vinyl"),
    _prior("silicone", "elastomer", 3e6, 3e6, .49, 1100, .18, 0, 8e-6, "vinyl"),
    _prior("woven_textile_mat", "porous_soft", .45e6, .35e6, .35, 240, .48, .78, 5e-4, "fabric"),
    _prior("open_cell_foam", "porous_soft", .12e6, .09e6, .30, 65, .62, .90, 7e-4, "fabric"),
    _prior("soft_foam", "porous_soft", .4e6, .3e6, .33, 85, .52, .83, 6e-4, "fabric"),
    _prior("cork", "porous_soft", 28e6, 24e6, .12, 240, .18, .35, 8.5e-5, "vinyl", mu_static=.62, mu_dynamic=.44),
    _prior("stainless_steel", "metal", 195e9, 195e9, .30, 7900, 4.2e-4, 0, 3e-6, "sanded_acrylic", indentation_hardness_pa=1.55e9),
    _prior("aluminum", "metal", 69e9, 69e9, .33, 2700, 3.5e-4, 0, 3e-6, "sanded_acrylic"),
    _prior("steel", "metal", 200e9, 200e9, .30, 7800, 5e-4, 0, 3e-6, "sanded_acrylic", indentation_hardness_pa=1.6e9),
    _prior("lubricated_hinge_bearing", "metal", 200e9, 200e9, .30, 7800, 8e-4, 0, 2e-6, "sanded_acrylic", mu_static=.22, mu_dynamic=.17),
    _prior("metal_screw_thread", "metal", 115e9, 115e9, .33, 8200, .0011, 0, 6e-6, "sanded_acrylic"),
    _prior("brass_mortise_lock", "metal", 108e9, 108e9, .34, 8450, .00095, 0, 4e-6, "sanded_acrylic"),
    _prior("copper_spring", "metal", 118e9, 118e9, .34, 8600, .00095, 0, 4e-6, "sanded_acrylic"),
    _prior("ceramic", "ceramic", 72e9, 72e9, .22, 2400, .0009, 0, 2.5e-6, "ceramic", grain_radius_m=.005),
    _prior("porcelain", "ceramic", 78e9, 78e9, .22, 2450, .00075, 0, 2e-6, "ceramic", fracture_energy_j_m2=30.),
    _prior("terracotta", "ceramic", 18e9, 18e9, .23, 1900, .012, .18, 3e-5, "ceramic"),
    _prior("glass", "glass", 70e9, 70e9, .23, 2500, .00065, 0, 1.4e-6, "ceramic"),
    _prior("frosted_glass", "glass", 70e9, 70e9, .23, 2500, .00065, 0, 12e-6, "ceramic"),
    _prior("mineral_stone", "stone", 55e9, 48e9, .25, 2600, .014, .05, 1e-4, "sandpaper", grain_radius_m=.008),
    _prior("phenolic_sphere", "polymer", 8.5e9, 8.5e9, .35, 1700, .0055, 0, 2e-6, "sanded_acrylic"),
    _prior("rigid_chute", "polymer", 3.4e9, 3.2e9, .35, 1180, .014, 0, 5e-6, "sanded_acrylic"),
    _prior("thin_polymer_shell", "polymer", 2.9e9, 2.4e9, .35, 1340, .025, 0, 7e-6, "vinyl"),
    _prior("adhesive_tape", "polymer", 1.6e9, .65e9, .38, 950, .11, 0, 2e-5, "cardboard"),
    _prior("fabric", "fabric", 8e6, 4e6, .35, 320, .35, .85, 3e-4, "fabric"),
    _prior("braided_rope", "fabric", .45e9, .18e9, .35, 680, .14, .45, 5e-4, "fabric"),
    _prior("brush_bristle", "fabric", .15e9, .06e9, .35, 420, .26, .55, 3.5e-4, "fabric"),
    _prior("velcro_hook_loop", "fabric", 1.9e9, .90e9, .35, 720, .085, .50, 8e-4, "fabric"),
    _prior("dough_soft", "elastomer", .12e6, .10e6, .49, 1120, .72, .10, 3.8e-5, "vinyl"),
    _prior("soft_produce", "elastomer", .18e6, .15e6, .49, 980, .58, .25, 4.5e-5, "vinyl", fracture_energy_j_m2=2.5),
    _prior("crisp_produce", "porous_soft", 3.2e6, 4.5e6, .45, 970, .26, .15, 3.2e-5, "cardboard", fracture_energy_j_m2=18),
    _prior("paper", "paper", 3.2e9, 1.2e9, .30, 780, .065, .4, 3e-5, "cardboard", fracture_energy_j_m2=420),
    _prior("cardboard", "paper", 2.4e9, .85e9, .30, 690, .095, .45, 5e-5, "cardboard", fracture_energy_j_m2=950),
    _prior("fine_grain", "granular", 2.1e9, 1.6e9, .35, 780, .048, .25, 4e-5, "cardboard", grain_radius_m=.00022),
    _prior("seed_grain", "granular", 1.8e9, 1.4e9, .35, 580, .045, .25, 4e-5, "poplar_wood", grain_radius_m=.003),
    _prior("bean_grain", "granular", 2.8e9, 2.2e9, .35, 1180, .035, .15, 2e-5, "poplar_wood", grain_radius_m=.006),
    _prior("water_coffee", "liquid", 2.2e9, 2.2e9, .5, 1002, .85, 0, 1e-6, "", viscosity_cst=1.05, surface_tension_n_m=.068),
    _prior("clear_water", "liquid", 2.2e9, 2.2e9, .5, 998, .85, 0, 1e-6, "", viscosity_cst=1.0, surface_tension_n_m=.0728),
    _prior("brewed_coffee", "liquid", 2.2e9, 2.2e9, .5, 977, .85, 0, 1e-6, "", viscosity_cst=.45, surface_tension_n_m=.062),
    _prior("eggshell", "ceramic", 32e9, 32e9, .30, 2300, .035, 0, 4e-6, "ceramic"),
    _prior("milk_liquid", "liquid", 2.2e9, 2.2e9, .5, 1030, .88, 0, 1e-6, "", viscosity_cst=2.6, surface_tension_n_m=.048),
    _prior("viscous_liquid", "liquid", 2.2e9, 2.2e9, .5, 1035, .95, 0, 1e-6, "", viscosity_cst=20, surface_tension_n_m=.048),
    _prior("heavy_oil", "liquid", 1.9e9, 1.9e9, .5, 920, .98, 0, 1e-6, "", viscosity_cst=200, surface_tension_n_m=.032),
)}

_ALIASES = {
    "acrylic": "rigid_chute",  # PMMA stock: 1180 kg/m3, 3.4 GPa.
    "ceramic_tile": "ceramic", "aluminium": "aluminum", "wood_hard_1": "hardwood", "wood_medium_1": "wood_medium",
    "wood_medium_2": "wood_medium", "wood_soft": "softwood", "wood_soft_1": "softwood",
    "wood_soft_2": "softwood", "wood": "wood_medium", "damped_mat": "woven_textile_mat",
    "rubber": "vulcanized_rubber", "rubber_1": "vulcanized_rubber", "metal": "steel",
    "metal_0": "steel", "metal_1": "aluminum", "ceramic_0": "ceramic", "glass_0": "glass",
    "stone": "mineral_stone", "stone_2": "mineral_stone", "plastic_hard_1": "rigid_chute",
    "phenolic_resin": "phenolic_sphere", "phenolic": "phenolic_sphere",
    "plastic_soft_foam": "open_cell_foam", "water": "water_coffee", "coffee": "brewed_coffee",
    "oil": "heavy_oil", "milk": "milk_liquid", "dough": "dough_soft", "rice": "seed_grain", "chickpea": "bean_grain",
}

def resolve_si_material(name: str | SIMaterialPrior | PrincipledAcousticKnobs) -> SIMaterialPrior:
    if isinstance(name, SIMaterialPrior):
        return name
    if isinstance(name, PrincipledAcousticKnobs):
        return SIMaterialPrior.from_knobs(name)
    key = re.sub(r"[\s-]+", "_", name.strip().lower())
    return SI_MATERIALS[_ALIASES.get(key, key)]
