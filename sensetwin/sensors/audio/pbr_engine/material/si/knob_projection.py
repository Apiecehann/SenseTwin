"""Knob projection helpers for the SI material prior."""
from __future__ import annotations

from dataclasses import dataclass

from .knobs import (
    _CATEGORY_ETA_EXP,
    _CATEGORY_POISSON,
    _CATEGORY_STRIP,
    _DEFAULT_MU_RATIO,
    _KNOB_LOG_RANGES,
    _KNOB_NAMES,
    _MU_MIN,
    _MU_SPAN,
    _MU_STATIC_MAX,
    _infer_category,
    _inv_knob,
    _validate_unit,
)

@dataclass(frozen=True)
class _KnobValues:
    """Physics values recovered from one knob vector."""

    wave_speed: float
    rho: float
    youngs: float
    contact_modulus: float
    eta: float
    roughness: float
    viscosity: float
    grain_radius: float
    fracture_energy: float
    mu_dynamic: float
    mu_static: float


@dataclass(frozen=True)
class _PhaseFields:
    """Phase-dependent material fields."""

    category: str
    poisson: float
    surface_tension: float
    eta_exp: float
    strip: str
    hardness: float
    transverse_ratio: float | None


def _resolve_category(knobs, category, ref):
    is_liquid = knobs.fluid_viscosity > 0.0
    if category is not None:
        if category == "liquid" and not is_liquid:
            raise ValueError("category='liquid' requires fluid_viscosity > 0")
        if category != "liquid" and is_liquid:
            raise ValueError(
                f"Non-liquid category {category!r} conflicts with "
                "fluid_viscosity > 0"
            )
        return category
    if is_liquid:
        return "liquid"
    if ref is not None and ref.category != "liquid":
        return ref.category
    return _infer_category(knobs)


def _friction_pair(priors, clean):
    if "friction" not in clean:
        return priors.mu_dynamic, priors.mu_static
    mu_d = _MU_MIN + _MU_SPAN * clean["friction"]
    ratio = priors.mu_static / max(priors.mu_dynamic, _MU_MIN)
    mu_s = min(_MU_STATIC_MAX, max(mu_d, mu_d * ratio))
    return mu_d, mu_s


def _base_values(knobs, ref):
    """Recover the full physics vector from a complete knob set."""
    c_wave = _inv_knob(knobs.rigidity, *_KNOB_LOG_RANGES["rigidity"])
    rho = _inv_knob(knobs.density, *_KNOB_LOG_RANGES["density"])
    e_loc = _inv_knob(
        knobs.contact_hardness,
        *_KNOB_LOG_RANGES["contact_hardness"],
    )
    eta = _inv_knob(
        knobs.internal_damping,
        *_KNOB_LOG_RANGES["internal_damping"],
    )
    rough = _inv_knob(
        knobs.surface_roughness,
        *_KNOB_LOG_RANGES["surface_roughness"],
    )
    visc = _inv_knob(
        knobs.fluid_viscosity,
        *_KNOB_LOG_RANGES["fluid_viscosity"],
        zero_means_absent=True,
    )
    grain_r = _inv_knob(
        knobs.granular_coarseness,
        *_KNOB_LOG_RANGES["granular_coarseness"],
        zero_means_absent=True,
    )
    frac_g = _inv_knob(
        knobs.fracture_toughness,
        *_KNOB_LOG_RANGES["fracture_toughness"],
        zero_means_absent=True,
    )
    mu_d = _MU_MIN + _MU_SPAN * knobs.friction
    if ref is not None:
        mu_ratio = ref.mu_static / max(ref.mu_dynamic, _MU_MIN)
    else:
        mu_ratio = _DEFAULT_MU_RATIO
    mu_s = min(_MU_STATIC_MAX, max(mu_d, mu_d * mu_ratio))
    return _KnobValues(
        wave_speed=c_wave,
        rho=rho,
        youngs=rho * (c_wave ** 2),
        contact_modulus=e_loc,
        eta=eta,
        roughness=rough,
        viscosity=visc,
        grain_radius=grain_r,
        fracture_energy=frac_g,
        mu_dynamic=mu_d,
        mu_static=mu_s,
    )


def _liquid_phase(ref, knobs):
    tension = 0.0
    if ref is not None and ref.surface_tension_n_m > 0.0:
        tension = ref.surface_tension_n_m
    else:
        tension = max(0.020, 0.072 - 0.045 * knobs.fluid_viscosity)
    return _PhaseFields(
        category="liquid",
        poisson=0.5,
        surface_tension=tension,
        eta_exp=0.0,
        strip="",
        hardness=float("inf"),
        transverse_ratio=None,
    )


def _solid_phase(ref, cat):
    match = ref is not None and ref.category == cat
    if match:
        poisson = ref.poisson
        eta = ref.eta_freq_exp
        strip = ref.scrape_strip
        hardness = ref.indentation_hardness_pa
        trans = ref.transverse_modulus_ratio
    else:
        poisson = _CATEGORY_POISSON.get(cat, 0.35)
        eta = _CATEGORY_ETA_EXP.get(cat, 0.0)
        strip = _CATEGORY_STRIP.get(cat, "sanded_acrylic")
        hardness = float("inf")
        trans = None
    return _PhaseFields(
        category=cat,
        poisson=poisson,
        surface_tension=0.0,
        eta_exp=eta,
        strip=strip,
        hardness=hardness,
        transverse_ratio=trans,
    )


def _override(clean, key, current, *, absent_ok=False):
    if key not in clean:
        return current
    return _inv_knob(
        clean[key],
        *_KNOB_LOG_RANGES[key],
        zero_means_absent=absent_ok,
    )


def _override_values(priors, clean):
    """Recover the physics vector, keeping every unedited field."""
    c_wave = _override(clean, "rigidity", priors.wave_speed_m_s)
    rho = _override(clean, "density", priors.density_kg_m3)
    youngs = priors.youngs_pa
    if "rigidity" in clean or "density" in clean:
        youngs = rho * (c_wave ** 2)
    mu_d, mu_s = _friction_pair(priors, clean)
    return _KnobValues(
        wave_speed=c_wave,
        rho=rho,
        youngs=youngs,
        contact_modulus=_override(
            clean,
            "contact_hardness",
            priors.contact_modulus_pa,
        ),
        eta=_override(clean, "internal_damping", priors.loss_factor_eta),
        roughness=_override(
            clean,
            "surface_roughness",
            priors.surface_roughness_m,
        ),
        viscosity=_override(
            clean,
            "fluid_viscosity",
            priors.viscosity_cst,
            absent_ok=True,
        ),
        grain_radius=_override(
            clean,
            "granular_coarseness",
            priors.grain_radius_m,
            absent_ok=True,
        ),
        fracture_energy=_override(
            clean,
            "fracture_toughness",
            priors.fracture_energy_j_m2,
            absent_ok=True,
        ),
        mu_dynamic=mu_d,
        mu_static=mu_s,
    )


def _override_phase(priors, clean, values):
    """Phase fields after a contact-hardness and viscosity edit."""
    trans = priors.transverse_modulus_ratio
    wood = priors.category == "wood" and trans is None
    if "contact_hardness" in clean and wood:
        # Preserve the stock transverse calibration ratio so editing
        # contact_hardness scales perpendicular stiffness monotonically.
        trans = priors.contact_modulus_perp_pa / priors.contact_modulus_pa
    if "fluid_viscosity" not in clean:
        return _PhaseFields(
            category=priors.category,
            poisson=priors.poisson,
            surface_tension=priors.surface_tension_n_m,
            eta_exp=priors.eta_freq_exp,
            strip=priors.scrape_strip,
            hardness=priors.indentation_hardness_pa,
            transverse_ratio=trans,
        )
    if values.viscosity > 0.0:
        tension = priors.surface_tension_n_m
        if tension <= 0.0:
            tension = max(0.020, 0.072 - 0.045 * clean["fluid_viscosity"])
        return _PhaseFields(
            category="liquid",
            poisson=0.5,
            surface_tension=tension,
            eta_exp=0.0,
            strip="",
            hardness=float("inf"),
            transverse_ratio=None,
        )
    if priors.category != "liquid":
        return _PhaseFields(
            category=priors.category,
            poisson=priors.poisson,
            surface_tension=priors.surface_tension_n_m,
            eta_exp=priors.eta_freq_exp,
            strip=priors.scrape_strip,
            hardness=priors.indentation_hardness_pa,
            transverse_ratio=trans,
        )
    phase = priors.to_knobs().with_overrides(**clean)
    cat = _infer_category(phase)
    return _PhaseFields(
        category=cat,
        poisson=_CATEGORY_POISSON.get(cat, 0.35),
        surface_tension=0.0,
        eta_exp=_CATEGORY_ETA_EXP.get(cat, 0.0),
        strip=_CATEGORY_STRIP.get(cat, "sanded_acrylic"),
        hardness=float("inf"),
        transverse_ratio=None,
    )


def _validated_overrides(overrides):
    if "shell_hollowness" in overrides:
        raise ValueError(
            "shell_hollowness is a geometry aspect-ratio knob, not an "
            "intrinsic material field; apply it via "
            "SIMaterialPrior.aspect_ratio_for_hollowness() on "
            "BodyGeometrySpec"
        )
    valid = set(_KNOB_NAMES) - {"shell_hollowness"}
    unknown = sorted(set(overrides) - valid)
    if unknown:
        raise ValueError(f"Unknown PrincipledAcousticKnobs fields: {unknown}")
    return {k: _validate_unit(k, v) for k, v in overrides.items()}
