"""Intrinsic SI acoustic material priors and bidirectional Disney Principled [0, 1] knobs.

Every stock prior stores exact SI physical quantities and maps bijectively onto
orthogonal, artist-friendly `[0, 1]` PrincipledAcousticKnobs without saturation.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import isfinite, isinf, log10, sqrt
import re


# Unified non-saturating log10(SI) <-> [0, 1] knob ranges covering all 43 stock priors
# strictly inside (0, 1) while reserving 0.0 strictly for absent optional traits.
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
    return min(1.0, max(0.0, (log10(value) - origin) / span)) if isfinite(value) and value > 0.0 else 0.0


def _knob_optional(value: float, origin: float, span: float) -> float:
    """Zero-preserving optional-trait knob: 0.0 iff absent, strictly > 0.0 for any positive SI value."""
    if not isfinite(value) or value <= 0.0:
        return 0.0
    return min(1.0, max(_OPTIONAL_POS_FLOOR, (log10(value) - origin) / span))


def _inv_knob(knob: float, origin: float, span: float, *, zero_means_absent: bool = False) -> float:
    k = _validate_unit("knob", knob)
    if zero_means_absent and k == 0.0:
        return 0.0
    return 10.0 ** (origin + span * k)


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


@dataclass(frozen=True)
class PrincipledAcousticKnobs:
    """Disney-style orthogonal `[0, 1]` acoustic material parameter vector.

    Every knob lies in `[0, 1]`, interpolates perceptually (log-linear in SI for
    wave speed, density, damping, roughness, contact hardness, viscosity, grain
    radius, and fracture toughness), and compiles cleanly to a physical `SIMaterialPrior`.
    """
    rigidity: float = 0.75
    density: float = 0.50
    internal_damping: float = 0.50
    surface_roughness: float = 0.50
    contact_hardness: float = 0.65
    porosity_fibrous: float = 0.0
    friction: float = 0.30612244897959184
    fluid_viscosity: float = 0.0
    granular_coarseness: float = 0.0
    fracture_toughness: float = 0.0
    shell_hollowness: float = 0.0
    base_material: str | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        for k_name in _KNOB_NAMES:
            object.__setattr__(self, k_name, _validate_unit(k_name, getattr(self, k_name)))

    def to_dict(self) -> dict[str, float]:
        return {k_name: float(getattr(self, k_name)) for k_name in _KNOB_NAMES}

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> "PrincipledAcousticKnobs":
        valid = set(_KNOB_NAMES)
        unknown = sorted(set(data) - valid)
        if unknown:
            raise ValueError(f"Unknown PrincipledAcousticKnobs fields: {unknown}")
        return cls(**{k: float(v) for k, v in data.items()})

    def with_overrides(self, **overrides: float) -> "PrincipledAcousticKnobs":
        valid = set(_KNOB_NAMES)
        unknown = sorted(set(overrides) - valid)
        if unknown:
            raise ValueError(f"Unknown PrincipledAcousticKnobs fields: {unknown}")
        return replace(self, **{k: _validate_unit(k, v) for k, v in overrides.items()})

    def lerp(self, other: "PrincipledAcousticKnobs", t: float) -> "PrincipledAcousticKnobs":
        if not isinstance(other, PrincipledAcousticKnobs):
            raise TypeError(f"Expected PrincipledAcousticKnobs, got {type(other).__name__}")
        alpha = _validate_unit("t", t)
        base_m = self.base_material if alpha == 0.0 else (other.base_material if alpha == 1.0 else None)
        return PrincipledAcousticKnobs(
            **{
                k_name: (1.0 - alpha) * getattr(self, k_name) + alpha * getattr(other, k_name)
                for k_name in _KNOB_NAMES
            },
            base_material=base_m,
        )

    def to_si_material(
        self,
        *,
        name: str = "custom_principled",
        category: str | None = None,
        base: "SIMaterialPrior | str | None" = None,
    ) -> "SIMaterialPrior":
        return SIMaterialPrior.from_knobs(self, name=name, category=category, base=base)


@dataclass(frozen=True)
class SIMaterialPrior:
    name: str
    category: str
    youngs_pa: float
    contact_modulus_pa: float
    poisson: float
    density_kg_m3: float
    loss_factor_eta: float
    porosity_fibrous: float
    surface_roughness_m: float
    scrape_strip: str
    eta_freq_exp: float = 0.0
    mu_static: float = 0.42
    mu_dynamic: float = 0.32
    fracture_energy_j_m2: float = 0.0
    viscosity_cst: float = 0.0
    surface_tension_n_m: float = 0.0
    grain_radius_m: float = 0.0
    # Mean indentation pressure at extensive plastic flow. Unspecified
    # materials retain their elastic contact law.
    indentation_hardness_pa: float = float("inf")
    # Optional ratio E_perp / E_loc preserved across contact_hardness edits & cross-category lerp.
    transverse_modulus_ratio: float | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        for fname in ("youngs_pa", "contact_modulus_pa", "density_kg_m3", "loss_factor_eta", "surface_roughness_m"):
            v = float(getattr(self, fname))
            if not isfinite(v) or v <= 0.0:
                raise ValueError(f"SIMaterialPrior.{fname} must be positive and finite, got {v!r}")
        for fname in ("eta_freq_exp", "fracture_energy_j_m2", "viscosity_cst", "surface_tension_n_m", "grain_radius_m"):
            v = float(getattr(self, fname))
            if not isfinite(v) or v < 0.0:
                raise ValueError(f"SIMaterialPrior.{fname} must be finite and non-negative, got {v!r}")
        phi = float(self.porosity_fibrous)
        if not isfinite(phi) or phi < 0.0 or phi > 1.0:
            raise ValueError(f"SIMaterialPrior.porosity_fibrous must be in [0, 1], got {phi!r}")
        mu_d, mu_s = float(self.mu_dynamic), float(self.mu_static)
        if not (isfinite(mu_d) and isfinite(mu_s)) or mu_d < 0.0 or mu_s < mu_d or mu_s > 2.5:
            raise ValueError(f"SIMaterialPrior friction must satisfy 0 <= mu_dynamic <= mu_static <= 2.5, got ({mu_d!r}, {mu_s!r})")
        nu = float(self.poisson)
        if self.category == "liquid":
            if not isfinite(nu) or nu != 0.5:
                raise ValueError(f"Liquid SIMaterialPrior requires poisson == 0.5, got {nu!r}")
        else:
            if not isfinite(nu) or nu < 0.0 or nu >= 0.5:
                raise ValueError(f"Solid SIMaterialPrior requires 0 <= poisson < 0.5, got {nu!r}")
        h_ind = float(self.indentation_hardness_pa)
        if not ((isinf(h_ind) and h_ind > 0.0) or (isfinite(h_ind) and h_ind > 0.0)):
            raise ValueError(f"SIMaterialPrior.indentation_hardness_pa must be > 0 or +inf, got {h_ind!r}")
        if self.transverse_modulus_ratio is not None:
            tr = float(self.transverse_modulus_ratio)
            if not isfinite(tr) or tr <= 0.0:
                raise ValueError(f"SIMaterialPrior.transverse_modulus_ratio must be positive finite, got {tr!r}")

    @property
    def contact_modulus_perp_pa(self):
        """Transverse indentation modulus for a broad face of wood stock."""
        if self.transverse_modulus_ratio is not None:
            return self.contact_modulus_pa * self.transverse_modulus_ratio
        return self.youngs_pa * (1.6 / 12.) if self.category == "wood" else self.contact_modulus_pa

    @property
    def is_liquid(self) -> bool:
        return self.category == "liquid"

    @property
    def bulk_modulus_pa(self) -> float:
        """Bulk modulus K in Pa (liquids store K directly in youngs_pa)."""
        if self.is_liquid:
            return self.youngs_pa
        denom = max(3.0 * (1.0 - 2.0 * self.poisson), 1.0e-9)
        return self.youngs_pa / denom

    @property
    def wave_speed_m_s(self):
        return sqrt(self.youngs_pa / self.density_kg_m3)

    @property
    def rigidity(self):
        return _knob(self.wave_speed_m_s, *_KNOB_LOG_RANGES["rigidity"])

    @property
    def density(self):
        return _knob(self.density_kg_m3, *_KNOB_LOG_RANGES["density"])

    @property
    def internal_damping(self):
        return _knob(self.loss_factor_eta, *_KNOB_LOG_RANGES["internal_damping"])

    @property
    def surface_roughness(self):
        return _knob(self.surface_roughness_m, *_KNOB_LOG_RANGES["surface_roughness"])

    @property
    def contact_hardness(self):
        return _knob(self.contact_modulus_pa, *_KNOB_LOG_RANGES["contact_hardness"])

    @property
    def friction(self):
        return min(1.0, max(0.0, (self.mu_dynamic - _MU_MIN) / _MU_SPAN)) if isfinite(self.mu_dynamic) else 0.0

    @property
    def shell_hollowness(self):
        """Intrinsic swatch is solid. Bind the dimensionless h/L when geometry is known."""
        return self.hollowness_for_aspect_ratio(1.0)

    @staticmethod
    def hollowness_for_aspect_ratio(h_over_length: float):
        if not isfinite(h_over_length) or h_over_length <= 0.0:
            raise ValueError(f"Aspect ratio must be finite and positive, got {h_over_length!r}")
        return min(1.0, max(0.0, -log10(h_over_length) / _HOLLOWNESS_DECADE_SPAN))

    @staticmethod
    def aspect_ratio_for_hollowness(hollowness: float) -> float:
        h = _validate_unit("shell_hollowness", hollowness)
        return 10.0 ** (-_HOLLOWNESS_DECADE_SPAN * h)

    @property
    def fluid_viscosity(self):
        return _knob_optional(self.viscosity_cst, *_KNOB_LOG_RANGES["fluid_viscosity"])

    @property
    def granular_coarseness(self):
        return _knob_optional(self.grain_radius_m, *_KNOB_LOG_RANGES["granular_coarseness"])

    @property
    def fracture_toughness(self):
        return _knob_optional(self.fracture_energy_j_m2, *_KNOB_LOG_RANGES["fracture_toughness"])

    def to_knobs(self, *, shell_hollowness: float = 0.0) -> PrincipledAcousticKnobs:
        """Export this SI material prior into the orthogonal `[0, 1]` Principled knob space."""
        return PrincipledAcousticKnobs(
            rigidity=self.rigidity,
            density=self.density,
            internal_damping=self.internal_damping,
            surface_roughness=self.surface_roughness,
            contact_hardness=self.contact_hardness,
            porosity_fibrous=min(1.0, max(0.0, float(self.porosity_fibrous))),
            friction=self.friction,
            fluid_viscosity=self.fluid_viscosity,
            granular_coarseness=self.granular_coarseness,
            fracture_toughness=self.fracture_toughness,
            shell_hollowness=shell_hollowness,
            base_material=self.name if self.name in SI_MATERIALS else None,
        )

    @classmethod
    def from_knobs(
        cls,
        knobs: PrincipledAcousticKnobs,
        *,
        name: str = "custom_principled",
        category: str | None = None,
        base: "SIMaterialPrior | str | None" = None,
    ) -> "SIMaterialPrior":
        """Compile an orthogonal `[0, 1]` `PrincipledAcousticKnobs` vector into SI physics.

        Unified phase contract: `fluid_viscosity > 0` selects the liquid phase (`category="liquid"`,
        `poisson=0.5`, positive surface tension, infinite indentation hardness); `fluid_viscosity == 0`
        selects a solid phase (`category != "liquid"`, `0 <= poisson < 0.5`, zero surface tension).
        """
        if not isinstance(knobs, PrincipledAcousticKnobs):
            raise TypeError(f"Expected PrincipledAcousticKnobs, got {type(knobs).__name__}")
        base_spec = base if base is not None else knobs.base_material
        ref = resolve_si_material(base_spec) if base_spec is not None else None
        is_liq = knobs.fluid_viscosity > 0.0
        if category is not None:
            if category == "liquid" and not is_liq:
                raise ValueError("category='liquid' requires fluid_viscosity > 0")
            if category != "liquid" and is_liq:
                raise ValueError(f"Non-liquid category {category!r} conflicts with fluid_viscosity > 0")
            cat = category
        elif is_liq:
            cat = "liquid"
        elif ref is not None and ref.category != "liquid":
            cat = ref.category
        else:
            cat = _infer_category(knobs)

        c_wave = _inv_knob(knobs.rigidity, *_KNOB_LOG_RANGES["rigidity"])
        rho = _inv_knob(knobs.density, *_KNOB_LOG_RANGES["density"])
        youngs = rho * (c_wave ** 2)
        e_loc = _inv_knob(knobs.contact_hardness, *_KNOB_LOG_RANGES["contact_hardness"])
        eta = _inv_knob(knobs.internal_damping, *_KNOB_LOG_RANGES["internal_damping"])
        rough = _inv_knob(knobs.surface_roughness, *_KNOB_LOG_RANGES["surface_roughness"])
        visc = _inv_knob(knobs.fluid_viscosity, *_KNOB_LOG_RANGES["fluid_viscosity"], zero_means_absent=True)
        grain_r = _inv_knob(knobs.granular_coarseness, *_KNOB_LOG_RANGES["granular_coarseness"], zero_means_absent=True)
        frac_g = _inv_knob(knobs.fracture_toughness, *_KNOB_LOG_RANGES["fracture_toughness"], zero_means_absent=True)
        mu_d = _MU_MIN + _MU_SPAN * knobs.friction
        mu_ratio = (ref.mu_static / max(ref.mu_dynamic, _MU_MIN)) if ref is not None else _DEFAULT_MU_RATIO
        mu_s = min(_MU_STATIC_MAX, max(mu_d, mu_d * mu_ratio))

        if cat == "liquid":
            poisson = 0.5
            surf_t = (ref.surface_tension_n_m if (ref is not None and ref.surface_tension_n_m > 0.0)
                      else max(0.020, 0.072 - 0.045 * knobs.fluid_viscosity))
            eta_exp = 0.0
            strip = ""
            hardness = float("inf")
            trans_ratio = None
        else:
            poisson = ref.poisson if (ref is not None and ref.category == cat) else _CATEGORY_POISSON.get(cat, 0.35)
            surf_t = 0.0
            eta_exp = ref.eta_freq_exp if (ref is not None and ref.category == cat) else _CATEGORY_ETA_EXP.get(cat, 0.0)
            strip = ref.scrape_strip if (ref is not None and ref.category == cat) else _CATEGORY_STRIP.get(cat, "sanded_acrylic")
            hardness = ref.indentation_hardness_pa if (ref is not None and ref.category == cat) else float("inf")
            trans_ratio = (
                ref.transverse_modulus_ratio
                if (ref is not None and ref.category == cat)
                else None
            )

        return cls(
            name=name,
            category=cat,
            youngs_pa=youngs,
            contact_modulus_pa=e_loc,
            poisson=poisson,
            density_kg_m3=rho,
            loss_factor_eta=eta,
            porosity_fibrous=knobs.porosity_fibrous,
            surface_roughness_m=rough,
            scrape_strip=strip,
            eta_freq_exp=eta_exp,
            mu_static=mu_s,
            mu_dynamic=mu_d,
            fracture_energy_j_m2=frac_g,
            viscosity_cst=visc,
            surface_tension_n_m=surf_t,
            grain_radius_m=grain_r,
            indentation_hardness_pa=hardness,
            transverse_modulus_ratio=trans_ratio,
        )

    def with_knobs(self, *, name: str | None = None, **overrides: float) -> "SIMaterialPrior":
        """Return a new SI material with only the specified `[0, 1]` Principled knobs modified orthogonally."""
        if "shell_hollowness" in overrides:
            raise ValueError(
                "shell_hollowness is a geometry aspect-ratio knob, not an intrinsic material field; "
                "apply it via SIMaterialPrior.aspect_ratio_for_hollowness() on BodyGeometrySpec"
            )
        valid = set(_KNOB_NAMES) - {"shell_hollowness"}
        unknown = sorted(set(overrides) - valid)
        if unknown:
            raise ValueError(f"Unknown PrincipledAcousticKnobs fields: {unknown}")
        clean = {k: _validate_unit(k, v) for k, v in overrides.items()}
        if not clean:
            return replace(self, name=name or self.name)

        c_wave = (
            _inv_knob(clean["rigidity"], *_KNOB_LOG_RANGES["rigidity"])
            if "rigidity" in clean else self.wave_speed_m_s
        )
        rho = (
            _inv_knob(clean["density"], *_KNOB_LOG_RANGES["density"])
            if "density" in clean else self.density_kg_m3
        )
        youngs = rho * (c_wave ** 2) if ("rigidity" in clean or "density" in clean) else self.youngs_pa
        e_loc = (
            _inv_knob(clean["contact_hardness"], *_KNOB_LOG_RANGES["contact_hardness"])
            if "contact_hardness" in clean else self.contact_modulus_pa
        )
        eta = (
            _inv_knob(clean["internal_damping"], *_KNOB_LOG_RANGES["internal_damping"])
            if "internal_damping" in clean else self.loss_factor_eta
        )
        rough = (
            _inv_knob(clean["surface_roughness"], *_KNOB_LOG_RANGES["surface_roughness"])
            if "surface_roughness" in clean else self.surface_roughness_m
        )
        phi = clean["porosity_fibrous"] if "porosity_fibrous" in clean else self.porosity_fibrous
        if "friction" in clean:
            mu_d = _MU_MIN + _MU_SPAN * clean["friction"]
            ratio = self.mu_static / max(self.mu_dynamic, _MU_MIN)
            mu_s = min(_MU_STATIC_MAX, max(mu_d, mu_d * ratio))
        else:
            mu_d, mu_s = self.mu_dynamic, self.mu_static
        visc = (
            _inv_knob(clean["fluid_viscosity"], *_KNOB_LOG_RANGES["fluid_viscosity"], zero_means_absent=True)
            if "fluid_viscosity" in clean else self.viscosity_cst
        )
        grain_r = (
            _inv_knob(clean["granular_coarseness"], *_KNOB_LOG_RANGES["granular_coarseness"], zero_means_absent=True)
            if "granular_coarseness" in clean else self.grain_radius_m
        )
        frac_g = (
            _inv_knob(clean["fracture_toughness"], *_KNOB_LOG_RANGES["fracture_toughness"], zero_means_absent=True)
            if "fracture_toughness" in clean else self.fracture_energy_j_m2
        )
        cat = self.category
        poisson = self.poisson
        surf_t = self.surface_tension_n_m
        eta_exp = self.eta_freq_exp
        strip = self.scrape_strip
        hardness = self.indentation_hardness_pa
        trans_ratio = self.transverse_modulus_ratio
        if "contact_hardness" in clean and self.category == "wood" and trans_ratio is None:
            # Preserve the stock wood transverse calibration ratio so editing contact_hardness
            # scales contact_modulus_perp_pa monotonically across the full [0, 1] range.
            trans_ratio = self.contact_modulus_perp_pa / self.contact_modulus_pa
        if "fluid_viscosity" in clean:
            if visc > 0.0:
                cat = "liquid"
                poisson = 0.5
                surf_t = surf_t if surf_t > 0.0 else max(0.020, 0.072 - 0.045 * clean["fluid_viscosity"])
                eta_exp = 0.0
                strip = ""
                hardness = float("inf")
                trans_ratio = None
            elif cat == "liquid":
                cat = _infer_category(self.to_knobs().with_overrides(**clean))
                poisson = _CATEGORY_POISSON.get(cat, 0.35)
                surf_t = 0.0
                eta_exp = _CATEGORY_ETA_EXP.get(cat, 0.0)
                strip = _CATEGORY_STRIP.get(cat, "sanded_acrylic")
                hardness = float("inf")
                trans_ratio = None

        return replace(
            self,
            name=name or f"{self.name}_edited",
            category=cat,
            youngs_pa=youngs,
            contact_modulus_pa=e_loc,
            poisson=poisson,
            density_kg_m3=rho,
            loss_factor_eta=eta,
            porosity_fibrous=phi,
            surface_roughness_m=rough,
            scrape_strip=strip,
            eta_freq_exp=eta_exp,
            mu_static=mu_s,
            mu_dynamic=mu_d,
            fracture_energy_j_m2=frac_g,
            viscosity_cst=visc,
            surface_tension_n_m=surf_t,
            grain_radius_m=grain_r,
            indentation_hardness_pa=hardness,
            transverse_modulus_ratio=trans_ratio,
        )

    def lerp(self, other: "SIMaterialPrior", t: float, *, name: str | None = None) -> "SIMaterialPrior":
        """Perceptually smooth (log-SI) interpolation between two valid SI materials."""
        if not isinstance(other, SIMaterialPrior):
            raise TypeError(f"Expected SIMaterialPrior, got {type(other).__name__}")
        alpha = _validate_unit("t", t)
        if alpha == 0.0:
            return replace(self, name=name) if name else self
        if alpha == 1.0:
            return replace(other, name=name) if name else other
        blended_knobs = self.to_knobs().lerp(other.to_knobs(), alpha)
        cross_phase = self.is_liquid != other.is_liquid
        if cross_phase:
            # Unified phase contract: solid for alpha < 0.5, liquid for alpha >= 0.5,
            # with continuous bulk modulus K across the phase boundary.
            if alpha < 0.5:
                blended_knobs = blended_knobs.with_overrides(fluid_viscosity=0.0)
                cat = self.category if not self.is_liquid else other.category
            else:
                if blended_knobs.fluid_viscosity == 0.0:
                    blended_knobs = blended_knobs.with_overrides(fluid_viscosity=_OPTIONAL_POS_FLOOR)
                cat = "liquid"
        else:
            cat = self.category if alpha < 0.5 else other.category

        base = self if alpha < 0.5 else other
        out = SIMaterialPrior.from_knobs(
            blended_knobs,
            name=name or f"lerp({self.name},{other.name},{alpha:.2f})",
            category=cat,
            base=base if base.category == cat else None,
        )
        if cat == "liquid":
            poisson = 0.5
            surf_t = (1.0 - alpha) * self.surface_tension_n_m + alpha * other.surface_tension_n_m
            if surf_t <= 0.0:
                surf_t = max(0.020, 0.072 - 0.045 * blended_knobs.fluid_viscosity)
            eta_exp = 0.0
            hardness = float("inf")
            trans_ratio = None
            youngs = out.youngs_pa
            if cross_phase:
                # Match bulk modulus K smoothly across solid <-> liquid boundary.
                k_a, k_b = self.bulk_modulus_pa, other.bulk_modulus_pa
                youngs = (k_a ** (1.0 - alpha)) * (k_b ** alpha)
        else:
            raw_nu = (1.0 - alpha) * self.poisson + alpha * other.poisson
            poisson = min(0.5 - 1.0e-6, raw_nu) if cross_phase else raw_nu
            surf_t = 0.0
            eta_exp = (1.0 - alpha) * self.eta_freq_exp + alpha * other.eta_freq_exp
            # Interpolate yield compliance (1 / H) continuously so finite <-> +inf hardness never jumps.
            comp_a = 0.0 if isinf(self.indentation_hardness_pa) else (1.0 / self.indentation_hardness_pa)
            comp_b = 0.0 if isinf(other.indentation_hardness_pa) else (1.0 / other.indentation_hardness_pa)
            comp = (1.0 - alpha) * comp_a + alpha * comp_b
            hardness = (1.0 / comp) if comp > 0.0 else float("inf")
            # Interpolate transverse contact ratio continuously across wood <-> isotropic boundaries.
            tr_a = self.contact_modulus_perp_pa / self.contact_modulus_pa
            tr_b = other.contact_modulus_perp_pa / other.contact_modulus_pa
            trans_ratio = (1.0 - alpha) * tr_a + alpha * tr_b
            youngs = out.youngs_pa
            if cross_phase:
                k_a, k_b = self.bulk_modulus_pa, other.bulk_modulus_pa
                k_blend = (k_a ** (1.0 - alpha)) * (k_b ** alpha)
                youngs = k_blend * 3.0 * (1.0 - 2.0 * poisson)

        mu_s = (1.0 - alpha) * self.mu_static + alpha * other.mu_static
        return replace(
            out,
            youngs_pa=youngs,
            poisson=poisson,
            eta_freq_exp=eta_exp,
            mu_static=max(out.mu_dynamic, mu_s),
            surface_tension_n_m=surf_t,
            indentation_hardness_pa=hardness,
            transverse_modulus_ratio=trans_ratio,
        )


# E and E_loc in Pa, density in kg/m³, roughness correlation length in m.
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

