"""The one radiation assumption and the statistical-source registry.

A1 is the single model for every resolved radiating surface: a one-metre
free-field pressure is the retarded Rayleigh integral of a physical surface or
volume motion, with rho0*omega/(4pi) = rho0*f/2:

    g = rho0*omega/(4pi) * integral_S phi exp(-jk(R-1))/R dS,
    p = Re(g) v + Im(g) a / omega.

The only free scale is the digital-full-scale-per-pascal conversion. Every
other number is either a measured physical input or a second radiation
assumption. The removed second assumptions stay in ``FORBIDDEN_TOKENS`` so a
new one cannot be added silently.

A phase-free source is a different class, not a second radiation model: a
fluid bubble stream, a pore jet, a granular bed and a fracture cascade cannot
be resolved from the Navier-Stokes or contact equations at this scale, so their
pressure is a statistical amplitude at the same one-metre receiver. They are
registered in ``STATISTICAL_SOURCES`` with the reason, exactly like a porous
layer. Their source strength is owned by the source model, not by a per-path
radiation gain.
"""
from __future__ import annotations

A1 = (
    "one Rayleigh-integral pressure operator, one unit-mass modal "
    "normalization, one physical source convention, one one-metre receiver "
    "convention, one loss derivation and one global unit conversion"
)

# Allowed inputs: measured data or a physical constant, never a pressure
# rescale. Each entry states the role and why it is not a second assumption.
ALLOWED_INPUTS = {
    "GLOBAL_MIC_GAIN": (
        "unit conversion",
        "digital full scale per pascal at the one-metre microphone; the "
        "single converter every voice shares",
    ),
    "_CAPTIVE_RELAXATION_S": (
        "physical time constant",
        "amplitude e-folding time of a mating interface; it sets a rate, "
        "not a pressure level",
    ),
    "grain_rate_scale": (
        "simulation input",
        "coarse DEM rate correction; it scales the number of events, not "
        "the pressure of an event",
    ),
    "SI_MATERIALS": (
        "measured material data",
        "resolved SI priors; they feed the same contact and acoustic "
        "equations",
    ),
    "scrape_strip": (
        "measured source spectrum",
        "the Clatter strip is measured surface texture; its level is a "
        "measured input to the same operator",
    ),
    "fluid_viscosity_from_metadata": (
        "measured input",
        "viscosity is a measured control input, not an acoustic assumption",
    ),
    "infer_coarse_dem_rate_scale": (
        "simulation input",
        "the DEM contraction is a simulation-side scale, not a pressure",
    ),
    "SHEAR_SOURCE_AMP": (
        "statistical source amplitude",
        "phase-free shear stream; its strength belongs to the fluid source "
        "model, not to a second radiation operator",
    ),
    "BUBBLE_SOURCE_AMP": (
        "statistical source amplitude",
        "phase-free bubble stream; its strength belongs to the fluid source "
        "model, not to a second radiation operator",
    ),
}

# A token is an assumption when it scales or normalizes the predicted
# pressure independently of the one operator. These were removed by the
# migration; reintroducing one fails the guard.
FORBIDDEN_TOKENS = {
    "_pressure_gain": (
        "a second gain stage that rescales the modal pressure (removed)"
    ),
    "pressure_norm": (
        "a global normalization of the summed radiated share (removed)"
    ),
    "panel_radiation": (
        "an area-efficiency estimate in place of the aperture (removed)"
    ),
}

# Files and tokens the migration still has to remove. Empty: every stage has
# landed; the statistical sources are a separate, registered class.
MIGRATION_ALLOWLIST: dict[str, set[str]] = {}

# Phase-free sources: the model cannot resolve individual vortices, bubbles,
# grains or cracks, so its pressure is a statistical amplitude. Each entry
# names where the strength lives and why a per-event resolution is not
# available.
STATISTICAL_SOURCES = {
    "fluid_shear": {
        "file": "core/calibration.py",
        "token": "shear_source",
        "reason": "shear turbulence is a phase-free flow-noise stream; the "
                  "engine does not solve Navier-Stokes",
    },
    "fluid_bubble": {
        "file": "core/calibration.py",
        "token": "bubble_source",
        "reason": "individual bubbles are not resolved; the SDT stream is a "
                  "statistical rate model",
    },
    "pore_jet": {
        "file": "physics/impact/volume.py",
        "token": "puff_pa_per_n",
        "reason": "independent pore exhausts add in power, like a porous "
                  "layer",
    },
    "granular_bed": {
        "file": "render/kernels/grain_render.py",
        "token": "grain_loss",
        "reason": "the bed is a contact-rate statistic, not a resolved "
                  "particle field",
    },
    "soft_fracture": {
        "file": "render/soft.py",
        "token": "soft_deform",
        "reason": "micro-crack and fibre events are a statistical cascade, "
                  "not a resolved fracture field",
    },
}


def is_allowed_input(name: str) -> bool:
    """Whether a named constant is a registered measured/physical input."""
    return name in ALLOWED_INPUTS


def migration_targets() -> dict[str, set[str]]:
    """Files that still carry a second assumption, and the tokens to remove."""
    return {path: set(tokens)
            for path, tokens in MIGRATION_ALLOWLIST.items()}
