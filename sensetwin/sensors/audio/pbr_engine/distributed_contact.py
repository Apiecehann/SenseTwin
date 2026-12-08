"""Compatibility facade for the distributed contact package."""
from __future__ import annotations

from dataclasses import replace
import math
import numpy as np
from scipy.signal import butter, lfilter, sos2zpk, sosfilt
from .layer2_principled import AIR_IMPEDANCE, C_AIR, hertz_duration, panel_radiation, reduced_modulus, plate_work_fraction
from .si_materials import resolve_si_material

from .contact.modes import (
    band_filter,
    modal_kernel,
    modal_overlap_factor,
    traction_modes,
    driven_modes,
)
from .contact.patches import (
    asperity_excitation,
    patch_excitation,
    spatial_renewal,
    patch_traction,
    joint_panel_pressure,
)
from .contact.fluid import (
    entrained_bubbles,
    air_column_noise,
    surface_bubbles,
    film_drain,
    liquid_entry,
)
from .contact.soft import (
    compliant_rubbing,
    limit_deformation_work,
    sheet_gauge,
    _pulse_train,
    deforming_pressure,
)
from .contact.deform import flexural_release, shell_buckling, _sheet_kernel
from .contact.grains import (
    render_avalanche,
    grain_response,
    _bed_compression,
    _bed_scatter,
)
from .contact.tracks import _resolved_grain_tracks, grain_impacts
from .contact.grain_render import render_grains

__all__ = [
    "band_filter",
    "modal_kernel",
    "modal_overlap_factor",
    "traction_modes",
    "driven_modes",
    "asperity_excitation",
    "patch_excitation",
    "spatial_renewal",
    "patch_traction",
    "joint_panel_pressure",
    "entrained_bubbles",
    "air_column_noise",
    "surface_bubbles",
    "film_drain",
    "liquid_entry",
    "compliant_rubbing",
    "limit_deformation_work",
    "sheet_gauge",
    "_pulse_train",
    "deforming_pressure",
    "flexural_release",
    "shell_buckling",
    "_sheet_kernel",
    "render_avalanche",
    "grain_response",
    "_bed_compression",
    "_bed_scatter",
    "_resolved_grain_tracks",
    "grain_impacts",
    "render_grains",
]
