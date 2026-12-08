"""Compatibility facade for the distributed contact package."""
from __future__ import annotations

from dataclasses import replace
import math
import numpy as np
from scipy.signal import butter, lfilter, sos2zpk, sosfilt
from .core.constants import AIR_IMPEDANCE, C_AIR
from .physics.contact import hertz_duration, reduced_modulus
from .physics.slide import panel_radiation
from .physics.modal.plate import plate_work_fraction
from .si_materials import resolve_si_material

from .render.kernels.modes import (
    band_filter,
    modal_kernel,
    modal_overlap_factor,
    traction_modes,
    driven_modes,
)
from .render.kernels.patches import (
    asperity_excitation,
    patch_excitation,
    spatial_renewal,
    patch_traction,
    joint_panel_pressure,
)
from .render.kernels.fluid import (
    entrained_bubbles,
    air_column_noise,
    surface_bubbles,
    film_drain,
    liquid_entry,
)
from .render.kernels.soft import (
    compliant_rubbing,
    limit_deformation_work,
    sheet_gauge,
    _pulse_train,
)
from .render.kernels.soft_deform import deforming_pressure
from .render.kernels.deform import (
    flexural_release,
    shell_buckling,
    _sheet_kernel,
)
from .render.kernels.grains import (
    render_avalanche,
    grain_response,
    _bed_compression,
    _bed_scatter,
)
from .render.kernels.tracks import _resolved_grain_tracks, grain_impacts
from .render.kernels.grain_render import render_grains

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
