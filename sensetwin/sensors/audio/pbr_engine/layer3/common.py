"""Shared imports and constants for the layer3 renderer package."""
from __future__ import annotations

import ctypes as C
from dataclasses import replace
import math
import os
from pathlib import Path
import sys
import zlib
from typing import Any

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from ..layer1_extractor import CausalSceneObservation, SR, resolve_strike_kinematics
from ..presets import PBRAcousticLibrary
from ..sim_bridge import SDTFluidControls
from ..distributed_contact import (driven_modes, spatial_renewal, modal_overlap_factor, traction_modes, patch_traction, asperity_excitation, band_filter, patch_excitation, panel_radiation, joint_panel_pressure, compliant_rubbing, film_drain, grain_impacts, entrained_bubbles, air_column_noise,
                                  liquid_entry, render_avalanche, render_grains, deforming_pressure,
                                  flexural_release, shell_buckling, limit_deformation_work, surface_bubbles)
from .. import layer2_principled as PrincipledLayer2
from ..layer2_principled import BodyGeometrySpec, CompiledImpactPlan, ImpactEvent
from ..loaded_contact import _reconstruct_residual_pulse
from ..si_materials import resolve_si_material
from ..evidence_geometry import contact_parameters, bearing_radius, contact_pair_names, material_name, tabletop_material_name

GLOBAL_MIC_GAIN = 0.186  # digital full scale per pascal at the one-metre virtual microphone
_CAPTIVE_RELAXATION_S = .003  # amplitude e-folding time of the jaw and mating interface



GLOBAL_MIC_GAIN = 0.186
_CAPTIVE_RELAXATION_S = .003
