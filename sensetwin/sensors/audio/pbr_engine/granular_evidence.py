"""Compatibility facade for the granular evidence package."""
from __future__ import annotations

import math
import re
import numpy as np
from .evidence_geometry import funnel_head, material_name
from .layer2_principled import hertz_duration, reduced_modulus
from .si_materials import resolve_si_material

from .granular.solver import solver_contacts
from .granular.surface import G, _discharge, _surface_materials

__all__ = ["G", "_discharge", "_surface_materials",
           "solver_contacts"]
