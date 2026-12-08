"""Body resonator compilation."""
from __future__ import annotations

from __future__ import annotations
from .common import *  # noqa: F401,F403
from .body import BodyGeometrySpec, _body_material
from .modal.plate import *  # noqa: F401,F403
from .modal.plate import (_block_frequencies, _lid_modal_mass,
                          _loaded_cushion_modes, _participating_mass,
                          _plate_area_mean, _plate_f,
                          _plate_modal_mass, _plate_phi, _plate_scale,
                          _sealed_lid_modes, _table_modes, _wood_axes,
                          cantilever_bank, plate_work_fraction)
from .modal.rail import _rail_resonator, _wall_resonator
from .modal.shell import _shell_modes, _shear_patch
from .body_stages import _stage_geometry, _stage_body_modes
from .body_radiators import (
    _stage_mode_radiation,
    _stage_radiation_terms,
    _stage_resistance,
)

from dataclasses import dataclass
from typing import Any

from ..flow import StageFinished


@dataclass
class BodyResonatorState:
    """Geometry, mode and radiation fields for one body."""

    mat: Any
    geom: Any
    support_table: Any
    strike_points: Any
    contact_load: Any
    resolved_contact: Any
    strike_radii: Any
    structural_damping_scale: Any


def compile_body_resonator(mat: SIMaterialPrior, geom: BodyGeometrySpec,
                           support_table: BodyGeometrySpec | None = None,
                           strike_points: Sequence[tuple[float, float, float]] | None = None,
                           *, contact_load: tuple[BodyGeometrySpec, SIMaterialPrior] | None = None,
                           resolved_contact=False, strike_radii=None,
                           structural_damping_scale: float = 1.0):
    """Compile modal pressure readout and force pickups at each strike.

    Vessels measure z from their floor. Upright walls use centre-relative
    world (dx, dy, dz), with their foot at dz = -height/2.
    """
    """Compile modal pressure readout and force pickups at each strike.

    Vessels measure z from their floor. Upright walls use centre-relative
    world (dx, dy, dz), with their foot at dz = -height/2.
    """
    state = BodyResonatorState(mat=mat, geom=geom, support_table=support_table, strike_points=strike_points, contact_load=contact_load, resolved_contact=resolved_contact, strike_radii=strike_radii, structural_damping_scale=structural_damping_scale)
    try:
        _stage_geometry(state)
        _stage_body_modes(state)
        _stage_mode_radiation(state)
        _stage_radiation_terms(state)
        _stage_resistance(state)
    except StageFinished as done:
        return done.result
