"""Two body slide plan coordinator."""
from __future__ import annotations

from ..bank import ModalBank
from ..bodies import BodyGeometrySpec, _body_material
from .mode_banks import _stage_mode_banks
from .stages import (
    _stage_contact_fields,
    _stage_pressure_shares,
)
from .events import _stage_profile_shares, _stage_plan_assembly

from dataclasses import dataclass
from typing import Any


@dataclass
class SlidePlanState:
    """Contact, bank and share fields for one slide plan."""

    mat_a: Any
    mat_b: Any
    geom_a: Any
    geom_b: Any
    contact_mu: Any
    support_table: Any
    rolling: Any
    guided: Any
    fixture_mass_kg: Any
    contact_kd: Any
    preload_n: Any
    smooth_patch: Any
    edge_contact: Any
    rolling_friction_m: Any
    roll_radius_m: Any
    slider_material: Any


def compile_two_body_slide_plan(mat_a, mat_b, geom_a, geom_b, contact_mu, *,
                                support_table=None, rolling=False, guided=False,
                                fixture_mass_kg: float = 0.,
                                contact_kd: float | None = None,
                                preload_n: float | None = None,
                                smooth_patch: bool = False,
                                edge_contact: bool = False,
                                rolling_friction_m: float | None = None,
                                roll_radius_m: float | None = None,
                                slider_material: SIMaterialPrior | None = None):
    state = SlidePlanState(mat_a=mat_a, mat_b=mat_b, geom_a=geom_a, geom_b=geom_b, contact_mu=contact_mu, support_table=support_table, rolling=rolling, guided=guided, fixture_mass_kg=fixture_mass_kg, contact_kd=contact_kd, preload_n=preload_n, smooth_patch=smooth_patch, edge_contact=edge_contact, rolling_friction_m=rolling_friction_m, roll_radius_m=roll_radius_m, slider_material=slider_material)
    _stage_contact_fields(state)
    _stage_mode_banks(state)
    _stage_pressure_shares(state)
    _stage_profile_shares(state)
    return _stage_plan_assembly(state)
