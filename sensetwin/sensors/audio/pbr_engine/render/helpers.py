"""Helpers mechanisms for the acoustic renderer."""
from __future__ import annotations

import ctypes as C
import math
import numpy as np
from ..core.constants import AIR_IMPEDANCE, SR
from .constants import _CAPTIVE_RELAXATION_S
from ..evidence.selectors import contact_pair_names
from dataclasses import replace
from ..material.si.catalog import resolve_si_material


def _double_ptr(array: np.ndarray):
    """Address of a contiguous float64 buffer for the native ABI."""
    return array.ctypes.data_as(C.POINTER(C.c_double))


class HelpersMixin:
    @staticmethod
    def _budget_pressure(pressure, credit):
        """Limit cumulative squared pressure to the work credited up to each sample."""
        cost = pressure**2
        deficit = np.cumsum(cost - credit)
        excess = np.diff(np.maximum.accumulate(np.maximum(deficit, 0.)), prepend=0.)
        return np.where(excess > 0, np.copysign(np.sqrt(np.maximum(0., cost-excess)), pressure), pressure)

    @staticmethod
    def _contact_credit(obs):
        watts = np.maximum(obs.power_w_48k, 0.)
        for event in obs.events:
            at = round(event.time_s*SR)
            if 0 <= at < len(watts):
                watts[at] += SR*event.energy_j
        return watts*(AIR_IMPEDANCE/(2*math.pi))

    def _container_contact(self, obs, events, receiver):
        """Resolve a recorded tool–wall or cup–table event independently of the liquid or grain voice."""
        source_key, receiver_key = contact_pair_names(obs.scene_bodies)
        source = obs.scene_bodies.get(source_key,{})
        target = obs.scene_bodies.get("table" if receiver=="table" else receiver_key,{})
        dims = source.get("dims_m")
        surface = target.get("floor_dims_m") or target.get("dims_m")
        material = resolve_si_material(obs.source_body_material or
            (obs.secondary_material if obs.mechanism_kind=="fluid_basin_stir" else obs.primary_material))
        if not dims:
            side = (obs.mass_kg/material.density_kg_m3)**(1/3)
            dims = obs.specimen_dims_m or (side,)*3
        if not surface:
            surface = obs.table_dims_m if receiver=="table" else obs.support_dims_m
            surface = surface or (obs.support_length_m,2*obs.vessel_radius_m,obs.vessel_floor_thickness_m)
        substrate = (obs.table_material or "hardwood") if receiver=="table" else (obs.receiver_body_material or "ceramic")
        target_mat = resolve_si_material(target.get("material") or substrate)
        mass = source.get("mass_kg") or obs.mass_kg
        rigid = replace(obs, mechanism_kind="solid_block_slide_impact",events=events,
                        primary_shape="solid_block",primary_material=material.name,
                        primary_dims_m=dims,mass_kg=mass,primary_is_static=False,
                        secondary_shape="flat_plate",secondary_material=target_mat.name,
                        secondary_dims_m=surface,secondary_is_static=True,
                        target_mass_kg=target.get("mass_kg") or math.prod(surface)*target_mat.density_kg_m3,
                        support_boundary_b="fixed_static",power_w_48k=np.empty(0),
                        slip_speed_48k=np.empty(0),travel_speed_48k=np.empty(0),load_n_48k=np.empty(0))
        return self._render_principled_rigid_contact(rigid)[0]
