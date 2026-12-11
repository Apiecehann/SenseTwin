"""Render a container contact as a rigid impact.

A tool striking a wall, or a cup meeting the table, is a rigid contact that
the liquid or grain voice does not own. It is rendered as one, with the
container standing in for the struck surface.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..evidence.selectors import contact_pair_names
from ..material.si.catalog import resolve_si_material
from .kernels.phases import event_phases


class ContainerContactMixin:
    """Render the contact a body makes with its container."""

    def _container_contact(self, obs, events, receiver, *, phase_seed=None):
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
        pressure = self._render_principled_rigid_contact(rigid)[0]
        if phase_seed is not None:
            pressure = pressure * event_phases(phase_seed, 1)[0]
        return pressure
