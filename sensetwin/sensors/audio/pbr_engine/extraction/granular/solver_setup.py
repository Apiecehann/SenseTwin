"""Granular solver stages: scene and contact setup."""
import math
import re
import numpy as np
from ...evidence.vessels import funnel_head
from ...evidence.materials import material_name
from ...core.contact_law import hertz_duration, reduced_modulus
from ...material.si.catalog import resolve_si_material

from ...core.flow import StageFinished

from ...core.observation import DiscreteStrikeEvent
from ...core.constants import SR
from .surface import G, _discharge, _surface_materials

def _stage_scene_fields(state):
    """Resolve the granular scene, grain and receiver fields."""
    from ...core.observation import DiscreteStrikeEvent
    from ...core.constants import SR
    state.sim = state.scene["simulation"]
    state.geom = state.sim["source_geometry"]
    state.radius = state.geom.get("radius")
    if (not state.radius or state.radius <= 0 or not state.samples or "rotation" not in state.samples[0]
            or not all(state.geom.get(k, 0) > 0 for k in ("cup_radius", "cup_height", "receiver_radius", "receiver_height"))
            or not all(k in state.sim for k in ("fps", "source_count", "bed_count", "settled_source_fill_height_fraction",
                                          "settled_bed_fill_height_fraction"))):
        raise StageFinished((None))
    state.params = state.metadata.get("declared_physical_parameters", {})
    state.hints = _surface_materials(state.row, state.scene)
    grain_name = state.hints.get("particle") or {
        "rice": "fine_grain", "stone": "mineral_stone", "sand": "mineral_stone", "bead": "ceramic",
        "sunflower": "seed_grain", "chickpea": "bean_grain", "kidney": "bean_grain",
    }.get(state.geom.get("material")) or material_name(state.geom.get("material"))
    if not grain_name:
        raise StageFinished((None))
    state.grain = resolve_si_material(grain_name)
    state.volume = math.pi*state.radius**2*(4*state.radius/3 + 2*state.geom.get("half_length", 0.))
    state.source_count = state.sim["source_count"]
    state.bed_count = state.sim["bed_count"]
    if not state.sim.get("particle_count", state.source_count+state.bed_count):
        state.obs.verified_non_contact = True
        raise StageFinished((state.obs))
    state.rx = state.geom["receiver_radius"]
    state.rh = state.geom["receiver_height"]
    state.bed_depth = state.rh*state.sim["settled_bed_fill_height_fraction"]
    state.cup_r, state.cup_h = state.geom["cup_radius"], state.geom["cup_height"]
    state.fill = state.sim["settled_source_fill_height_fraction"]
    packed_volume = math.pi*(state.cup_r**2*state.cup_h*state.fill if state.source_count else state.rx**2*state.bed_depth)
    inventory = state.source_count or state.bed_count
    if packed_volume > 0 and inventory:
        state.volume = min(state.volume, .64*packed_volume/inventory)
    state.mass = state.volume * state.params.get("grain_density_kg_m3", state.grain.density_kg_m3)
    material_channels = {m for _, materials in state.channels for m in materials}
    state.kind = {k for k, _ in state.channels}
    state.funnel = funnel_head(state.obs.scene_bodies)
    state.wet = bool(state.scene.get("water_coupling", "fluid" in state.kind))
    state.water_depth = state.geom.get("water_depth_m", state.rh/2)
    state.wall = state.hints.get("receiver") or state.obs.receiver_body_material or "ceramic"
    state.source = state.hints.get("source") or state.obs.source_body_material or "glass"
    state.tool = state.hints.get("tool") or "steel"
    if state.wet:
        state.sub = "water_plunge"
    elif "steel block" in material_channels:
        state.sub = "block_drop"
    elif "cup wall" in material_channels:
        state.sub = "cup_shake"
    elif state.params.get("has_scoop"):
        state.sub = "scoop"
    elif state.params.get("has_cup"):
        state.sub = "shake_pour"
    elif state.funnel is not None:
        state.sub = "fine_funnel"
    elif "tray" in material_channels and not state.source_count:
        state.sub = "tray_roll"
        state.wall = state.hints.get("receiver") or state.obs.receiver_body_material or "hardwood"
    elif "bead" in material_channels and state.source_count:
        state.sub = "bead_dry_bowl"
    elif not state.source_count and state.bed_count:
        state.sub = "rake"
    else:
        state.sub = "mineral_pour"


def _stage_contact_setup(state):
    """Resolve contact partners, moduli and deposit helpers."""
    state.obs.primary_material = state.grain.name
    state.obs.secondary_material = "water_coffee" if state.wet else state.wall
    state.obs.source_body_material = state.source
    state.obs.receiver_body_material = state.wall
    state.obs.granular_submode = state.sub
    state.obs.grain_radius_m, state.obs.grain_mass_kg = state.radius, state.mass
    specimen = state.obs.scene_bodies.get("specimen", {})
    floor = specimen.get("floor_dims_m")
    cup_gauge = floor[2] if floor else state.obs.vessel_floor_thickness_m
    if specimen.get("mass_kg"):
        shell_area = math.pi*state.cup_r*(state.cup_r+2*state.cup_h)
        cup_gauge = min(cup_gauge, specimen["mass_kg"]/(resolve_si_material(state.source).density_kg_m3*shell_area))
    blade = next((p["dims_m"] for p in specimen.get("bound_parts", ())
                  if p.get("name", "").lower() == "blade" and p.get("dims_m")), None)
    tool_dims = floor or blade or state.obs.specimen_dims_m
    panels = [sorted(body["dims_m"], reverse=True) for name, body in state.obs.scene_bodies.items()
              if name.startswith("funnel_") and body.get("dims_m")]
    panel = max(panels, key=lambda d: d[0]*d[1]) if panels else None
    state.props = dict(frame_duration_s=1/state.sim["fps"], receiver_span_m=2*state.rx, cup_span_m=2*state.cup_r,
                 cup_gauge_m=cup_gauge, tool_span_m=max(tool_dims) if tool_dims else 2*state.cup_r,
                 tool_gauge_m=min(tool_dims) if tool_dims else state.obs.vessel_floor_thickness_m,
                 funnel_span_m=panel[0] if panel else 2*state.rx,
                 funnel_gauge_m=panel[2] if panel else state.obs.vessel_floor_thickness_m,
                 bed_depth_m=state.bed_depth, tool_material=state.tool,
                 funnel_material=state.hints.get("funnel") or "steel")
    state.obs.scene_bodies = dict(state.obs.scene_bodies, grain_contacts=state.props)
    state.obs.power_w_48k = np.zeros(state.obs.n_samples)
    state.obs.aux_power_w_48k = np.zeros(state.obs.n_samples)
    state.obs.grain_rate_hz_48k = np.zeros(state.obs.n_samples)
    state.pour_rng, state.contact_rng = (np.random.default_rng(seq) for seq in np.random.SeedSequence(state.obs.seed).spawn(2))
    state.frame = 1 / state.sim["fps"]
    partners = {"grain": state.wall, "submerged_floor": state.wall, "dry_chute_grain": state.source, "rim_packet": state.source,
                "grain_pair": state.grain.name, "tool_grain": state.tool, "bed_scatter": state.wall}
    state.moduli = {role: reduced_modulus(state.grain, resolve_si_material(name)) for role, name in partners.items()}
    def deposit(track, t, quantity):
        start = max(0, math.ceil(t*SR))
        stop = min(state.obs.n_samples, start + round(state.frame*SR))
        if stop > start:
            track[start:stop] += quantity / state.frame
    state.deposit = deposit
    def strike(t, work, speed, role):
        at = math.ceil(t*SR)
        if work > 0 and 0 <= at < state.obs.n_samples:
            tau = None
            if role in state.moduli and speed:
                # Equal spheres have reduced mass m/2 and curvature radius r/2.
                scale = .5 if role == "grain_pair" else 1.
                tau = hertz_duration(scale*state.mass, scale*state.radius, state.moduli[role], speed)
            state.obs.events.append(DiscreteStrikeEvent(at/SR, work, speed, tau, event_role=role))
    state.strike = strike
    state.poses = [s for s in state.samples if 0 <= s["time_s"] < state.obs.duration_s]
