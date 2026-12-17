"""Soft mechanisms for the acoustic renderer."""
from __future__ import annotations

import math
import numpy as np
from ..core.constants import AIR_IMPEDANCE, SR
from ..physics.bodies import BodyGeometrySpec
from .constants import GLOBAL_MIC_GAIN, _CAPTIVE_RELAXATION_S
from ..physics.bank import ModalBank
from .kernels.modes import (
    band_filter, current_listener, listener_anchor, project_source,
)
from ..physics.body import compile_body_resonator
from .kernels.soft import compliant_rubbing, limit_deformation_work
from .kernels.soft_deform import deforming_pressure
from .kernels.deform import flexural_release, shell_buckling
from .kernels.patches import patch_excitation
from .kernels.grains import render_avalanche
from dataclasses import replace
from ..material.si.catalog import resolve_si_material


class SoftMixin:
    def _render_soft_deform_fracture(self, obs):
        listener_anchor(obs, "deforming_surface", "board", "support")
        pcm, meta = self._deformation_sources(obs)
        return limit_deformation_work(pcm, obs, SR, GLOBAL_MIC_GAIN), meta

    def _deformation_sources(self, obs):
        sub = obs.soft_submode
        if sub in {"paper_tear","adhesive_peel"}:
            pcm, meta = render_avalanche(obs, SR, GLOBAL_MIC_GAIN)
            return project_source(pcm, obs, "deforming_surface"), meta
        if sub == "polymer_crinkle":
            y = project_source(
                shell_buckling(obs, SR), obs, "deforming_surface")
            y = GLOBAL_MIC_GAIN*y
            return (.88*np.tanh(y/.88)).astype(np.float32), {"mechanism":sub, "events_count":len(obs.events)}
        default = {"fabric_rub":"fabric","fabric_drape":"fabric","fabric_fold":"fabric",
                   "open_cell_foam":"open_cell_foam","yarn_creak":"braided_rope"}
        name = obs.primary_material
        if name=="wood_medium" and not obs.source_body_material:
            name = default.get(sub,name)
        moving = resolve_si_material(name)
        wall = resolve_si_material(obs.secondary_material)
        props = obs.scene_bodies.get("deforming_surface", {})
        stock = props.get("stock_scale", 1.)
        if sub == "porcelain_crush":
            bank = self._fixture_bank(obs,wall)
            y = GLOBAL_MIC_GAIN*compliant_rubbing(obs,moving,obs.power_w_48k,SR,obs.seed,bank,wall)
            y += self._fracture_cascade(obs,moving,wall,bank)
            return (.95*np.tanh(y/.95)).astype(np.float32), {"mechanism":sub,"events_count":len(obs.events)}
        y = project_source(
            deforming_pressure(obs, moving, SR), obs, "deforming_surface")
        if sub in {"slice_board_sweep","crisp_fruit_slice"}:
            # The knife strikes the wooden board independently of the cut face.
            board = resolve_si_material(props["board_material"]) if props.get("board_material") else wall
            board = replace(board, youngs_pa=board.youngs_pa*props.get("board_modulus_scale", 1.))
            dims = (props.get("board_dims_m") or obs.scene_bodies.get("board", {}).get("dims_m")
                    or obs.support_dims_m or (.35,.23,.018))
            span = math.sqrt(dims[0]*dims[1])/2
            y += project_source(
                flexural_release(obs.events, obs.n_samples, SR, board,
                                  span, min(dims), loss=.09),
                obs, "board", "deforming_surface")
            if len(obs.aux_power_w_48k):
                # Many blade-edge contacts across the wood grain share a dry
                # high-frequency scrape; harder grain shortens each indentation.
                hardness = math.sqrt(props.get("board_modulus_scale", 1.))
                power = np.maximum(obs.aux_power_w_48k, 0.)
                v = power / max(obs.contact_mu*obs.mass_kg*9.81, .001)
                exc = patch_excitation(v, board.surface_roughness_m, span/2, SR, obs.seed+1)
                scrape = math.sqrt(AIR_IMPEDANCE*.004/(4*math.pi))*band_filter(
                    exc*np.sqrt(power), (540.*hardness, 3600.*hardness), SR)
                y += project_source(scrape, obs, "board", "support")
        elif sub == "wood_cleave":
            y *= GLOBAL_MIC_GAIN
            y += self._fracture_cascade(obs,moving,wall,self._fixture_bank(obs,wall))
            return (.88*np.tanh(y/.88)).astype(np.float32), {"mechanism":sub,"events_count":len(obs.events)}
        elif sub == "wood_fan_snap":
            y += project_source(
                flexural_release(obs.events, obs.n_samples, SR, moving,
                                  .045, .0018, loss=.08),
                obs, "deforming_surface")
        elif sub in {"velcro_rip","rope_snap","cardboard_score"}:
            # A released bundle or crease has a small free bending length.
            # Flexural frequency decreases as geometrically similar bundles thicken.
            gauge = moving.surface_roughness_m*stock
            span = math.sqrt(gauge*moving.wave_speed_m_s/(2*math.pi*1800))*stock**.25
            y += project_source(
                flexural_release(obs.events, obs.n_samples, SR, moving,
                                  span, gauge,
                                 max(.10, moving.loss_factor_eta)),
                obs, "deforming_surface")
        elif obs.events and sub != "open_cell_foam":
            y += self._render_modal_impacts(self._fixture_bank(obs,wall),obs.events,obs.n_samples,
                                            obs.mass_kg,moving,wall)/GLOBAL_MIC_GAIN
        y *= GLOBAL_MIC_GAIN
        return (.88*np.tanh(y/.88)).astype(np.float32), {"mechanism":sub,"events_count":len(obs.events)}

    def _fracture_cascade(self, obs, moving, wall, bank):
        if obs.soft_submode == "wood_cleave":
            # Longitudinal splitting launches a flexural wave into each half.
            # Delay the smaller fibre failures by crack travel across the grain.
            pieces = [body["dims_m"] for key, body in obs.scene_bodies.items()
                      if key.startswith("piece_") and body.get("dims_m")]
            surface = obs.scene_bodies.get("deforming_surface", {})
            dims = sorted(surface.get("fragment_dims_m") or
                          (pieces[0] if pieces else obs.specimen_dims_m or (.12,.065,.035)))
            span = dims[-1]
            grain = obs.scene_bodies.get("deforming_surface", {}).get("texture_scale",1.)
            rng = np.random.default_rng(obs.seed)
            cracks = []
            for ev in sorted(obs.events, key=lambda event: event.time_s):
                count = max(2, round(math.sqrt(span/(moving.surface_roughness_m*grain))))
                weights = rng.dirichlet(np.ones(count))
                # A crack is fastest along the grain. Local bridging delays
                # failures across fibres; the first release is at the observed time.
                transit = span/(moving.wave_speed_m_s*math.sqrt(moving.loss_factor_eta))
                delays = np.r_[0., np.cumsum(rng.exponential(transit*grain, count-1))]
                cracks.extend(replace(ev, time_s=ev.time_s+dt, energy_j=ev.energy_j*w)
                              for dt,w in zip(delays, weights))
            # While opening, each half is clamped at the intact ligament
            # and free at the wedge. Use cantilever, not simply-supported roots.
            roots = (1.875, 4.694, 7.855, 10.996)
            body = project_source(
                flexural_release(obs.events,obs.n_samples,SR,moving,
                                  span,dims[0],loss=.10,roots=roots),
                obs, "deforming_surface")
            fibres = project_source(
                flexural_release(cracks,obs.n_samples,SR,moving,
                                  span*.58,dims[0]*.50,loss=.14,roots=roots),
                obs, "deforming_surface")
            return GLOBAL_MIC_GAIN*(body+fibres)
        pieces = [v for k,v in sorted(obs.scene_bodies.items()) if k.startswith("piece_") and v.get("dims_m")]
        result = np.zeros(obs.n_samples)
        rng = np.random.default_rng(obs.seed)
        # Pre-compute authored mass total so missing fragment masses never exceed parent mass.
        authored_masses = [float(p["mass_kg"]) for p in pieces if p.get("mass_kg")]
        authored_sum = sum(authored_masses)
        missing_count = sum(1 for p in pieces if not p.get("mass_kg"))
        remaining_mass = max(1.0e-6, obs.mass_kg - authored_sum) if pieces else obs.mass_kg
        for event in obs.events:
            if event.energy_j <= 0.0:
                continue
            span = min(obs.specimen_dims_m or (obs.char_length_m,))
            toughness = moving.fracture_energy_j_m2
            if not toughness:
                toughness = moving.contact_modulus_pa*moving.surface_roughness_m*0.01**2/2
            area = event.energy_j/toughness
            length = min(span,math.sqrt(area))
            if length <= 0:
                continue
            count = len(pieces) or max(2,math.ceil(math.log2(1+length/moving.surface_roughness_m)))
            weights = rng.dirichlet(np.ones(count))
            missing_w_sum = sum(float(weights[i]) for i in range(count) if pieces and not pieces[i].get("mass_kg"))
            delay = 0.
            for i, weight in enumerate(weights):
                piece = pieces[i] if pieces else {}
                if piece.get("mass_kg"):
                    mass = float(piece["mass_kg"])
                elif pieces and missing_count > 0:
                    mass = remaining_mass * (float(weight) / max(missing_w_sum, 1.0e-12))
                else:
                    mass = obs.mass_kg * float(weight)
                mass = max(mass, 1.0e-6)
                size = piece.get("dims_m") or (length*weight**(1/3),)*3
                speed = math.sqrt(2*event.energy_j*weight/mass)
                ev = replace(event,time_s=event.time_s+delay,energy_j=event.energy_j*weight,
                             v_impact_m_s=speed,tau_c_s=None)
                fragment = BodyGeometrySpec(moving.name,"solid_block",mass,size)
                fragment_bank = compile_body_resonator(moving,fragment)
                # Emit direct compression wave ONCE per fragment contact (include_direct=True on full ev,
                # modal banks split half-and-half without duplicating the direct wave).
                result += self._render_modal_impacts(fragment_bank,[replace(ev,energy_j=ev.energy_j/2)],
                                                     obs.n_samples,mass,moving,wall,include_direct=False)
                result += self._render_modal_impacts(bank,[replace(ev,energy_j=ev.energy_j/2)],
                                                     obs.n_samples,mass,moving,wall,include_direct=False)
                # Single direct compression wave carrying full fragment energy once.
                empty_bank = ModalBank(
                    np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros((1, 0)), (), np.zeros(0)
                )
                direct = self._render_modal_impacts(
                    empty_bank, [ev], obs.n_samples, mass, moving, wall,
                    include_direct=True)
                result += project_source(
                    direct, obs, "deforming_surface",
                    event=ev if ev.position_m else None)
                delay += min(size)/moving.wave_speed_m_s + 2*speed*weight/9.81
        return result
