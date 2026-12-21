"""Soft mechanisms for the acoustic renderer."""
from __future__ import annotations

import math
import numpy as np
from ..core.constants import AIR_IMPEDANCE, SR
from .kernels.modes import listener_anchor, project_source
from .kernels.soft import compliant_rubbing
from .kernels.soft_deform import deforming_pressure, renewal_wave
from .kernels.deform import flexural_release, shell_buckling
from .kernels.patches import patch_excitation
from .pressure_budget import source_report
from dataclasses import replace
from ..material.si.catalog import resolve_si_material


def _material(obs):
    defaults = {
        "fabric_rub": "fabric", "fabric_drape": "fabric",
        "fabric_fold": "fabric", "open_cell_foam": "open_cell_foam",
        "yarn_creak": "braided_rope",
    }
    name = obs.primary_material
    if name == "wood_medium" and not obs.source_body_material:
        name = defaults.get(obs.soft_submode, name)
    return resolve_si_material(name)


def _board_dims(obs, props):
    board = obs.scene_bodies.get("board", {})
    return (props.get("board_dims_m") or board.get("dims_m")
            or obs.support_dims_m or (.35, .23, .018))


def _board_pressure(obs, wall, props):
    name = props.get("board_material")
    board = resolve_si_material(name) if name else wall
    scale = props.get("board_modulus_scale", 1.)
    board = replace(board, youngs_pa=board.youngs_pa * scale)
    dims = _board_dims(obs, props)
    span = math.sqrt(dims[0] * dims[1]) / 2
    pressure = project_source(
        flexural_release(obs.events, obs.n_samples, SR, board,
                          span, min(dims), loss=.09),
        obs, "board", "deforming_surface")
    if len(obs.aux_power_w_48k):
        hardness = math.sqrt(scale)
        power = np.maximum(obs.aux_power_w_48k, 0., dtype=float)
        v = power / max(obs.contact_mu * obs.mass_kg * 9.81, .001)
        exc = patch_excitation(
            v, board.surface_roughness_m, span / 2, SR, obs.seed + 1)
        band = (540. * hardness, 3600. * hardness)
        gain = math.sqrt(SR * AIR_IMPEDANCE * .004 / (4 * math.pi))
        scrape = gain * renewal_wave(power, exc, band, SR)
        pressure += project_source(scrape, obs, "board", "support")
    return pressure


def _piece(key, body):
    return key.startswith("piece_") and body.get("dims_m")


def _pieces(obs):
    return [body for key, body in sorted(obs.scene_bodies.items())
            if _piece(key, body)]


def _stock_dims(obs, surface):
    pieces = _pieces(obs)
    if pieces:
        default = pieces[0]["dims_m"]
    else:
        default = obs.specimen_dims_m or (.12, .065, .035)
    return sorted(surface.get("fragment_dims_m") or default)


def _cleave(obs, moving, surface):
    dims = _stock_dims(obs, surface)
    span = dims[-1]
    grain = surface.get("texture_scale", 1.)
    rng = np.random.default_rng(obs.seed)
    cracks = []
    bulk = [replace(e, energy_j=.5 * e.energy_j) for e in obs.events]
    spacing = moving.surface_roughness_m * grain
    count = max(2, round(math.sqrt(span / spacing)))
    speed = moving.wave_speed_m_s * math.sqrt(moving.loss_factor_eta)
    transit = span / speed
    for ev in sorted(bulk, key=lambda event: event.time_s):
        weights = rng.dirichlet(np.ones(count))
        times = rng.exponential(transit * grain, count - 1)
        delays = np.r_[0., np.cumsum(times)]
        cracks.extend(
            replace(ev, time_s=ev.time_s + dt, energy_j=ev.energy_j * w)
            for dt, w in zip(delays, weights))
    # The intact ligament clamps each half while the wedge opens.
    roots = (1.875, 4.694, 7.855, 10.996)
    body = flexural_release(bulk, obs.n_samples, SR, moving,
                            span, dims[0], loss=.10, roots=roots)
    fibres = flexural_release(cracks, obs.n_samples, SR, moving,
                              span * .58, dims[0] * .50, loss=.14, roots=roots)
    return project_source(body + fibres, obs, "deforming_surface")


def _fragment_length(obs, moving, event):
    span = min(obs.specimen_dims_m or (obs.char_length_m,))
    toughness = moving.fracture_energy_j_m2
    if not toughness:
        stiffness = moving.contact_modulus_pa * moving.surface_roughness_m
        toughness = stiffness * .01**2 / 2
    return min(span, math.sqrt(event.energy_j / toughness))


def _masses(pieces, weights, total):
    fixed = np.array([p.get("mass_kg") or 0. for p in pieces], dtype=float)
    missing = fixed <= 0.
    if missing.any():
        remaining = max(1.e-6, total - fixed.sum())
        fractions = weights[missing] / max(weights[missing].sum(), 1.e-12)
        fixed[missing] = remaining * fractions
    return np.maximum(fixed, 1.e-6)


def _fragments(obs, moving, event, rng, length):
    scale = length / moving.surface_roughness_m
    count = max(2, math.ceil(math.log2(1 + scale)))
    pieces = _pieces(obs) or [{}] * count
    weights = rng.dirichlet(np.ones(len(pieces)))
    masses = _masses(pieces, weights, obs.mass_kg)
    delay = 0.
    for piece, weight, mass in zip(pieces, weights, masses):
        size = piece.get("dims_m") or (length * weight**(1/3),) * 3
        speed = math.sqrt(2 * event.energy_j * weight / mass)
        fragment = replace(
            event, time_s=event.time_s + delay, contact=None,
            energy_j=event.energy_j * weight, v_impact_m_s=speed, tau_c_s=None)
        yield fragment, mass, size
        delay += min(size) / moving.wave_speed_m_s + 2 * speed * weight / 9.81


def _placed(obs, event):
    if event.position_m is not None:
        return event
    anchor = _surface_anchor(obs)
    if anchor is None:
        return event
    return replace(event, position_m=tuple(anchor))


def _surface_anchor(obs):
    scene = obs.scene_bodies.get("deforming_surface", {})
    anchor = scene.get("center_m")
    if anchor is None:
        return listener_anchor(obs, "deforming_surface")
    return anchor


def _strip(obs, moving, stock):
    if obs.soft_submode == "wood_fan_snap":
        return flexural_release(
            obs.events, obs.n_samples, SR, moving, .045, .0018, loss=.08)
    gauge = moving.surface_roughness_m * stock
    span = math.sqrt(gauge * moving.wave_speed_m_s / (2 * math.pi * 1800))
    return flexural_release(
        obs.events, obs.n_samples, SR, moving, span * stock**.25, gauge,
        max(.10, moving.loss_factor_eta))


def _in_window(event, obs):
    return (event.energy_j > 0 and event.time_s >= 0
            and round(event.time_s * SR) < obs.n_samples)


class SoftMixin:
    _observe_rub = None
    _observe_direct = None

    def _render_soft_deform_fracture(self, obs):
        listener_anchor(obs, "deforming_surface", "board", "support")
        return source_report(obs, *self._deformation_sources(obs))

    def _deformation_sources(self, obs):
        sub = obs.soft_submode
        if sub in {"paper_tear", "adhesive_peel"}:
            from .kernels.avalanche import render_avalanche

            pcm, meta = render_avalanche(obs, SR, 1.0)
            return project_source(pcm, obs, "deforming_surface"), meta
        if sub == "polymer_crinkle":
            y = project_source(
                shell_buckling(obs, SR), obs, "deforming_surface")
        else:
            y = self._surface(obs)
        return y, {"mechanism": sub, "events_count": len(obs.events)}

    def _surface(self, obs):
        moving = _material(obs)
        wall = resolve_si_material(obs.secondary_material)
        if obs.soft_submode == "porcelain_crush":
            bank = self._fixture_bank(obs, wall)
            burst, fragments = self._fracture_cascade(obs, moving, wall)
            y = compliant_rubbing(
                obs, moving, obs.power_w_48k, SR, obs.seed, bank, wall,
                observe=self._observe_rub, fragments=fragments)
            return y + burst
        pressure = self._bed_pressure(obs, moving)
        return pressure + self._release(obs, moving, wall)

    def _bed_pressure(self, obs, moving):
        return project_source(
            deforming_pressure(obs, moving, SR), obs, "deforming_surface")

    def _release(self, obs, moving, wall):
        surface = obs.scene_bodies.get("deforming_surface", {})
        if obs.soft_submode in {"slice_board_sweep", "crisp_fruit_slice"}:
            return _board_pressure(obs, wall, surface)
        if obs.soft_submode == "wood_cleave":
            return _cleave(obs, moving, surface)
        return self._strip_or_fixture(obs, moving, wall, surface)

    def _strip_or_fixture(self, obs, moving, wall, surface):
        if obs.soft_submode in {
                "velcro_rip", "rope_snap", "cardboard_score", "wood_fan_snap"}:
            y = _strip(obs, moving, surface.get("stock_scale", 1.))
            return project_source(y, obs, "deforming_surface")
        if obs.soft_submode == "open_cell_foam" or not obs.events:
            return 0.
        return self._render_modal_impacts(
            self._fixture_bank(obs, wall), obs.events, obs.n_samples,
            obs.mass_kg, moving, wall)

    def _fracture_cascade(self, obs, moving, wall):
        from .soft_fragment import direct_pressure

        result = np.zeros(obs.n_samples)
        fragments = []
        rng = np.random.default_rng(obs.seed)
        for event in sorted(obs.events, key=lambda e: e.time_s):
            if _in_window(event, obs):
                result += self._fragment_events(
                    obs, moving, wall, fragments, event, rng)
        result += direct_pressure(
            fragments, obs.n_samples, self._observe_direct)
        return result, fragments

    def _fragment_events(self, obs, moving, wall, fragments, event, rng):
        from ..physics.bodies import BodyGeometrySpec
        from ..physics.body import compile_body_resonator

        length = _fragment_length(obs, moving, event)
        result = np.zeros(obs.n_samples)
        if length <= 0:
            return result
        for ev, mass, size in _fragments(obs, moving, event, rng, length):
            fragment = BodyGeometrySpec(moving.name, "solid_block", mass, size)
            body = compile_body_resonator(moving, fragment)
            result += self._fragment_pressure(
                obs, ev, mass, moving, wall, body, fragments)
        return result

    def _fragment_pressure(self, obs, event, mass, moving, wall, body,
                           fragments):
        from .soft_fragment import Fragment

        fragment = Fragment(_placed(obs, event), mass, moving, wall)
        fragments.append(fragment)
        return self._render_modal_impacts(
            body, [fragment.half], obs.n_samples, mass, moving, wall,
            include_direct=False)
