"""Granular arrival branch: coarse-DEM scaling and causal reconciliation."""
from __future__ import annotations

import math
import re

import numpy as np

from ....material.si.catalog import resolve_si_material
from ....core.calibration import infer_coarse_dem_rate_scale
from ....core.observation import CausalSceneObservation, DiscreteStrikeEvent

from ...regex import SR
from ...dsp import _causal_one_pole_lp


def _stage_arrival_budget(ctx):
    """Install the arrival-budget callable on the scene context."""
    ctx._apply_arrival_budget = _ArrivalBudget(ctx)


class _ArrivalBudget:
    """Apply coarse-DEM scaling and causal arrival reconciliation."""

    def __init__(self, ctx):
        self.ctx = ctx
        resolved_particles = [
            body for name, body in sorted(ctx.bodies.items())
            if re.fullmatch(r"(?:bead|heap|scoop|rake)_\d+", name)
            and body.get("dims_m")
        ]
        ctx.resolved_particle_mat = None
        if resolved_particles:
            ctx.resolved_particle_mat = resolved_particles[0].get("material")
        ctx.src_geom_r = None
        source_geometry = ctx.sim_doc.get("source_geometry")
        if isinstance(source_geometry, dict):
            ctx.src_geom_r = ctx._finite_num(source_geometry.get("radius"))

    def __call__(self, base_obs: CausalSceneObservation):
        """Return the reconciled observation."""
        """Apply scaling and reconciliation without erasing independent work."""
        self._scale_grain(base_obs)
        if not self.ctx.arr_obs:
            return base_obs
        return self._reconcile(base_obs)

    def _scale_grain(self, base_obs):
        """Scale coarse DEM grains and synthesise the bed power when absent."""
        ctx = self.ctx
        if ctx.resolved_particle_mat:
            base_obs.primary_material = ctx.resolved_particle_mat
        has_source_radius = ctx.src_geom_r is not None and ctx.src_geom_r > 0.0
        if base_obs.grain_radius_m is None and has_source_radius:
            base_obs.grain_radius_m = ctx.src_geom_r
        extra = ctx.drv_extra_meta
        row = ctx.row
        sources = (ctx.sim_doc, extra.get("simulation"), extra,
                   row.get("simulation"), row, ctx.src_json_doc)
        radius = self._sim_radius(sources)
        if radius is None or radius <= 0.0:
            return
        grain = resolve_si_material(base_obs.primary_material)
        # Never divide sim_grain_radius_m by itself when obs.grain_radius_m
        # came from the DEM collider.
        converted_from_coarse = (
            base_obs.sim_grain_radius_m is not None
            and math.isclose(radius, base_obs.sim_grain_radius_m,
                             rel_tol=1.0e-3)
            and grain.grain_radius_m > 0.0
        )
        if converted_from_coarse:
            true_r = grain.grain_radius_m
            base_obs.grain_radius_m = true_r
        else:
            true_r = base_obs.grain_radius_m or grain.grain_radius_m or 0.004
        base_obs.grain_rate_scale = infer_coarse_dem_rate_scale(radius, true_r)
        grows = base_obs.grain_rate_scale > 1.0
        if grows and base_obs.grain_mass_kg is not None:
            same_mass = (
                base_obs.sim_grain_mass_kg is not None
                and math.isclose(base_obs.grain_mass_kg,
                                 base_obs.sim_grain_mass_kg,
                                 rel_tol=1.0e-3)
            )
            if converted_from_coarse or same_mass:
                coarse_mass = float(base_obs.grain_mass_kg)
                scale = float(base_obs.grain_rate_scale)
                base_obs.grain_mass_kg = coarse_mass / scale
        if not len(base_obs.grain_rate_hz_48k):
            base_obs.grain_rate_hz_48k = _causal_one_pole_lp(
                self._arrival_impulses(), 0.018)

    def _sim_radius(self, sources):
        """Return the first finite sim grain radius among evidence sources."""
        for src in sources:
            if not isinstance(src, dict):
                continue
            radius = self.ctx._finite_num(src.get("sim_grain_radius_m"))
            if radius is not None:
                return radius
        return None

    def _arrival_impulses(self):
        """Build a causal impulse train at strike or arrival samples."""
        ctx = self.ctx
        arrivals = np.zeros(ctx.n_samples, dtype=np.float64)
        if len(ctx.nz_ee):
            for i in ctx.nz_ee:
                sample = int(math.floor(float(ctx.t_d[i]) * SR))
                if 0 <= sample < ctx.n_samples:
                    arrivals[sample] += SR
            return arrivals
        if ctx.arr_obs:
            for rec in ctx.arr_obs:
                energy = float(rec.get("kinetic_arrival_j", 0.0) or 0.0)
                if energy > 1.0e-8:
                    sample = int(math.floor(float(rec["time_s"]) * SR))
                    if 0 <= sample < ctx.n_samples:
                        arrivals[sample] += SR
        return arrivals

    def _reconcile(self, base_obs):
        """Reconcile arrival packets against already-arrived work only."""
        ctx = self.ctx
        # Sort arrivals chronologically.
        sorted_ar = sorted(ctx.arr_obs, key=lambda x: float(x["time_s"]))
        t_ar = np.asarray(
            [float(x["time_s"]) for x in sorted_ar], dtype=np.float64)
        e_ar_orig = np.maximum(np.asarray(
            [float(x.get("kinetic_arrival_j", 0.0) or 0.0) for x in sorted_ar],
            dtype=np.float64), 0.0)
        if not bool(np.any(e_ar_orig > 1.0e-9)):
            return base_obs

        self.pkt_len = SR // 30
        self.pkt_dur = float(self.pkt_len) / float(SR)
        self.raw_bed = np.zeros(ctx.n_samples, dtype=np.float64)
        self.covered = np.zeros(ctx.n_samples, dtype=bool)
        self.valid_pkts = [
            (float(tk_a), float(ek_a))
            for tk_a, ek_a in zip(t_ar, e_ar_orig)
            if 0.0 <= float(tk_a) < ctx.duration_s and float(ek_a) > 0.0
        ]
        self.pkt_cursor = 0
        arr_events = self._event_timeline(base_obs)
        self._deposit_up_to(ctx.duration_s + 1.0)
        arr_events.sort(key=lambda x: x.time_s)
        bed_pw_48k = _causal_one_pole_lp(self.raw_bed, 0.010)
        self._combine_power(base_obs, bed_pw_48k)
        base_obs.events = arr_events
        material = base_obs.primary_material
        count = len(arr_events)
        base_obs.provenance_note = f"{material}_arrival_{count}impacts"
        return base_obs

    def _event_timeline(self, base_obs):
        """Build the strike timeline and debit already-arrived packets."""
        ctx = self.ctx
        arr_events = [
            ev for ev in base_obs.events
            if ev.event_role in {"set_down", "water_slap", "dry_chute_grain"}
        ]
        keep_existing = (
            base_obs.granular_submode in {"block_drop", "cup_shake"}
            and len(base_obs.events) > len(ctx.nz_ee)
        )
        if keep_existing:
            arr_events = sorted(base_obs.events, key=lambda e: e.time_s)
            for ev in arr_events:
                if ev.event_role == "grain" and ev.energy_j > 0.0:
                    self._debit(ev.time_s, float(ev.energy_j))
            return arr_events
        for i in ctx.nz_ee:
            te = float(ctx.t_d[i])
            duplicate = any(abs(ev.time_s - te) < 1.0e-4 for ev in arr_events)
            if te < 0.0 or te >= ctx.duration_s or duplicate:
                continue
            desired_j = float(ctx.ee_d[i])
            alloc_j = self._debit(te, desired_j)
            if alloc_j > 1.0e-9:
                arr_events.append(DiscreteStrikeEvent(
                    time_s=te, energy_j=alloc_j, event_role="grain"))
                continue
            if self._driver_pulse_gap(te) and float(ctx.pw_d[i]) > 1.0e-5:
                arr_events.append(DiscreteStrikeEvent(
                    time_s=te, energy_j=desired_j, event_role="grain"))
        return arr_events

    def _driver_pulse_gap(self, te):
        """Check that the strike is separated from the previous arrival packet."""
        if self.pkt_cursor == 0:
            return True
        last_arrival = self.valid_pkts[self.pkt_cursor - 1][0]
        return te > last_arrival + self.pkt_dur + 0.05

    def _deposit_up_to(self, t_limit):
        """Deposit every arrival packet that has arrived by t_limit."""
        while self._has_pending_packet(t_limit):
            tk_a, ek_a = self.valid_pkts[self.pkt_cursor]
            self.pkt_cursor += 1
            s0 = int(math.floor(tk_a * SR))
            s1 = min(self.ctx.n_samples, s0 + self.pkt_len)
            if s1 > s0:
                self.covered[s0:s1] = True
                self.raw_bed[s0:s1] += ek_a * float(SR) / float(self.pkt_len)

    def _has_pending_packet(self, t_limit):
        """Check for an arrival packet queued at or before t_limit."""
        if self.pkt_cursor >= len(self.valid_pkts):
            return False
        return self.valid_pkts[self.pkt_cursor][0] <= t_limit + 1.0e-12

    def _debit(self, te, desired_j):
        """Debit up to desired_j only from packets with tk_a <= te."""
        self._deposit_up_to(te)
        s_te = int(math.floor(te * SR))
        s_hi = min(self.ctx.n_samples, s_te + self.pkt_len)
        if s_te < 0 or s_te >= s_hi:
            return 0.0
        avail_j = float(np.sum(self.raw_bed[s_te:s_hi]) / SR)
        if avail_j <= 1.0e-12:
            return 0.0
        take_j = min(desired_j, avail_j)
        keep_frac = max(0.0, 1.0 - take_j / avail_j)
        self.raw_bed[s_te:s_hi] *= keep_frac
        return take_j

    def _combine_power(self, base_obs, bed_pw_48k):
        """Keep independent driver power outside covered arrival packets."""
        if len(base_obs.power_w_48k) == self.ctx.n_samples:
            independent = (base_obs.power_w_48k > 1.0e-9) & (~self.covered)
            base_obs.power_w_48k = np.where(
                independent, base_obs.power_w_48k, bed_pw_48k)
        else:
            base_obs.power_w_48k = bed_pw_48k
