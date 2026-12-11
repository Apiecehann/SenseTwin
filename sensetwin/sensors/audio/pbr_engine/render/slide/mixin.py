"""Planar slide rendering for guided, rail and captive motion."""
from __future__ import annotations
import math
import numpy as np
from scipy.signal import butter
from ...core.constants import AIR_IMPEDANCE, C_AIR, SR
from ..constants import GLOBAL_MIC_GAIN, _CAPTIVE_RELAXATION_S
from ..kernels.patches import asperity_excitation
from ..pressure_budget import FULL_FIELD_CREDIT_SCALE
from ..spatial import listener_distance_scale
from scipy.signal import lfilter, sosfilt
from ..kernels.modes import (
    current_listener, listener_anchor, project_source,
    statistical_power_sum, traction_modes,
)
from dataclasses import replace
from ...material.si.catalog import resolve_si_material

from .captive import SlideCaptiveMixin
from .spatial import spatial_slide


class SlideMixin(SlideCaptiveMixin):
    def _spatial_slide(self, obs, plan, speed, power, travel, seed):
        return spatial_slide(self, obs, plan, speed, power, travel, seed)

    def _principled_slide(self, obs, plan, speed, power, seed, normal_share=None, signed_speed=None):
        listener_anchor(obs, "specimen", "support", "receiver")
        n = len(power)
        travel = np.cumsum(signed_speed if signed_speed is not None and len(signed_speed) == n else speed)/SR
        if plan.slider is not None:
            return self._spatial_slide(obs, plan, speed, power, travel, seed)
        grain = self.lib.eval_scrape_grain_envelope(plan.strip, travel, seed, plan.grain_depth)
        if (obs.mechanism_kind in {"planar_guided_slide","curved_track_roll","heavy_disc_precession"} or
                (obs.mechanism_kind=="solid_sphere_roll_collide" and obs.scene_bodies
                 and obs.primary_geometry_basis!="physical_spec")):
            # Consume the closed physics correlation spacing and contact
            # parameters read-only.
            spacing = plan.roughness_m/max(plan.bump_slope, np.finfo(float).eps)
            pore = max(resolve_si_material(obs.primary_material).porosity_fibrous,
                       resolve_si_material(obs.secondary_material).porosity_fibrous)
            corr = plan.correlation_m if plan.correlation_m > 0.0 else spacing * (1.0 - pore)
            noise = asperity_excitation(speed, corr, SR, seed)
        else:
            noise = np.random.default_rng(seed).standard_normal(n)
        lp = butter(4, min(plan.cutoff_hz, 0.45 * SR), fs=SR, output="sos")
        if plan.pressure_corner_hz > 0.0 and plan.pressure_corner_hz < 0.45 * SR:
            # Radiation from a fluctuating normal contact follows velocity
            # change. The finite patch bounds its acceleration bandwidth.
            hp = butter(1, plan.pressure_corner_hz, btype="highpass", fs=SR, output="sos")
            lp = np.vstack((lp, hp))
        # Unit noise-power calibration of the fixed filter is independent of the clip.
        impulse = np.zeros(max(64, math.ceil(10*SR/max(plan.cutoff_hz, 1.0))))
        impulse[0] = 1
        tex_norm = float(np.linalg.norm(sosfilt(lp, impulse)))
        tex = sosfilt(lp, noise) / max(tex_norm, 1.0e-15)
        drive = np.sqrt(power*np.maximum(grain, 0.))
        body = np.zeros(n)
        # Consume the compiled receiver bank read-only (dashpot loading is
        # already closed by the physics compile).
        bank = plan.receiver
        weights = bank.radiation_magnitude/np.sqrt(
            1+(bank.frequency_hz/max(plan.cutoff_hz, 1.0))**8)
        norm = max(float(np.sum(weights)), 1.e-15)
        exc_drive = noise * drive
        for hz, rt, gain in zip(bank.frequency_hz, bank.rt60_s, weights):
            if not (0.0 < hz < 0.495 * SR) or not (math.isfinite(rt) and rt > 0.0):
                continue
            # Unconditionally stable all-pass-derived modal bandpass: poles strictly at r*exp(+-j*w0),
            # |z| = r < 1 guaranteed across ALL (hz, rt, SR), exact Parseval white-noise power = b0!
            r_pole = min(max(math.exp(-math.log(1000.0) / max(SR * rt, 1.0)), 1.0e-4), 0.99999)
            w0 = 2.0 * math.pi * hz / SR
            b0 = 0.5 * (1.0 - r_pole * r_pole)
            b_res = np.array([b0, 0.0, -b0], dtype=np.float64)
            a_res = np.array([1.0, -2.0 * r_pole * math.cos(w0), r_pole * r_pole], dtype=np.float64)
            ka = 2*math.pi*hz*plan.baffle_radius_m/C_AIR
            directivity = 1+ka**2/(1+ka**2)
            body += (gain/norm)*math.sqrt(directivity/b0)*lfilter(b_res, a_res, exc_drive)
        slide = plan.pressure_per_sqrt_w*(math.sqrt(max(0.0, 1.0 - plan.structural_share))*tex*drive
                                         + math.sqrt(max(0.0, plan.structural_share))*sosfilt(lp, body))
        if current_listener() is not None:
            texture = plan.pressure_per_sqrt_w*math.sqrt(
                max(0.0, 1.0-plan.structural_share))*tex*drive
            modal = plan.pressure_per_sqrt_w*math.sqrt(
                max(0.0, plan.structural_share))*sosfilt(lp, body)
            slide = statistical_power_sum((
                project_source(texture, obs, "specimen", "support"), modal))
        if normal_share is None:
            if plan.pressure_credit_per_w is not None:
                credit = plan.pressure_credit_per_w*power
                credit = credit*listener_distance_scale(len(power))
                return self._budget_pressure(slide, credit)
            return slide
        # A coherent rolling patch drives normal tabletop motion directly.
        accel = butter(1, min(plan.cutoff_hz, 0.45 * SR), btype="highpass", fs=SR, output="sos")
        normal_filter = np.vstack((lp, accel))
        n_norm = float(np.linalg.norm(sosfilt(normal_filter, impulse)))
        normal_tex = sosfilt(normal_filter, noise) / max(n_norm, 1.0e-15)
        normal_pressure = normal_tex*drive
        if current_listener() is not None:
            normal_pressure = project_source(
                normal_pressure, obs, "specimen", "support")
        if obs.bowl_curvature_m and len(bank.frequency_hz):
            # The wall follows normal force below its first resonance too.
            # Only the portion inside the modal bandwidth drives a free ring.
            overlap = plan.cutoff_hz/np.hypot(plan.cutoff_hz, np.min(bank.frequency_hz))
            ring = traction_modes(bank, np.zeros(n), noise*drive, plan.cutoff_hz, SR)
            normal_pressure = math.sqrt(1-overlap**2)*normal_pressure + overlap*ring
        pressure = (np.sqrt(1-normal_share)*slide
                    + np.sqrt(normal_share)*plan.normal_pressure_per_sqrt_w*normal_pressure)
        credit = power * (FULL_FIELD_CREDIT_SCALE / SR)
        credit = credit*listener_distance_scale(len(power))
        return self._budget_pressure(pressure, credit)

    @staticmethod
    def _mount_pressure(velocity, obs, radius):
        if obs.support_dims_m is None and obs.specimen_dims_m is None:
            # A span-only observation specifies the legacy extended-leaf
            # approximation: refer the contact velocity to the RMS leaf speed.
            return (GLOBAL_MIC_GAIN*AIR_IMPEDANCE*velocity*
                    obs.support_length_m/(math.sqrt(3)*radius))
        # Compact baffled source at one metre: p = rho*A*dv/dt/(2*pi*r).
        # Limit the high-frequency impedance to the local plane-wave value.
        dims = obs.support_dims_m
        if obs.joint_submode=="hinge":
            # The moving leaf displaces the air. Project its largest face when
            # only the moving body's external envelope has been captured.
            dims = sorted(obs.specimen_dims_m,reverse=True) if obs.specimen_dims_m else dims
            span = dims[0] if dims else obs.support_length_m
            velocity = velocity*span/(math.sqrt(3)*radius)
        area = math.prod(dims[:2]) if dims else math.pi*radius**2
        tau = area/(2*math.pi*C_AIR)
        pole = 2*SR*tau
        pressure = lfilter([pole/(1+pole),-pole/(1+pole)],[1.,(1-pole)/(1+pole)],velocity)
        return GLOBAL_MIC_GAIN*AIR_IMPEDANCE*pressure

    @staticmethod
    def _captive_bank(bank, dashpot=0., stiffness=0.):
        # Distributed jaw and mating-surface losses act in parallel with the
        # body's intrinsic loss. Use a 3 ms amplitude relaxation time for the
        # loaded boundary (about 21 ms to -60 dB in the lossless-body limit).
        rate = math.log(1000.)/bank.rt60_s + 1./_CAPTIVE_RELAXATION_S
        if dashpot:
            rate += dashpot/(2*bank.mass_kg)
        frequencies = bank.frequency_hz
        if stiffness:
            frequencies = np.hypot(frequencies, np.sqrt(stiffness/bank.mass_kg)/(2*math.pi))
        return replace(bank, frequency_hz=frequencies, rt60_s=math.log(1000.)/rate,
                       loss_eta=rate/(math.pi*frequencies))
