"""Planar slide rendering for guided, rail and captive motion."""
from __future__ import annotations
import math
import numpy as np
from scipy.signal import butter
from ...core.constants import AIR_IMPEDANCE, C_AIR, SR
from ..constants import GLOBAL_MIC_GAIN, _CAPTIVE_RELAXATION_S
from ..kernels.patches import asperity_excitation
from scipy.signal import lfilter, sosfilt
from ..kernels.modes import (
    current_listener, listener_anchor, project_source,
    statistical_power_sum, traction_modes,
)
from dataclasses import replace
from ...material.si.catalog import resolve_si_material

from .captive import SlideCaptiveMixin
from .spatial import spatial_slide
from .reuse import modal_response


def _travel(speed, signed_speed, n):
    if signed_speed is not None and len(signed_speed) == n:
        speed = signed_speed
    return np.cumsum(speed) / SR


def _uses_roughness(obs):
    if obs.mechanism_kind == "solid_sphere_roll_collide":
        return (obs.scene_bodies
                and obs.primary_geometry_basis != "physical_spec")
    return obs.mechanism_kind in {
        "planar_guided_slide", "curved_track_roll", "heavy_disc_precession",
    }


def _noise(obs, plan, speed, seed, n):
    if not _uses_roughness(obs):
        return np.random.default_rng(seed).standard_normal(n)
    corr = plan.correlation_m
    if not corr > 0.0:
        spacing = plan.roughness_m / max(plan.bump_slope, np.finfo(float).eps)
        pore = max(
            resolve_si_material(obs.primary_material).porosity_fibrous,
            resolve_si_material(obs.secondary_material).porosity_fibrous,
        )
        corr = spacing * (1.0 - pore)
    return asperity_excitation(speed, corr, SR, seed)


def _texture_filter(plan):
    lp = butter(4, min(plan.cutoff_hz, 0.45 * SR), fs=SR, output="sos")
    if 0.0 < plan.pressure_corner_hz < 0.45 * SR:
        # The finite patch bounds the acceleration bandwidth.
        hp = butter(1, plan.pressure_corner_hz, btype="highpass",
                    fs=SR, output="sos")
        return np.vstack((lp, hp))
    return lp


def _texture(filters, impulse, noise):
    norm = float(np.linalg.norm(sosfilt(filters, impulse)))
    return sosfilt(filters, noise) / max(norm, 1.0e-15)


def _valid_mode(hz, rt):
    return 0.0 < hz < 0.495 * SR and 0.0 < rt < math.inf


def _mode(hz, rt, weight, radius, excitation):
    # Stable modal bandpass with white-noise power b0.
    decay = math.exp(-math.log(1000.0) / max(SR * rt, 1.0))
    pole = min(max(decay, 1.0e-4), 0.99999)
    w0 = 2.0 * math.pi * hz / SR
    b0 = 0.5 * (1.0 - pole * pole)
    b_res = np.array([b0, 0.0, -b0], dtype=np.float64)
    a_res = np.array([1.0, -2.0 * pole * math.cos(w0), pole * pole],
                     dtype=np.float64)
    ka = 2 * math.pi * hz * radius / C_AIR
    directivity = 1 + ka**2 / (1 + ka**2)
    scale = weight * math.sqrt(directivity / b0)
    return scale * lfilter(b_res, a_res, excitation)


def _body(plan, excitation):
    bank = plan.receiver
    ratio = bank.frequency_hz / max(plan.cutoff_hz, 1.0)
    weights = bank.radiation_magnitude / np.sqrt(1 + ratio**8)
    norm = max(float(np.sum(weights)), 1.e-15)
    body = np.zeros(len(excitation))
    for hz, rt, gain in zip(bank.frequency_hz, bank.rt60_s, weights):
        if _valid_mode(hz, rt):
            body += _mode(hz, rt, gain / norm, plan.baffle_radius_m,
                          excitation)
    return body


def _mix_slide(obs, plan, tex, drive, body):
    # Keep each branch's multiplication order for sample-exact replay.
    scale = plan.pressure_per_sqrt_w
    diffuse = math.sqrt(max(0.0, 1.0 - plan.structural_share))
    modal = math.sqrt(max(0.0, plan.structural_share))
    if current_listener() is None:
        return scale * (diffuse * tex * drive + modal * body)
    texture = scale * diffuse * tex * drive
    return statistical_power_sum((
        project_source(texture, obs, "specimen", "support"),
        scale * modal * body,
    ))


def _normal_pressure(obs, plan, lp, impulse, noise, drive):
    accel = butter(1, min(plan.cutoff_hz, 0.45 * SR), btype="highpass",
                   fs=SR, output="sos")
    pressure = _texture(np.vstack((lp, accel)), impulse, noise) * drive
    if current_listener() is not None:
        pressure = project_source(pressure, obs, "specimen", "support")
    return _wall_response(obs, plan, pressure, noise, drive)


def _wall_response(obs, plan, pressure, noise, drive):
    bank = plan.receiver
    if obs.bowl_curvature_m and len(bank.frequency_hz):
        # Only the portion inside the modal bandwidth drives a free ring.
        cutoff = plan.cutoff_hz
        overlap = cutoff / np.hypot(cutoff, np.min(bank.frequency_hz))
        ring = traction_modes(bank, np.zeros(len(drive)), noise * drive,
                              cutoff, SR)
        return math.sqrt(1 - overlap**2) * pressure + overlap * ring
    return pressure


def _radiating_face(obs, velocity, radius):
    dims = obs.support_dims_m
    if obs.joint_submode == "hinge":
        # Use the moving leaf's largest face when dimensions are known.
        dims, span = _leaf_dimensions(obs)
        velocity = velocity * span / (math.sqrt(3) * radius)
    area = math.prod(dims[:2]) if dims else math.pi * radius**2
    return area, velocity


def _leaf_dimensions(obs):
    if obs.specimen_dims_m:
        dims = sorted(obs.specimen_dims_m, reverse=True)
    else:
        dims = obs.support_dims_m
    return dims, dims[0] if dims else obs.support_length_m


class SlideMixin(SlideCaptiveMixin):
    def _spatial_slide(self, obs, plan, speed, power, travel, seed):
        return spatial_slide(self, obs, plan, speed, power, travel, seed)

    def _principled_slide(self, obs, plan, speed, power, seed,
                          normal_share=None, signed_speed=None):
        listener_anchor(obs, "specimen", "support", "receiver")
        n = len(power)
        travel = _travel(speed, signed_speed, n)
        if plan.slider is not None:
            return self._spatial_slide(obs, plan, speed, power, travel, seed)
        grain = self.lib.eval_scrape_grain_envelope(
            plan.strip, travel, seed, plan.grain_depth)
        del travel
        noise = _noise(obs, plan, speed, seed, n)
        lp = _texture_filter(plan)
        length = math.ceil(10 * SR / max(plan.cutoff_hz, 1.0))
        impulse = np.zeros(max(64, length))
        impulse[0] = 1
        tex = _texture(lp, impulse, noise)
        drive = np.sqrt(power * np.maximum(grain, 0.))
        del grain
        body = sosfilt(lp, modal_response(_body, plan, noise * drive))
        slide = _mix_slide(obs, plan, tex, drive, body)
        del tex, body
        if normal_share is None:
            return slide
        normal = _normal_pressure(obs, plan, lp, impulse, noise, drive)
        gain = np.sqrt(normal_share) * plan.normal_pressure_per_sqrt_w
        return np.sqrt(1 - normal_share) * slide + gain * normal

    @staticmethod
    def _mount_pressure(velocity, obs, radius):
        if obs.support_dims_m is None and obs.specimen_dims_m is None:
            # A span-only observation specifies the legacy extended-leaf
            # approximation: refer the contact velocity to the RMS leaf speed.
            return (GLOBAL_MIC_GAIN*AIR_IMPEDANCE*velocity*
                    obs.support_length_m/(math.sqrt(3)*radius))
        # Compact baffled source at one metre: p = rho*A*dv/dt/(2*pi*r).
        # Limit the high-frequency impedance to the local plane-wave value.
        area, velocity = _radiating_face(obs, velocity, radius)
        tau = area / (2 * math.pi * C_AIR)
        pole = 2 * SR * tau
        gain = pole / (1 + pole)
        pressure = lfilter([gain, -gain], [1., (1 - pole) / (1 + pole)],
                           velocity)
        return GLOBAL_MIC_GAIN * AIR_IMPEDANCE * pressure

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
            offset = np.sqrt(stiffness / bank.mass_kg) / (2 * math.pi)
            frequencies = np.hypot(frequencies, offset)
        return replace(bank, frequency_hz=frequencies,
                       rt60_s=math.log(1000.)/rate,
                       loss_eta=rate/(math.pi*frequencies))
