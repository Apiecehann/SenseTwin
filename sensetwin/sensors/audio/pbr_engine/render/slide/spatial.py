"""Spatial slide fields: texture, modal body and junction release."""
from __future__ import annotations

import math
import zlib

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from ...core.constants import C_AIR, SR
from ...evidence.selectors import contact_pair_names
from ..kernels.modes import (
    current_listener, listener_anchor, modal_overlap_factor, project_source,
    statistical_power_sum, traction_modes,
)
from ..kernels.patches import patch_traction, spatial_renewal
from ..pressure_budget import FULL_FIELD_CREDIT_SCALE
from ..spatial import listener_distance_scale


def _hertz_width(plan):
    return 2 * plan.hertz_m_per_cuberoot_n * plan.reference_load_n ** (1 / 3)


def _shape_width(obs, plan, width):
    if obs.primary_shape == "solid_sphere":
        return _hertz_width(plan)
    if obs.primary_shape == "solid_cylinder":
        return 2*(obs.primary_radius_m or width/2)
    return width


def _contact_width(obs, plan, width):
    if obs.slide_submode in {"stylus", "ridged_scrape"}:
        return _hertz_width(plan)
    return _shape_width(obs, plan, width)


def _contact_geometry(obs, plan, speed):
    """Loaded contact width and footprint across the worn face."""
    load = plan.reference_load_n
    if len(obs.load_n_48k) == len(speed):
        load = obs.load_n_48k
    patch = np.minimum(
        plan.footprint_width_m / 2,
        plan.hertz_m_per_cuberoot_n * np.cbrt(np.maximum(load, 0.0)),
    )
    width = plan.footprint_width_m
    if obs.specimen_dims_m:
        width = sorted(obs.specimen_dims_m)[1]
    tool = obs.scene_bodies.get(contact_pair_names(obs.scene_bodies)[0], {})
    return load, patch, _contact_width(obs, plan, width), tool


def _surface_profile(lib, plan, travel, aperture, seed):
    """Weighted slope and curvature across the worn faces."""
    slope = np.zeros_like(travel)
    curvature = np.zeros_like(travel)
    profiles = plan.surface_profiles
    if not profiles:
        profiles = ((plan.strip, 1.0, plan.correlation_m),)
    norm = math.sqrt(sum(weight ** 2 for _, weight, _ in profiles))
    for index, (strip, weight, correlation) in enumerate(profiles):
        face_seed = zlib.crc32(str(index).encode(), seed)
        height_slope, bending = lib.spatial_profile(
            strip,
            travel,
            aperture,
            face_seed,
            correlation,
        )
        slope += weight / norm * height_slope
        curvature += weight / norm * bending
    return slope, curvature


def _renewal_fields(lib, plan, travel, speed, seed, width, patch, tool):
    """Correlation tracks, renewal rate and the loaded aperture."""
    tracks = np.maximum(1.0, width / plan.correlation_m)
    bristles = tool.get("bristle_count")
    if bristles:
        tracks = np.minimum(tracks, bristles)
    renewal = spatial_renewal(
        travel,
        plan.correlation_m,
        tracks,
        SR,
        speed,
        seed,
    )
    aperture = 2 * patch / np.cbrt(tracks)
    length = np.hypot(plan.correlation_m, aperture)
    cutoff = np.minimum(plan.cutoff_hz, speed / np.maximum(length, 1.0e-12))
    slope, curvature = _surface_profile(lib, plan, travel, aperture, seed)
    return tracks, renewal, aperture, cutoff, slope, curvature


def _radiation_filters(obs, width):
    """Baffled compaction, dipole and high-pass corner for the loaded face."""
    corner = C_AIR / (2 * math.pi * max(width / 2, 0.001))
    blend = min(corner, 0.45 * SR)
    radiation = butter(1, blend, btype="highpass", fs=SR, output="sos")
    dipole = radiation
    if obs.primary_shape == "flat_plate" and obs.primary_radius_m:
        if obs.primary_dims_m:
            edge_radius = math.sqrt(width * min(obs.primary_dims_m)) / 2
            edge_corner = C_AIR / (2 * math.pi * edge_radius)
            edge_blend = min(edge_corner, 0.45 * SR)
            dipole = butter(
                1,
                edge_blend,
                btype="highpass",
                fs=SR,
                output="sos",
            )
    compact = butter(1, blend, fs=SR, output="sos")
    return corner, radiation, dipole, compact


def _release_fields(plan, load, width, tracks, aperture, speed):
    """Coherent elastic release fraction and its corner."""
    coherent = plan.roughness_m / np.hypot(plan.roughness_m, aperture)
    contact_length = min(width, plan.footprint_width_m)
    contacts = tracks * max(1.0, contact_length / plan.correlation_m)
    summit = plan.summit_hertz_m_per_cuberoot_n * np.cbrt(
        np.maximum(load, 0.0) / contacts
    )
    passage = speed / np.maximum(2 * summit, 1.0e-12)
    release = plan.release_corner_hz * passage / np.hypot(
        plan.release_corner_hz,
        passage,
    )
    return coherent, release


def _modal_pressure(bank, radius, exc, impulses, release):
    """Piston-loaded modal velocity of one body."""
    corner = C_AIR / (2 * math.pi * max(radius, 0.001))
    blend = min(corner, 0.45 * SR)
    air = butter(1, blend, btype="highpass", fs=SR, output="sos")
    junctions = impulses * modal_overlap_factor(bank)
    return sosfilt(air, traction_modes(bank, exc, junctions, release, SR))


def _calibrated_branches(plan, power, direct, body, renewal, drive, radiation):
    """Scale each branch to its share of the delivered mechanical power."""
    modes = np.r_[plan.receiver.frequency_hz, plan.slider.frequency_hz]
    cutoff_env = min(np.min(modes, initial=plan.cutoff_hz), plan.cutoff_hz)
    alpha = -math.expm1(-min(cutoff_env, 1 / 0.02) / SR)

    def mean_square(values):
        return lfilter([alpha], [1.0, alpha - 1.0], values)

    reference = mean_square(power)
    moving = np.where(power > 0, np.arange(len(power)), 0)
    active = np.maximum.accumulate(moving)

    def calibrated(field, share):
        energy = mean_square(field ** 2)
        gain = np.sqrt(
            np.divide(
                reference,
                energy,
                out=np.zeros_like(power),
                where=energy > np.finfo(float).eps * reference,
            )
        )
        scale = plan.pressure_per_sqrt_w * math.sqrt(share)
        return field * gain[active] * scale

    texture_share = (1 - plan.click_share) * (1 - plan.structural_share)
    modal_share = (1 - plan.click_share) * plan.structural_share
    texture = calibrated(direct, texture_share)
    modal = calibrated(body, modal_share)
    edge = butter(2, min(0.45 * SR, plan.click_corner_hz), fs=SR, output="sos")
    clicks = np.diff(renewal * drive, prepend=0.0)
    pulse = calibrated(
        sosfilt(radiation, sosfilt(edge, clicks)),
        plan.click_share,
    )
    return texture, modal, pulse


def spatial_slide(mix, obs, plan, speed, power, travel, seed):
    """Render the three statistical surface fields of a planar slide."""
    listener_anchor(obs, "specimen", "support", "receiver")
    load, patch, width, tool = _contact_geometry(obs, plan, speed)
    tracks, renewal, aperture, cutoff, slope, curvature = _renewal_fields(
        mix.lib,
        plan,
        travel,
        speed,
        seed,
        width,
        patch,
        tool,
    )
    drive = np.sqrt(power)
    corner, radiation, dipole, compact = _radiation_filters(obs, width)
    diffuse = patch_traction(renewal * drive, cutoff, SR)
    velocity = np.diff(travel, prepend=0.0) * SR
    profile = curvature * velocity / (2 * math.pi * corner)
    near = (np.sqrt(tracks) * profile * drive + diffuse) / np.sqrt(1 + tracks)
    direct = sosfilt(np.vstack((compact, radiation, dipole)), near)
    exc = slope * drive / math.sqrt(2)
    coherent, release = _release_fields(
        plan,
        load,
        width,
        tracks,
        aperture,
        speed,
    )
    impulses = renewal * drive * np.sqrt(coherent / 2)
    contact = butter(2, min(0.45 * SR, plan.cutoff_hz), fs=SR, output="sos")
    exc = sosfilt(contact, exc)
    body = math.sqrt(1 - plan.slider_share) * _modal_pressure(
        plan.receiver,
        plan.baffle_radius_m,
        exc,
        impulses,
        release,
    )
    slider = math.sqrt(plan.slider_share) * _modal_pressure(
        plan.slider,
        plan.footprint_width_m / 2,
        exc,
        impulses,
        release,
    )
    texture, modal, pulse = _calibrated_branches(
        plan,
        power,
        direct,
        body - slider,
        renewal,
        drive,
        radiation,
    )
    if current_listener() is None:
        pressure = texture + modal + pulse
    else:
        pressure = statistical_power_sum((
            project_source(texture, obs, "specimen", "support"),
            modal,
            project_source(pulse, obs, "specimen", "support"),
        ))
    credit = min(
        plan.pressure_per_sqrt_w ** 2, FULL_FIELD_CREDIT_SCALE / SR)
    credit = credit * listener_distance_scale(obs.n_samples)
    return mix._budget_pressure(pressure, credit * power)
