"""Compliant rubbing and deformation pressure."""
from __future__ import annotations

import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE
from ...physics.modal.plate import plate_work_fraction

from .modes import project_source
from .patches import asperity_excitation, patch_excitation
from .soft_packets import band_pulse, compact_wave, crossings


def _wall_fraction(material, wall, bank):
    if wall is None or bank is None:
        return 0.
    skin_z = material.density_kg_m3 * material.wave_speed_m_s
    wall_z = wall.density_kg_m3 * wall.wave_speed_m_s
    return skin_z / (skin_z + wall_z)


def _porous_corner(material, span):
    slow = material.wave_speed_m_s * math.sqrt(1 - material.porosity_fibrous)
    if material.category == "fabric":
        return slow / (math.sqrt(2 * (1 + material.poisson)) * math.pi * span)
    return slow / (2 * span)


def _rubbing_corner(material, dims):
    span = math.sqrt(material.surface_roughness_m * min(dims))
    porous = material.category in {"fabric", "porous_soft"}
    if porous and material.porosity_fibrous > .5:
        return _porous_corner(material, span)
    return _solid_corner(material, span, max(dims))


def _solid_corner(material, span, length):
    if material.category == "fabric":
        shear = material.wave_speed_m_s / math.sqrt(2 * (1 + material.poisson))
        return shear / (8 * length)
    if material.category == "elastomer":
        length = span
    return material.wave_speed_m_s / (4 * length)


def _speed(obs, power):
    work_speed = power / max(obs.mass_kg * 9.81 * obs.contact_mu,
                             np.finfo(float).eps)
    if len(obs.slip_speed_48k) != len(power):
        return work_speed
    slip = np.abs(obs.slip_speed_48k)
    if obs.soft_submode in {"open_cell_foam", "fabric_fold", "fabric_drape",
                            "dough_roll", "yarn_creak"}:
        return np.where(slip > 0, slip, work_speed)
    return slip


def _excitation(obs, speed, cell, dims, sr, seed):
    if (obs.soft_submode == "slice_board_sweep"
            or obs.joint_submode == "cork_bottle"):
        span = np.clip(math.sqrt(cell * min(dims)), 50.e-6, 300.e-6)
        return patch_excitation(speed, span, sorted(dims)[1], sr, seed)
    return asperity_excitation(speed, cell, sr, seed)


def _skin(obs, material, dims, drive, sr):
    corner = np.clip(_rubbing_corner(material, dims), 30., sr / 4)
    band = (corner / math.sqrt(2), corner * math.sqrt(2))
    texture = compact_wave((drive, band_pulse(band, sr)))
    loss = -math.expm1(-math.pi * material.loss_factor_eta)
    efficiency = loss * (1 - material.porosity_fibrous) / 3
    efficiency *= plate_work_fraction(
        material, min(dims), obs.contact_kd or 0.)
    pressure = texture * math.sqrt(AIR_IMPEDANCE * efficiency / (4 * math.pi))
    return project_source(pressure, obs, "deforming_surface", "specimen")


def compliant_rubbing(obs, material, power, sr, seed, bank=None, wall=None,
                      *, observe=None, fragments=()):
    """Partition one signed renewal drive before either readout."""
    if not fragments and not np.any(power > 0):
        return np.zeros(obs.n_samples)
    volume = obs.mass_kg / material.density_kg_m3
    dims = obs.specimen_dims_m or (volume**(1/3),) * 3
    drive = _renewals(obs, power, material, dims, sr, seed)
    share = _wall_fraction(material, wall, bank)
    pressure = _skin(obs, material, dims, drive * math.sqrt(1 - share), sr)
    if share:
        from ..soft_fixture import fixture_pressure, solve

        waves = drive * math.sqrt(share / sr)
        source, strikes = solve(bank, sr, waves, fragments)
        _observe_wall(observe, pressure, source, share, strikes, fragments)
        pressure += fixture_pressure(bank, source + strikes, sr)
    return pressure


def _renewals(obs, power, material, dims, sr, seed):
    if not np.any(power > 0):
        return np.zeros(obs.n_samples)
    power = np.maximum(power, 0., dtype=float)
    slopes = _excitation(
        obs, _speed(obs, power), material.surface_roughness_m, dims, sr, seed)
    return crossings(power, slopes)


def _observe_wall(observe, pressure, source, share, strikes, fragments):
    if observe is not None:
        observe(pressure.copy(), source.copy(), share, strikes.copy(),
                tuple(item.half for item in fragments))


def sheet_gauge(obs, material):
    """Identify flat stock using the resolved sheet gauge."""
    dims = sorted(obs.specimen_dims_m or ())
    # Unresolved office stock has a basis weight of 80 g per square metre.
    nominal = .080 / material.density_kg_m3
    gauge = dims[0] if _flat(dims) else nominal
    props = obs.scene_bodies.get("deforming_surface", {})
    return props.get("thickness_m", gauge*props.get("stock_scale", 1.))


def _flat(dims):
    return len(dims) > 1 and dims[0] < .025 * dims[1]


def _pulse_train(events, n, sr):
    joules = np.zeros(n)
    for event in events:
        i = round(event.time_s*sr)
        if 0 <= i < n:
            joules[i] += max(0., event.energy_j)
    return np.sqrt(sr*joules)
