"""Release metered sheet work into one compact emitter."""
import math

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR
from ...material.si.catalog import resolve_si_material
from ...physics.modal.plate import plate_work_fraction
from ..pressure_budget import pressure_samples
from .deform import _sheet_kernel, surface_radiation_efficiency
from .soft import sheet_gauge
from .soft_packets import accumulated, band_pulse, compact_wave


def _area(obs):
    scene = obs.scene_bodies.get("deforming_surface", {})
    dims = obs.specimen_dims_m or scene.get("dims_m") or ()
    valid = sorted(d for d in dims if math.isfinite(d) and d > 0.)
    return math.prod(valid[-2:]) if len(valid) >= 2 else 0.


def _sheet_radiation_scales(obs, material, gauge):
    """Sheet area and its mechanical/acoustic corner frequency."""
    area = _area(obs)
    if not (0 < gauge < math.inf and 0 < area < math.inf):
        return 0., 0.
    speed = math.sqrt(material.youngs_pa / (
        material.density_kg_m3 * (1. - material.poisson**2)))
    mechanical = area / (math.pi**2 * speed * gauge)
    acoustic = math.sqrt(area) / C_AIR
    return area, 1 / (2 * math.pi * (mechanical + acoustic))


def _material(obs):
    name = obs.primary_material
    if name and name != "wood_medium":
        return resolve_si_material(name)
    if obs.soft_submode == "paper_tear":
        return resolve_si_material("paper")
    return resolve_si_material(_backing(obs))


def _backing(obs):
    if obs.soft_submode == "adhesive_peel":
        return "adhesive_tape"
    return "thin_polymer_shell"


def _efficiency(obs, mat, gauge):
    if obs.soft_submode == "paper_tear":
        rigidity = mat.youngs_pa * gauge**3 / (12 * (1 - mat.poisson**2))
        radius = gauge / (2 * .023)
        bend = rigidity / (2 * radius**2)
        return bend / (bend + mat.fracture_energy_j_m2)
    area, corner = _sheet_radiation_scales(obs, mat, gauge)
    return surface_radiation_efficiency(mat, area, gauge, corner)


def _fracture(obs, sr):
    work = np.zeros(obs.n_samples)
    end = min(obs.duration_s, obs.n_samples / sr)
    for event in obs.events:
        if 0 <= event.time_s < end:
            at = min(len(work) - 1, round(event.time_s * sr))
            work[at] += max(event.energy_j, 0.)
    return work


def _power(obs, mat):
    if not len(obs.power_w_48k):
        return np.zeros(obs.n_samples)
    power = np.maximum(obs.power_w_48k, 0., dtype=float)
    if obs.contact_kd and obs.specimen_dims_m:
        power *= plate_work_fraction(
            mat, min(obs.specimen_dims_m), obs.contact_kd)
    return power


def _rate(power, tearing, tape, scale):
    drive = (power / .008)**.55
    if tape:
        return np.minimum(480., 220 + 180 * drive) / scale
    return np.where(tearing, np.minimum(340., 160 + 140 * drive),
                    np.minimum(220., 65 + 140 * drive))


def _snaps(work, counts, marks, signs):
    drive = np.zeros_like(work)
    at = np.flatnonzero(counts)
    pending = 0.
    start = 0
    for i, added in zip(at, accumulated(work, at)):
        pending += added
        for j in range(start, start + counts[i]):
            release = -math.expm1(-marks[j]**2) * pending
            pending -= release
            drive[i] += signs[j] * math.sqrt(release / counts[i])
        start += counts[i]
    return drive


def _renewals(seed, work, rate, sr):
    streams = np.random.SeedSequence(seed).spawn(4)
    timing, mark, polarity, texture = map(np.random.default_rng, streams)
    counts = timing.poisson(np.where(work > 0., rate / sr, 0.))
    number = int(counts.sum())
    marks = mark.lognormal(-.55**2, .55, number)
    signs = polarity.choice([-1., 1.], number)
    snaps = _snaps(.9 * work, counts, marks, signs)
    bed = .316 * np.sign(texture.standard_normal(len(work))) * np.sqrt(work)
    return snaps, bed, number


def _snap_pulse(mat, tearing, sr, ratio):
    mode = _sheet_kernel(mat, tearing, sr, ratio)
    band = band_pulse((650, 4800), sr)
    length = max(len(mode), len(band))
    pulse = np.zeros(length)
    pulse[:len(mode)] = mode
    pulse[:len(band)] += .24 * band / np.linalg.norm(band)
    return pulse


def _streams(mat, sr, ratio, tape, tearing, snaps, bed, macro):
    if tape:
        scale = math.sqrt(ratio)
        high = min(.44 * sr, 4800 / scale)
        pulse = band_pulse((min(high / 2, 650 / scale), high), sr)
        return (bed, pulse), (snaps, pulse), (macro, pulse)
    return (
        (bed, band_pulse((400, 3400), sr)),
        (np.where(tearing, 0., snaps), _snap_pulse(mat, False, sr, ratio)),
        (np.where(tearing, snaps, 0.), _snap_pulse(mat, True, sr, ratio)),
        (macro, _sheet_kernel(mat, np.any(tearing), sr, ratio)))


def render_avalanche(obs, sr, mic_gain):
    """Poisson onsets release only work accumulated through each onset."""
    mat = _material(obs)
    gauge = sheet_gauge(obs, mat)
    ratio = gauge / (.080 / mat.density_kg_m3)
    macro = np.sqrt(_fracture(obs, sr))
    paper = obs.soft_submode == "paper_tear"
    tape = obs.soft_submode == "adhesive_peel"
    tearing = paper & np.logical_or.accumulate(macro > 0)
    power = _power(obs, mat)
    active = power > np.where(tape | tearing, 1.e-5, 1.e-6)
    rate = _rate(power, tearing, tape, math.sqrt(ratio))
    snaps, bed, count = _renewals(
        obs.seed, np.where(active, power / sr, 0.), rate, sr)
    wave = compact_wave(*_streams(
        mat, sr, ratio, tape, tearing, snaps, bed, macro))
    efficiency = _efficiency(obs, mat, gauge)
    gain = mic_gain * math.sqrt(sr * AIR_IMPEDANCE * efficiency / (4*math.pi))
    return pressure_samples(gain * wave), {
        "mechanism": obs.soft_submode,
        "events_count": len(obs.events), "micro_snaps": count}
