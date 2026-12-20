"""Granular bed avalanche and scatter response."""
from __future__ import annotations

import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, C_AIR, RECEIVER_DISTANCE_M
from ...core.contact_law import hertz_duration, reduced_modulus
from ...physics.modal.plate import plate_work_fraction
from ...material.si.catalog import resolve_si_material
from scipy.signal import lfilter

from .deform import _sheet_kernel
from .deform import surface_radiation_efficiency
from .modes import band_filter, modal_kernel
from .soft import sheet_gauge
from .phases import event_phases
from ..pressure_budget import pressure_samples


# Unit-second-moment snap marks already carry the continuous-work integral.
# Assign 90% to snaps and the remainder to the independent bed. Keeping the
# bed amplitude at .316 leaves 0.000144 of relative headroom below unity.
_SNAP_WORK_SHARE = .9
_BED_AMPLITUDE = .316


def _sheet_radiation_scales(obs, material, gauge):
    """Actual sheet area and its mechanical/acoustic corner frequency."""
    dims = (obs.specimen_dims_m
            or obs.scene_bodies.get("deforming_surface", {}).get("dims_m"))
    sizes = sorted(float(value) for value in (dims or ())
                   if math.isfinite(value) and value > 0.0)
    if len(sizes) < 2 or not math.isfinite(gauge) or gauge <= 0.0:
        return 0.0, 0.0
    area = sizes[-1] * sizes[-2]
    if not math.isfinite(area) or area <= 0.0:
        return 0.0, 0.0
    length = math.sqrt(area)
    bending_speed = math.sqrt(
        material.youngs_pa / (material.density_kg_m3
                              * (1.0 - material.poisson ** 2)))
    # Square simply-supported plate fundamental, in series with the
    # airborne transit across the sheet. Both times are seconds.
    mechanical_time = length ** 2 / (
        math.pi ** 2 * bending_speed * gauge)
    acoustic_time = length / C_AIR
    frequency = 1.0 / (2.0 * math.pi
                       * (mechanical_time + acoustic_time))
    return area, frequency


def render_avalanche(obs, sr, mic_gain):
    """Compound Poisson release of local deformation work at moving creases or filaments."""
    n = obs.n_samples
    power = np.maximum(obs.power_w_48k, 0.) if len(obs.power_w_48k) else np.zeros(n)
    paper = obs.soft_submode == "paper_tear"
    adhesive = obs.soft_submode == "adhesive_peel"
    default_mat = "paper" if paper else ("adhesive_tape" if adhesive else "thin_polymer_shell")
    mat_name = obs.primary_material if (obs.primary_material and obs.primary_material != "wood_medium") else default_mat
    mat = resolve_si_material(mat_name)
    gauge = sheet_gauge(obs, mat)
    gauge_ratio = gauge / (.080 / mat.density_kg_m3)
    # Very thick stock moves some modes out of band. PSA backing sets the
    # peel-front correlation length and the cavitation bandwidth.
    adhesive_hi = min(.44*sr, 4800/math.sqrt(gauge_ratio))
    adhesive_lo = min(adhesive_hi/2, 650/math.sqrt(gauge_ratio))
    if obs.contact_kd and obs.specimen_dims_m:
        power = power*plate_work_fraction(mat,min(obs.specimen_dims_m),obs.contact_kd)
    # Accumulate coincident fracture records in JOULES before taking sqrt so splitting
    # one packet into two sub-records at the same sample never doubles acoustic energy.
    macro_j = np.zeros(n, dtype=np.float64)
    first = n
    clip_end = min(obs.duration_s, n / float(sr))
    for ev in obs.events:
        if not (0.0 <= ev.time_s < clip_end) or ev.energy_j <= 0.0:
            continue
        i = min(n - 1, int(round(ev.time_s * sr)))
        macro_j[i] += float(ev.energy_j)
        first = min(i, first)
    macro = np.sqrt(sr * macro_j)
    tearing = paper & (np.arange(n) >= first)
    threshold = np.where(adhesive | tearing, 1.e-5, 1.e-6)
    active = power > threshold
    drive = (power/.008)**.55
    if adhesive:
        rate = np.minimum(480., 220 + 180*drive)/math.sqrt(gauge_ratio)
    else:
        rate = np.where(tearing, np.minimum(340., 160 + 140*drive), np.minimum(220., 65 + 140*drive))
    counts_rng, mark_rng, sign_rng, bed_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(obs.seed).spawn(4)]
    counts = counts_rng.poisson(np.where(active, rate/sr, 0.))
    # Independent lognormal marks with unit second moment. Coincident snaps
    # have independent signs and add in energy.
    arrivals = np.repeat(np.flatnonzero(counts), counts[counts > 0])
    marks = mark_rng.lognormal(-.55**2, .55, len(arrivals)) * sign_rng.choice([-1., 1.], len(arrivals))
    impulses = np.bincount(arrivals, weights=marks*np.sqrt(power[arrivals]*sr/rate[arrivals]), minlength=n)
    if adhesive:
        response = band_filter(impulses, (adhesive_lo, adhesive_hi), sr)
    else:
        kernel = _sheet_kernel(mat, False, sr, gauge_ratio)
        response = lfilter(kernel, [1.], np.where(tearing, 0., impulses))
        if first < n and paper:
            response += lfilter(_sheet_kernel(mat, True, sr, gauge_ratio), [1.], np.where(tearing, impulses, 0.))
        response += .24*band_filter(impulses, (650, 4800), sr)
    bed = band_filter(bed_rng.standard_normal(n), (adhesive_lo, adhesive_hi) if adhesive else (400, 3400), sr)
    if paper:
        # Bending energy density D/(2R^2) competes with fracture work per area.
        rigidity = mat.youngs_pa*gauge**3/(12*(1-mat.poisson**2))
        # The outer cellulose fibre yields at approximately 2.3% strain.
        # Its limiting bend radius grows with gauge at fixed yield strain.
        crease_radius = gauge/(2*.023)
        bend_work = rigidity/(2*crease_radius**2)
        efficiency = bend_work/(bend_work+mat.fracture_energy_j_m2)
    else:
        area, frequency = _sheet_radiation_scales(obs, mat, gauge)
        efficiency = surface_radiation_efficiency(
            mat, area, gauge, frequency)
    gain = mic_gain*math.sqrt(AIR_IMPEDANCE*efficiency/(4*math.pi))
    y = np.where(active, gain*(
        math.sqrt(_SNAP_WORK_SHARE)*response
        + _BED_AMPLITUDE*bed*np.sqrt(power)), 0.)
    # Recorded fracture work is separate from the continuous deformation
    # meter. Release it at the measured time, even when the meter is absent.
    if first < n:
        if adhesive:
            y += gain*band_filter(macro, (adhesive_lo, adhesive_hi), sr)
        else:
            y += gain*lfilter(_sheet_kernel(mat, paper, sr, gauge_ratio), [1.], macro)
    return pressure_samples(y), {"mechanism": obs.soft_submode,
            "events_count": len(obs.events), "micro_snaps": int(counts.sum())}

def grain_response(grain, wall, span, gauge, sr, impact_speed, aspect, mass=None, *, tau_override=None):
    """Hertz force bandwidth in series with finite receiver radiation coherence."""
    radius = grain.grain_radius_m or .004
    mass = mass or 4*math.pi*grain.density_kg_m3*radius**3/3
    if tau_override is not None and math.isfinite(tau_override) and tau_override > 0.0:
        tau = float(tau_override)
    else:
        tau = hertz_duration(mass, radius, reduced_modulus(grain, wall), impact_speed)
    # Bending near field of a finite shell/plate has length of order sqrt(Lh).
    # Average the pulse over the acoustic transit across this radiating region.
    transit = 2*math.sqrt(span*gauge)/C_AIR
    grain_transit = 2*radius/math.sqrt(grain.youngs_pa/grain.density_kg_m3)
    corner = min(.21*sr, 1/(transit + grain_transit + 2*tau))
    # Kirchhoff receiver frequencies. Filter to representable modes (< 0.45*sr) BEFORE
    # choosing Weyl representatives so out-of-band modes never collapse to one Nyquist tone.
    flex = gauge*math.sqrt(wall.youngs_pa/(12*wall.density_kg_m3*(1-wall.poisson**2)))
    plate = math.pi*flex/(2*span**2)
    nyq_cap = 0.45 * sr
    # Select modes of the receiver once from its acoustic transit bandwidth.
    # The impacting grain weights these resonances via the Hertz bandwidth;
    # changing its density cannot retune the plate or skip a low-order mode.
    top = min(nyq_cap, max(1.5 / transit, plate * (4 + 4 / aspect**2)))
    if plate > nyq_cap:
        # Entire modal spectrum lies above Nyquist; retain a single band-edge representative.
        freq = np.array([nyq_cap], dtype=np.float64)
    else:
        m = np.arange(1, 1 + max(1, int(math.sqrt(top / plate))))
        n = np.arange(1, 1 + max(1, int(aspect * math.sqrt(top / plate))))
        modes = np.sort((plate * (m[:, None]**2 + (n / aspect)**2)).ravel())
        modes = modes[(modes > 0.0) & (modes <= min(top * (1.0 + 1.0e-12), nyq_cap))]
        if len(modes) == 0:
            freq = np.array([nyq_cap], dtype=np.float64)
        elif len(modes) <= 4:
            freq = modes.astype(np.float64, copy=True)
        else:
            indices = np.rint(np.geomspace(1, len(modes), 4)).astype(int) - 1
            freq = modes[np.unique(indices)].astype(np.float64, copy=True)
    # A grain can lose energy into the receiving wall within one wave transit.
    leak_time = 2*span/math.sqrt(wall.youngs_pa/wall.density_kg_m3)
    eta = grain.loss_factor_eta + wall.loss_factor_eta
    rt = math.log(1000)/(math.pi*eta*freq + 1/(leak_time+math.pi*transit))
    return tau, corner, freq, rt

def _bed_compression(obs, props, events, grain, sr, mic_gain, *, phase_seed):
    """Normal mode of the block supported by parallel Hertz force chains."""
    result = np.zeros(obs.n_samples)
    radius = obs.grain_radius_m
    depth = max(2*radius, props["bed_depth_m"])
    block = resolve_si_material(props["tool_material"])
    area = math.prod(obs.specimen_dims_m[:2]) if obs.specimen_dims_m else (obs.mass_kg/block.density_kg_m3)**(2/3)
    chains = max(1., area/(2*math.sqrt(3.)*radius**2))
    layers = depth/(2*radius)
    # F = K*x^(3/2); serial contact deflections add and parallel forces add.
    stiffness = (4/3)*reduced_modulus(grain, block)*math.sqrt(radius)*chains/layers**1.5
    wall = resolve_si_material(obs.receiver_body_material)
    length, width = (obs.support_dims_m or (props["receiver_span_m"],)*2)[:2]
    gauge = obs.vessel_floor_thickness_m
    floor_mass = wall.density_kg_m3*length*width*gauge/4
    # The loaded column is bounded by the block footprint. Grains away
    # from those force chains can slip relative to the moving floor.
    column_mass = .64*grain.density_kg_m3*depth*area
    flex = gauge*wall.wave_speed_m_s/math.sqrt(12*(1-wall.poisson**2))
    # Integral of squared curvatures for a bonded rectangular basin floor
    # with trial displacement sin²(pi*x/L) sin²(pi*y/W).
    omega = math.pi**2*flex*math.sqrt(16/3*(length**-4+width**-4)
                                     + 32/(9*length**2*width**2))
    floor_k = floor_mass*omega**2
    loss = wall.loss_factor_eta + grain.loss_factor_eta + obs.contact_mu
    phases = event_phases(phase_seed, len(events))
    for phase, e in zip(phases, events):
        at = round(e.time_s*sr)
        if not 0 <= at < obs.n_samples or e.energy_j <= 0:
            continue
        indentation = (2.5*e.energy_j/stiffness)**.4
        tangent = 1.5*stiffness*math.sqrt(indentation)
        # The layer stack and the bonded floor deflect in series. The
        # stroke loads their common normal mode; the floor radiates from
        # its exposed underside while the column moves with the block.
        effective_mass = obs.mass_kg + column_mass
        series_k = tangent*floor_k/(tangent+floor_k)
        frequency = min(.45*sr, math.sqrt(series_k/effective_mass)/(2*math.pi))
        transfer = 4*effective_mass*floor_mass/(effective_mass+floor_mass)**2
        decay = 1/(math.pi*frequency*loss)
        air_loss = -math.expm1(-AIR_IMPEDANCE*decay/(wall.density_kg_m3*gauge))
        efficiency = transfer*air_loss
        kernel = modal_kernel([frequency], [math.log(1000.)*decay], [1.], sr)[:obs.n_samples-at]
        gain = mic_gain*math.sqrt(sr*e.energy_j*AIR_IMPEDANCE*efficiency/(2*math.pi))
        result[at:at+len(kernel)] += phase*gain*kernel
    return result

def _bed_scatter(obs, props, events, grain, wall, sr, mic_gain, *, phase_seed):
    """Retarded sphere acceleration and finite sidewall radiation at one metre."""
    radius = obs.grain_radius_m
    gauge = obs.vessel_floor_thickness_m
    span = (obs.support_dims_m or (props["receiver_span_m"],))[0]
    rho_air = AIR_IMPEDANCE/C_AIR
    # The spherical slices delay the dipole pressure across one diameter.
    transit = 2*radius*sr/C_AIR
    u = np.minimum(1., np.arange(math.ceil(transit)+1)/transit)
    aperture = np.diff(u*u*(3-2*u))
    height = obs.support_dims_m[2] if obs.support_dims_m else obs.vessel_height_m
    # Sidewall displacement grows approximately quadratically above its
    # bonded foot. The buried fraction of modal kinetic energy scales as h^5.
    burial = min(1., props["bed_depth_m"]/height)
    eta = wall.loss_factor_eta + (obs.contact_mu+grain.loss_factor_eta)*burial**5
    panel_mass = wall.density_kg_m3*gauge*span*height/4
    mass = obs.grain_mass_kg or 4*math.pi*radius**3*grain.density_kg_m3/3
    transfer = 4*mass*panel_mass/(mass+panel_mass)**2
    result = np.zeros(obs.n_samples)
    phases = event_phases(phase_seed, len(events))
    for phase, event in zip(phases, events):
        at = round(event.time_s*sr)
        if not 0 <= at < len(result) or event.energy_j <= 0:
            continue
        velocity = event.v_impact_m_s or math.sqrt(2*event.energy_j/mass)
        tau = event.tau_c_s or hertz_duration(mass, radius, reduced_modulus(grain,wall), velocity)
        count = max(2, math.ceil(tau*sr))
        force = np.sin(math.pi*(np.arange(count)+.5)/count)**1.5
        force *= sr*math.sqrt(2*mass*event.energy_j)/force.sum()
        derivative = np.diff(force, prepend=0., append=0.)*sr
        direct = (np.convolve(derivative, aperture)*rho_air*radius**3
                  / (2*C_AIR*mass*math.sqrt(3)*RECEIVER_DISTANCE_M))
        # Surface collisions also send normal momentum to the receiver wall.
        _, corner, freq, _ = grain_response(grain, wall, span, gauge, sr, velocity,
                                             height/span, mass, tau_override=tau)
        decay = 1/(math.pi*freq*eta)
        air = -np.expm1(-AIR_IMPEDANCE*decay/(wall.density_kg_m3*gauge))
        weights = 1/np.sqrt(1+(freq/corner)**4)
        efficiency = transfer*np.average(air, weights=weights**2)
        wave = modal_kernel(freq, math.log(1000.)*decay, weights*np.sqrt(air), sr)
        size = min(len(wave),len(result)-at)
        gain = mic_gain*math.sqrt(sr*event.energy_j*AIR_IMPEDANCE*efficiency/(2*math.pi))
        result[at:at+size] += phase*gain*wave[:size]
        size = min(len(direct),len(result)-at)
        result[at:at+size] += phase*mic_gain*direct[:size]
    return result
