"""Work-driven sheet buckling, pore flow and granular contact radiation."""
from dataclasses import replace
import math

import numpy as np
from scipy.signal import butter, lfilter, sos2zpk, sosfilt

from .layer2_principled import AIR_IMPEDANCE, C_AIR, hertz_duration, panel_radiation, reduced_modulus, plate_work_fraction
from .si_materials import resolve_si_material


def band_filter(signal, band, sr, order=3):
    """Causal bandpass with unit energy for a unit-variance white source."""
    lo, hi = float(band[0]), float(band[1])
    if not (0.0 < lo < hi < 0.5 * sr):
        raise ValueError(f"Invalid bandpass edges {band!r} for sample rate {sr}")
    sos = butter(order, (lo, hi), btype="bandpass", fs=sr, output="sos")
    # Integrate impulse response until pole-based residual tail energy < 1e-10
    # so narrowband filters never truncate early and blow up normalization.
    _, poles, _ = sos2zpk(sos)
    r_max = float(np.max(np.abs(poles))) if len(poles) else 0.0
    chunk = max(256, min(4096, int(math.ceil(12.0 * sr / lo))))
    n_pole = int(math.ceil(math.log(1.0e10) / max(-2.0 * math.log(min(r_max, 1.0 - 1.0e-12)), 1.0e-12))) if r_max > 0.0 else chunk
    max_samples = min(max(chunk, n_pole), int(60 * sr))
    zi = np.zeros((sos.shape[0], 2), dtype=np.float64)
    cum_e = 0.0
    done = 0
    first_chunk = True
    while done < max_samples:
        step = min(chunk, max_samples - done)
        buf = np.zeros(step, dtype=np.float64)
        if first_chunk:
            buf[0] = 1.0
            first_chunk = False
        h, zi = sosfilt(sos, buf, zi=zi)
        chunk_e = float(np.dot(h, h))
        cum_e += chunk_e
        done += step
        if cum_e > 0.0 and chunk_e <= 1.0e-10 * cum_e and done >= max(64, int(math.ceil(12.0 * sr / lo))):
            break
    norm = math.sqrt(cum_e) if cum_e > 0.0 else 1.0
    return sosfilt(sos, signal) / norm


def modal_kernel(freq, rt, weights, sr):
    """Unit-energy modal impulse response safe against empty bands and sub-sample decay."""
    f = np.asarray(freq, dtype=np.float64).ravel()
    r = np.asarray(rt, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    valid = np.isfinite(f) & np.isfinite(r) & np.isfinite(w) & (f > 0.0) & (f < 0.5 * sr) & (r > 0.0) & (w > 0.0)
    if not np.any(valid):
        return np.array([1.0], dtype=np.float64)
    f, r, w = f[valid], r[valid], w[valid]
    n_t = max(2, int(math.ceil(sr * float(np.max(r)))))
    t = np.arange(n_t, dtype=np.float64) / sr
    modes = np.sin(2.0 * np.pi * np.outer(f, t)) * np.exp(-math.log(1000.0) * t / r[:, None])
    norms = np.linalg.norm(modes, axis=1)
    # Guard sub-sample decay where sin(0)=0 and t[1] has already decayed to zero.
    for i, nm in enumerate(norms):
        if nm <= 1.0e-30 or not math.isfinite(nm):
            modes[i] = 0.0
            modes[i, 0] = 1.0
            norms[i] = 1.0
    modes /= norms[:, None]
    kernel = w @ modes
    k_norm = float(np.linalg.norm(kernel))
    if k_norm <= 1.0e-30 or not math.isfinite(k_norm):
        return np.array([1.0], dtype=np.float64)
    return kernel / k_norm


def asperity_excitation(speed, correlation_m, sr, seed):
    """Signed spatial Poisson arrivals, unit second moment while travelling."""
    occupancy = np.abs(speed)/(sr*correlation_m)
    # Independent thinning into opposing surface slopes. Multiple crossings
    # within one sample add in energy even above the sampling rate.
    positive, negative = np.random.SeedSequence(seed).spawn(2)
    counts = (np.random.default_rng(positive).poisson(occupancy/2)
              - np.random.default_rng(negative).poisson(occupancy/2))
    return counts/np.sqrt(np.maximum(occupancy, np.finfo(float).tiny))


def patch_excitation(speed, correlation, width, sr, seed):
    """Campbell-normalized shot noise summed across parallel surface tracks."""
    tracks = max(1.,width/correlation)
    return asperity_excitation(speed,correlation/tracks,sr,seed)


def spatial_renewal(travel, correlation, tracks, sr, speed, seed):
    """Net signed summit crossings on a stationary multitrack surface."""
    # Superposition of independent Poisson tracks is Poisson at their summed
    # spatial rate. One tile contains sorted junctions with opposing slopes.
    rng = np.random.default_rng(seed)
    cells = 16384
    sites = np.sort(rng.uniform(0, cells, size=cells))
    signs = np.ones(cells)
    signs[::2] = -1.
    rng.shuffle(signs)
    primitive = np.r_[0., np.cumsum(signs)]
    phase = travel*(tracks/correlation)
    count = primitive[np.searchsorted(sites, np.remainder(phase, cells))]
    arrivals = np.diff(count, prepend=primitive[np.searchsorted(sites, 0.)])
    occupancy = speed*tracks/(sr*correlation)
    return np.divide(arrivals, np.sqrt(occupancy), out=np.zeros_like(speed), where=occupancy>0)


def patch_traction(force, cutoff, sr):
    """Average the summit force over the current patch transit time."""
    corners = np.geomspace(1., .45*sr, 16)
    coord = np.interp(cutoff, corners, np.arange(len(corners)))
    traction = np.zeros(len(force))
    for index, hz in enumerate(corners):
        weight = np.maximum(0., 1.-np.abs(coord-index))
        if np.any(weight):
            alpha = -math.expm1(-2*math.pi*hz/sr)
            traction += weight*lfilter([alpha], [1., alpha-1.], force)
    return traction


def modal_overlap_factor(bank):
    """Normalize the summed variance of junction-driven damped modes."""
    if not len(bank.frequency_hz):
        return 1.
    weights = bank.gain_rad/np.sqrt(bank.mass_kg)
    rate = math.log(1000.)/bank.rt60_s
    loss = rate[:, None]+rate
    separation = 2*math.pi*(bank.frequency_hz[:, None]-bank.frequency_hz)
    overlap = 2*np.sqrt(rate[:, None]*rate)*loss/(loss**2+separation**2)
    norm = math.sqrt(max(0., weights @ overlap @ weights))
    return np.sum(abs(weights))/norm if norm > 0. else 1.


def traction_modes(bank, force, renewal, cutoff, sr):
    """Velocity of damped modes under a common contact force."""
    pressure = np.zeros(len(force))
    weights = bank.gain_rad / np.sqrt(bank.mass_kg)
    norm = max(np.sum(np.abs(weights)), 1.e-15)
    for hz, rt, weight in zip(bank.frequency_hz, bank.rt60_s, weights):
        if not (0 < hz < .495*sr and rt > 0):
            continue
        pole = math.exp(-math.log(1000)/(rt*sr))
        b = (1-pole*pole)/2
        # Colored spatial slopes use the passive (unit peak) mobility.
        # For independent junction impulses b is the exact noise bandwidth.
        # Their coherent modal drive rolls off once at the patch transit rate.
        coherent = cutoff/np.hypot(cutoff, hz)
        drive = force + coherent*renewal/math.sqrt(b)
        pressure += weight/norm*lfilter([b, 0., -b], [1., -2*pole*math.cos(2*math.pi*hz/sr), pole*pole], drive)
    return pressure


def joint_panel_pressure(obs, moving, wall, work, sr):
    """Stick-slip work excites flexure of the mounted assembly."""
    dims = obs.specimen_dims_m or obs.support_dims_m
    if dims is None:
        return np.zeros(obs.n_samples)
    length, width, depth = sorted(dims,reverse=True)
    # Distribute the authored mass over the faces of a hollow housing.
    area = 2*(length*width+depth*(length+width))
    gauge = min(depth,obs.mass_kg/(moving.density_kg_m3*area))
    bend = gauge*moving.wave_speed_m_s/math.sqrt(12*(1-moving.poisson**2))
    fundamental = math.pi*bend*(1/length**2+1/width**2)/2
    # The face loses spatial coherence above its acoustic half-wavelength.
    corner = np.clip(math.hypot(fundamental,C_AIR/(2*length)),60.,sr/6)
    correlation = np.clip(math.sqrt(moving.surface_roughness_m*min(gauge,width)),50.e-6,300.e-6)
    spacing = correlation/math.hypot(1,obs.contact_mu)
    excitation = patch_excitation(obs.slip_speed_48k,spacing,width,sr,obs.seed)
    low = max(30.,min(fundamental,corner/math.sqrt(2)))
    texture = band_filter(excitation*np.sqrt(work),(low,min(.45*sr,2*corner)),sr)
    efficiency = panel_radiation(moving,(length,width,gauge),obs.mass_kg,corner)
    # Work crossing the mating interface launches waves into both bodies.
    z1,z2 = moving.density_kg_m3*moving.wave_speed_m_s,wall.density_kg_m3*wall.wave_speed_m_s
    efficiency *= 4*z1*z2/(z1+z2)**2
    efficiency *= plate_work_fraction(moving,gauge,obs.contact_kd or 0.)
    # Static bristle strain released on transition to dynamic friction.
    recoverable = 1-(moving.mu_dynamic/moving.mu_static)**2
    return texture*math.sqrt(AIR_IMPEDANCE*efficiency*recoverable/(2*math.pi))


def entrained_bubbles(rate, power, lo, hi, exponent, gain, seed, sr, density, viscosity):
    """Stratified sampling of bubble births on the integrated entrainment clock."""
    if not len(rate):
        return []
    phase = np.cumsum(rate)/sr
    marks = np.random.default_rng(seed).random((math.ceil(phase[-1]), 2))
    at = np.searchsorted(phase, np.arange(len(marks)) + marks[:, 0], side="right")
    valid = at < len(rate)
    at = at[valid]
    radii = lo + (hi-lo)*marks[valid, 1]**exponent
    # The far-field amplitude scales with the square root of cavity volume.
    amplitudes = gain*(radii/hi)**1.5*np.sqrt(power[at])
    # For the linearized Rayleigh-Plesset oscillator each loss channel
    # takes its share of the initial energy in proportion to its decay rate.
    omega = math.sqrt(3*1.4*101325/density)/radii
    radiation = omega**2*radii/(2*1480.)
    thermal = .4*np.sqrt(2.2e-5*omega/2)/radii
    viscous = 2*viscosity*1.e-6/radii**2
    amplitudes *= np.sqrt(radiation/(radiation+thermal+viscous))
    # SDT's radius-to-pitch conversion assumes water. Match the Minnaert
    # frequency of the observed liquid at the native boundary.
    return list(zip(at/sr, radii*np.sqrt(density/998.), amplitudes))


def air_column_noise(noise, fill, height, radius, q, sr):
    """Narrowband jet pressure reflected by the moving pressure-release opening."""
    frequency = C_AIR/(4*(height*(1-np.clip(fill, 0., .98)) + .61*radius))
    phase = np.exp(2j*math.pi*np.cumsum(frequency)/sr)
    pole = math.exp(-math.pi*C_AIR/(4*(height+.61*radius)*q*sr))
    baseband = lfilter([1-pole], [1., -pole], noise*phase.conj())
    return (phase*baseband).real*math.sqrt(2*(1+pole)/(1-pole))


def surface_bubbles(power, rate, radius, density, viscosity, seed, sr):
    """Unit-power marked shot process of short, rising Minnaert pulses."""
    phase = np.cumsum(rate)/sr
    if not len(phase) or phase[-1] <= 0:
        return np.zeros_like(power)
    marks = np.random.default_rng(seed).random((math.ceil(phase[-1]), 2))
    births = np.searchsorted(phase, np.arange(len(marks))+marks[:, 0], side="right")
    result = np.zeros_like(power)
    for at, (_, mark) in zip(births, marks):
        if at >= len(rate):
            break
        r = radius*2**(mark-.5)
        frequency = math.sqrt(3*1.4*101325/density)/(2*math.pi*r)
        # Leakage at an open interface broadens a cavity to a few cycles.
        decay = frequency/4 + 2*viscosity*1.e-6/r**2
        t = np.arange(math.ceil(7*sr/decay))/sr
        pulse = np.exp(-decay*t)*np.sin(2*math.pi*frequency*t*(1+.04*decay*t))
        pulse *= math.sqrt(power[at]*sr/rate[at])/max(np.linalg.norm(pulse), 1.e-15)
        end = min(len(rate), at+len(pulse))
        result[at:end] += pulse[:end-at]
    return result


def film_drain(obs, sr):
    """Detach capillary drops as the released film accumulates gravitational work."""
    liquid = resolve_si_material(obs.primary_material)
    if not liquid.surface_tension_n_m:
        liquid = resolve_si_material("water")
    if not len(obs.power_w_48k):
        return np.zeros(obs.n_samples), 0
    density = liquid.density_kg_m3
    capillary = math.sqrt(liquid.surface_tension_n_m/(density*9.81))
    thread = min(capillary, obs.vessel_radius_m)
    # Fastest growing Rayleigh-Plateau wavelength encloses a drop of
    # radius 1.89 times the feeding thread radius.
    radius = 1.89*thread
    nu = obs.viscosity_cst*1.e-6
    sigma = liquid.surface_tension_n_m
    oh = nu*math.sqrt(density/(sigma*thread))
    height = obs.vessel_height_m
    fall = math.sqrt(2*height/9.81)
    volume = 4*math.pi*radius**3/3
    work = density*volume*9.81*height
    power = np.maximum(obs.power_w_48k, 0.)
    speed = power/(obs.mass_kg*9.81)
    thickness = np.minimum(thread, .94*capillary*(density*nu*speed/sigma)**(2/3))
    width = min(obs.specimen_dims_m[:2]) if obs.specimen_dims_m else obs.vessel_radius_m
    # A moving wet edge sweeps a strip of film. Limit both the volume
    # flux and the gravitational work available to each returning drop.
    flux = width*speed*thickness
    share = np.minimum(1., density*9.81*height*flux/np.maximum(power, 1.e-30))
    pinch_time = math.sqrt(density*thread**3/sigma)*(1+3*oh)
    rate = np.minimum(power*share/work, width/(9*thread)/(6*pinch_time))
    # As flux grows, neighbouring necks coalesce into a continuous ligament.
    # The wetted rim retains a film which continues draining after motion.
    relax = -math.expm1(-1/(sr*(fall+pinch_time)))
    stored_rate = lfilter([relax], [1., relax-1.], rate)
    dripping = stored_rate*np.clip(1.-rate/np.maximum(stored_rate, 1.e-12), 0., 1.)
    # A thinning thread sheds smaller drops than the full-flow ligament.
    # Two equal drops carry the same volume and gravitational work.
    count = np.diff(np.floor(np.cumsum(2*dripping)/sr), prepend=0.)
    impulses = np.zeros(obs.n_samples)
    delay = max(1, round(sr*fall))
    if delay < len(count):
        impulses[delay:] = np.sqrt(.5*count[:-delay]*work*sr)

    # Meniscus motion excites a band of damped capillary waves. The meter
    # sets their energy envelope, never the audio-frequency carrier.
    f_cap = math.sqrt(sigma/(density*thread**3))/(2*math.pi)
    noise = np.random.default_rng(obs.seed).uniform(-math.sqrt(3), math.sqrt(3), len(power))
    lower = max(80., 12*f_cap)
    upper = max(2*lower, 95*f_cap/(1+oh))
    texture = band_filter(noise, (lower, min(sr*.45, upper)), sr)
    z = math.sqrt(density*liquid.bulk_modulus_pa)
    transmission = 4*z*AIR_IMPEDANCE/(z+AIR_IMPEDANCE)**2
    surface_energy = 4*math.pi*radius**2*sigma
    surface_share = surface_energy/(surface_energy+work)/(1+oh)**2
    # The exposed moving contact line also releases surface work directly
    # into air during withdrawal, before the first drop can detach.
    line_work = np.minimum(power, math.pi*width*sigma*speed)
    film = texture*np.sqrt(AIR_IMPEDANCE/(4*math.pi)*(line_work+power*share*transmission))
    stream_power = np.zeros_like(power)
    stream_rate = np.zeros_like(rate)
    if delay < len(power):
        stream_power[delay:] = (power*share)[:-delay]
        stream_rate[delay:] = rate[:-delay]
    stream = band_filter(noise, (max(200., 12*f_cap), min(sr*.44, 100*f_cap)), sr)
    glugs = surface_bubbles(stream_power, np.minimum(90., 4*stream_rate), radius, density, obs.viscosity_cst, obs.seed+3, sr)
    film += math.sqrt(AIR_IMPEDANCE*surface_share/(4*math.pi))*(.75*stream*np.sqrt(stream_power)+.66*glugs)
    drips = liquid_entry(impulses, radius*2**(-1/3), density, obs.viscosity_cst, sr, surface_share)
    return film + drips, int(np.count_nonzero(impulses))


def liquid_entry(impulses, radius, density, viscosity, sr, surface_share=0.):
    """Air entrainment under a liquid surface, including viscous and radiation loss."""
    if not (math.isfinite(radius) and radius > 0.0 and math.isfinite(density) and density > 0.0):
        return np.zeros_like(impulses, dtype=np.float64)
    frequency = math.sqrt(3*1.4*101325/density)/(2*math.pi*radius)
    omega = 2*math.pi*frequency
    decay = 2*max(0.0, float(viscosity))*1.e-6/radius**2 + omega**2*radius/(2*1480.)
    # Thermal loss of the pulsating gas (air thermal diffusivity, m^2/s).
    decay += .4*math.sqrt(2.2e-5*omega/2)/radius
    transmission = 4*AIR_IMPEDANCE*density*1480/(AIR_IMPEDANCE+density*1480)**2
    transmission += (1-transmission)*surface_share
    gain = math.sqrt(AIR_IMPEDANCE*transmission/(4*math.pi))
    if decay / sr > 20.0 or frequency >= 0.5 * sr:
        # Sub-sample overdamped or unresolvable pulse collapses to a unit impulse.
        return gain * np.asarray(impulses, dtype=np.float64)
    n_t = max(3, min(int(math.ceil(sr * math.log(1000.0) / decay)), int(10 * sr)))
    t = np.arange(n_t, dtype=np.float64) / sr
    kernel = np.exp(-decay * t) * np.sin(omega * t)
    k_norm = float(np.linalg.norm(kernel))
    if k_norm <= 1.0e-30 or not math.isfinite(k_norm):
        return gain * np.asarray(impulses, dtype=np.float64)
    return gain * lfilter(kernel / k_norm, [1.], impulses)


def driven_modes(source, bank, sr):
    """Pressure from signed square-root joule increments deposited in a modal bank."""
    mobility = bank.per_event_pickup_gains[0]/np.sqrt(bank.mass_kg)
    norm = np.linalg.norm(mobility)
    result = np.zeros(len(source))
    if norm == 0:
        return result
    for hz, rt, mass, gain, overlap in zip(bank.frequency_hz,bank.rt60_s,bank.mass_kg,bank.gain_rad,mobility/norm):
        # Exact damped-velocity Green function v(t) = exp(-gamma*t)*(cos(w*t) - (gamma/w)*sin(w*t)),
        # whose displacement integral vanishes cleanly at zero forcing.
        gamma = math.log(1000.0) / rt
        w = 2.0 * math.pi * hz
        wd = w / sr
        decay = math.exp(-gamma / sr)
        a1 = -2.0 * decay * math.cos(wd)
        b1 = -decay * (math.cos(wd) + (gamma / w) * math.sin(wd))
        amplitude = overlap*gain*math.sqrt(2/mass)
        result += amplitude*lfilter([1., b1], [1., a1, decay**2], source)
    return result


def compliant_rubbing(obs, material, power, sr, seed, bank=None, wall=None):
    """Contact renewals drive damped frame and pore motion in a deforming face."""
    if not len(power) or not np.any(power > 0):
        return np.zeros(obs.n_samples)
    volume = obs.mass_kg/material.density_kg_m3
    dims = obs.specimen_dims_m or (volume**(1/3),)*3
    depth = min(dims)
    cell = material.surface_roughness_m
    phi = material.porosity_fibrous
    if material.category in {'fabric','porous_soft'} and phi > .5:
        # Slow frame motion spreads from a pore mouth through a layer of
        # finite depth. Both faces of a yarn can move, a backed foam has one.
        span = math.sqrt(cell*depth)
        slow = material.wave_speed_m_s*math.sqrt(1-phi)
        if material.category == 'fabric':
            # Transverse displacement of a woven loop of diameter span.
            corner = slow/(math.sqrt(2*(1+material.poisson))*math.pi*span)
        else:
            corner = slow/(2*span)
    elif material.category == 'fabric':
        # Torsional wave along the outgoing and returning yarn in a loop.
        shear_speed = material.wave_speed_m_s/math.sqrt(2*(1+material.poisson))
        corner = shear_speed/(8*max(dims))
    else:
        # A local deformation wave traverses the contact patch. Its
        # transverse extent spreads from the summit through the soft layer.
        corner = material.wave_speed_m_s/(4*math.sqrt(depth*cell)) if material.category=="elastomer" else material.wave_speed_m_s/(4*max(dims))
    corner = np.clip(corner, 30., sr/4)
    force = obs.mass_kg*9.81
    power = np.maximum(power, 0.)
    work_speed = power / max(force * obs.contact_mu, np.finfo(float).eps)
    # Tangential rubbing modes gate on slip_speed_48k; normal/volumetric deformation
    # modes (foam compression, drape, fold, dough, yarn) stay driven by deformation work even at zero tangential slip.
    normal_deform = obs.soft_submode in {"open_cell_foam", "fabric_fold", "fabric_drape", "dough_roll", "yarn_creak"}
    if len(obs.slip_speed_48k) == len(power):
        slip_abs = np.abs(obs.slip_speed_48k)
        speed = np.where(slip_abs > 0.0, slip_abs, work_speed) if normal_deform else slip_abs
    else:
        speed = work_speed
    if obs.soft_submode=="slice_board_sweep" or obs.joint_submode=="cork_bottle":
        correlation = np.clip(math.sqrt(cell*min(dims)),50.e-6,300.e-6)
        source = patch_excitation(speed,correlation,sorted(dims)[1],sr,seed)
    else:
        source = asperity_excitation(speed,cell,sr,seed)
    # Loss broadens the local resonance. Each renewal deposits its allotted
    # work into the causal band impulse response.
    texture = band_filter(source*np.sqrt(power), (corner/math.sqrt(2),corner*math.sqrt(2)), sr)
    efficiency = (1-math.exp(-math.pi*material.loss_factor_eta))*(1-phi)
    # For disordered pore/frame motion one of three velocity components
    # is normal to the radiating face.
    efficiency /= 3
    efficiency *= plate_work_fraction(material,depth,obs.contact_kd or 0.)
    pressure = texture*math.sqrt(AIR_IMPEDANCE*efficiency/(4*math.pi))
    if bank is not None and wall is not None:
        # Point mobility separates energy entering the compliant skin and
        # its backing. Only the latter excites receiver bending.
        skin_z = material.density_kg_m3*material.wave_speed_m_s
        wall_z = wall.density_kg_m3*wall.wave_speed_m_s
        share = skin_z/(skin_z+wall_z)
        pressure *= math.sqrt(1-share)
        pressure += driven_modes(source*np.sqrt(share*power/sr),bank,sr)
    return np.where(power>0,pressure,0.)


def limit_deformation_work(pcm, obs, sr, mic_gain):
    """Radiated joules cannot exceed delivered work at any sample prefix."""
    budget = np.zeros(len(pcm))
    for power in (obs.power_w_48k, obs.aux_power_w_48k):
        if len(power):
            budget += np.maximum(power, 0.)/sr
    for ev in obs.events:
        i = round(ev.time_s*sr)
        if 0 <= i < len(pcm):
            budget[i] += max(0., ev.energy_j)
    joules_per_fs2 = 4*math.pi/(AIR_IMPEDANCE*sr*mic_gain**2)
    demand = pcm.astype(np.float64)**2*joules_per_fs2
    deficit = np.cumsum(demand-budget)
    # Reflection at zero stored energy. Only the increment of a new high
    # water mark is unpaid; energy left by earlier samples remains available.
    reflected = np.maximum.accumulate(np.maximum(0.,deficit))
    hit = np.diff(reflected, prepend=0.) > 0.
    if np.any(hit):
        balance_before = np.r_[0., (reflected-deficit)[:-1]]
        permitted = np.sqrt((budget[hit]+balance_before[hit])/joules_per_fs2)
        pcm = pcm.copy()
        pcm[hit] = np.copysign(permitted*(1.-np.finfo(np.float32).eps), pcm[hit])
    return pcm


def sheet_gauge(obs, material):
    """Identify a flat sheet, excluding grippers and the bounding box of a crumple."""
    dims = sorted(obs.specimen_dims_m or ())
    # Office stock basis weight is 80 grams per square metre. Only use it when the active
    # sheet has no resolved through-thickness dimension.
    nominal = .080 / material.density_kg_m3
    gauge = dims[0] if dims and dims[0] < .025*dims[1] else nominal
    props = obs.scene_bodies.get("deforming_surface", {})
    return props.get("thickness_m", gauge*props.get("stock_scale", 1.))


def _pulse_train(events, n, sr):
    joules = np.zeros(n)
    for event in events:
        i = round(event.time_s*sr)
        if 0 <= i < n and event.energy_j > 0:
            joules[i] += event.energy_j
    return np.sqrt(sr*joules)


def deforming_pressure(obs, material, sr):
    """One-metre hemispace source driven by the observed deformation work."""
    n = obs.n_samples
    power = np.maximum(obs.power_w_48k, 0.) if len(obs.power_w_48k) else np.zeros(n)
    props = obs.scene_bodies.get("deforming_surface", {})
    stock = props.get("stock_scale", 1.)
    grain = props.get("texture_scale", 1.)
    cell = material.surface_roughness_m*grain
    dims = sorted(obs.specimen_dims_m or (obs.char_length_m,)*3)
    width = dims[1]
    speed = power/max(obs.mass_kg*9.81*obs.contact_mu, .001)
    if len(obs.slip_speed_48k) == n:
        speed = abs(obs.slip_speed_48k)
    rng = np.random.default_rng(obs.seed)
    sub = obs.soft_submode
    # A broad source band is the distribution of contact lengths across the
    # patch. Apply work to the excitation before the causal transfer function.
    source = rng.standard_normal(n)
    wet_shear = None
    if sub == "open_cell_foam":
        # Unsteady Darcy flow: viscous penetration depth equals throat radius
        # at omega = 2 nu/r**2. Below this Biot viscous-inertial transition,
        # Poiseuille creep is strongly attenuated; radiating pore shear sits
        # cleanly above the viscous corner without low-frequency vocal rumble.
        throat = cell*(1.-material.porosity_fibrous)
        # The porous frame supplies the second relaxation, through its depth.
        viscous = 1.51e-5/(math.pi*throat**2)
        frame = material.wave_speed_m_s/(4*dims[0])
        corner = math.hypot(viscous, frame)
        band = (corner*1.10, corner*2.65)
        efficiency = (1.-material.porosity_fibrous)**2 * (width/max(dims))
        diameter = props.get("sphere_diameter_m")
        if diameter and props.get("pad_area_m2"):
            # Only the two indented patches pump pore air. The rest of the
            # curved free surface vents it, unlike a specimen under a platen.
            patch = min(props["pad_area_m2"], math.pi*(diameter/2)**2)
            efficiency *= 2*patch/(math.pi*diameter**2)
            frame = material.wave_speed_m_s/(4*math.sqrt(patch/math.pi))
            corner = math.hypot(viscous, frame)
            band = (corner*.88, corner*2.20)
        if len(obs.flow_mod_48k) == n:
            # Darcy power is quadratic in volume flux. The compliant frame
            # dissipates the remaining metered work during a hold.
            strain_rate = obs.flow_mod_48k
            power = power*strain_rate**2/(1.+strain_rate**2)
    elif sub in {"fabric_rub", "fabric_fold", "fabric_drape", "yarn_creak", "rope_snap"}:
        # Hundreds of fine, independent filaments cross the patch. The
        # finite footprint regularizes the spatial shot process at low speed.
        fibre = cell / math.sqrt(max(1.,width/cell)*(1.+obs.contact_mu))
        source = patch_excitation(speed, fibre, width, sr, obs.seed)
        # Transverse waves in a lossy bundle lose coherence across adjacent
        # yarns. Changing yarn diameter changes both band edges and density.
        shear = material.wave_speed_m_s/math.sqrt(2*(1+material.poisson))
        length = math.sqrt(width*cell*stock)
        corner = shear/(2*math.pi*length)
        if sub in {"yarn_creak", "rope_snap"}:
            # Fibre bending spans the interlocked loops, not a solid rod.
            corner *= math.sqrt(material.surface_roughness_m/width)
            if len(obs.angular_speed_48k) == n:
                # Torsion shears successive fibre layers across the radius;
                # the rms speed over a circular cross-section is rim/sqrt(2).
                torsion = np.minimum(1., obs.angular_speed_48k*min(dims)/2/(speed+1.e-12))
                speed = speed/np.sqrt(1.+torsion**2)
                source = patch_excitation(speed, fibre, width, sr, obs.seed)
            power = power*speed/(speed+cell*10)
        band = (corner/12, corner*.75)
        efficiency = (1.-material.porosity_fibrous)*(1.-math.exp(-material.loss_factor_eta))/3
        if sub == "yarn_creak":
            # Only exposed loop junctions couple directly to air. Embedded
            # crossings are screened by the surrounding yarn on both sides.
            efficiency *= material.porosity_fibrous**2
    elif sub == "dough_roll":
        # A wet viscoelastic sheet dissipates most work internally. The
        # thin moving skin has a distributed shear bandwidth (diffuse patch).
        corner = material.wave_speed_m_s/(2*math.pi*math.sqrt(cell*dims[0]))
        band = (corner/6, corner*1.4)
        efficiency = (1.-material.poisson*2)*material.loss_factor_eta/3
    elif sub == "wood_fan_snap":
        # Air loss in pleated leaves; the far more efficient ribs radiate
        # separately when neighbouring ribs close their clearance.
        band = (450./math.sqrt(stock), 2700./math.sqrt(stock))
        efficiency = .0008
    elif sub == "cardboard_score":
        # Irreversible cellulose microfolds form across the advancing crease.
        # A crease is several sheet gauges wide; released ridges bend as short plates.
        gauge = sheet_gauge(obs, material)
        pitch = math.sqrt(gauge*width)*grain**.25
        source = patch_excitation(speed, pitch, width, sr, obs.seed)
        flex = gauge*material.wave_speed_m_s/math.sqrt(12*(1-material.poisson**2))
        corner = math.pi*flex/(2*(2*pitch)**2)
        band = (corner*.20, corner*1.35)
        efficiency = material.loss_factor_eta/4
    elif sub in {"crisp_fruit_slice","slice_board_sweep"}:
        crisp = sub == "crisp_fruit_slice"
        if crisp:
            # Pressurized cell clusters release by fracture; wet shear is a
            # second, much less efficient source. Cluster area costs Gc*A.
            # The loaded blade flank couples neighbouring cells. A cluster
            # spans the geometric mean of cell size and penetration depth.
            sections = props.get("cut_sections_m") or [(0., .04)]
            cluster = math.sqrt(cell*(sections[0][1]-sections[0][0])/2)
            rate = power/(material.fracture_energy_j_m2*cluster**2)
            arrivals = asperity_excitation(rate, 1., sr, obs.seed+1)
            wet_shear = .28*band_filter(source*np.sqrt(power), (650., 2600.), sr)
            source = .96*arrivals
            band = (1500., 5500.)
            efficiency = .018
        else:
            band = (550., 2200.)
            efficiency = .00022
    elif sub == "velcro_rip":
        # Cantilever-like hooks release in groups along the peel front.
        pitch = cell*stock
        source = patch_excitation(speed, pitch, width, sr, obs.seed)
        band = (1100./stock, 5700./stock)
        efficiency = material.loss_factor_eta/2
    elif sub == "wood_cleave":
        # Sliding wedge flanks lose most work in friction and crushing;
        # recoverable longitudinal strain is radiated at the crack front.
        band = (320./grain, 1800./grain)
        efficiency = .00065
    else:
        raise ValueError(f"Unknown distributed deformation {sub}")
    lo = float(np.clip(band[0], 35., sr*.19))
    hi = float(np.clip(band[1], lo*1.5, sr*.44))
    # Subsample texture at very low speed becomes a spatial diffusion limit.
    # A causal pressure relaxation also suppresses steps in frame-rate power.
    envelope = np.sqrt(power)
    if sub == "open_cell_foam":
        alpha = -math.expm1(-1/(sr*.012))
        envelope = lfilter([alpha], [1., alpha-1.], envelope)
    texture = band_filter(source*envelope, (lo,hi), sr)
    if wet_shear is not None:
        texture += wet_shear
    if sub != "open_cell_foam":
        texture = np.where(power > 0., texture, 0.)
    return texture*math.sqrt(AIR_IMPEDANCE*efficiency/(4*math.pi))


def flexural_release(events, n, sr, material, span, gauge, efficiency, loss=None,
                     roots=(3.142, 5.22, 7.30, 9.39)):
    """A finite flexing strip radiates a short family of bending modes."""
    flex = gauge*material.wave_speed_m_s/math.sqrt(12*(1-material.poisson**2))
    modes = np.square(roots)*flex/(2*math.pi*span**2)
    rt = math.log(1000)/(math.pi*modes*(loss or material.loss_factor_eta))
    kernel = modal_kernel(modes, rt, (modes[0]/modes)**.65, sr)
    drive = _pulse_train(events, n, sr)
    return math.sqrt(AIR_IMPEDANCE*efficiency/(4*math.pi))*lfilter(kernel,[1.],drive)


def shell_buckling(obs, sr):
    mat = resolve_si_material("thin_polymer_shell")
    props = obs.scene_bodies.get("deforming_surface", {})
    gauge = props.get("thickness_m", .00035*props.get("stock_scale",1.))
    power = np.maximum(obs.power_w_48k, 0.) if len(obs.power_w_48k) else np.zeros(obs.n_samples)
    # The shell stores D*kappa**2*A/2 before a local dimple inverts.
    # Inverting a curved patch with radius comparable to its span costs O(D).
    rigidity = mat.youngs_pa*gauge**3/(12*(1-mat.poisson**2))
    # A local crease rotates only a fraction of a radian before snapping.
    crease_work = .5*rigidity*.30**2
    crossings = np.diff(np.floor(np.cumsum(power)/(sr*crease_work)), prepend=0.)
    scale = gauge/.00035
    work = .042*_pulse_train(obs.events, len(power), sr)**2 + .006*sr*crease_work*crossings
    # Independent crease faces lose phase coherence during inversion. Their
    # radiated intensities add over the short snap-through relaxation.
    rt = np.clip(.0026/math.sqrt(scale), .0015, .0035)
    loss = -math.expm1(-math.log(1.e6)/(sr*rt))
    intensity = lfilter([loss], [1., loss-1.], work)
    noise = np.random.default_rng(obs.seed).standard_normal(len(power))
    upper = min(.44*sr, 9500.*math.sqrt(scale))
    snap = band_filter(noise*np.sqrt(intensity+.0008*power), (min(upper/2, 1900.*math.sqrt(scale)), upper), sr)
    return math.sqrt(AIR_IMPEDANCE/(4*math.pi))*snap


def _sheet_kernel(material, tearing, sr, gauge_ratio=1.):
    # Nominal orthotropic sheet mode families; bending frequencies scale with
    # specific stiffness at fixed sheet gauge, crease span and boundary.
    if material.category == "paper":
        freq = [540, 1280, 2550, 4200, 6400] if tearing else [480, 1120, 2280, 3850, 5800]
        rt_ms, weights = [13, 9.5, 6.8, 4.6, 3], [.45, .80, 1., .72, .36]
        reference_speed = math.sqrt(3.2e9/780)
    else:
        freq, rt_ms, weights = [780, 1850, 3650, 5800], [11, 8, 5.5, 3.8], [.52, .92, 1., .58]
        reference_speed = math.sqrt(2.9e9/1340)
    scale = math.sqrt(material.youngs_pa/material.density_kg_m3)/reference_speed
    return modal_kernel(np.asarray(freq)*scale*math.sqrt(gauge_ratio), np.asarray(rt_ms)*.001/math.sqrt(gauge_ratio), np.asarray(weights), sr)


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
        efficiency = .08*math.exp(-math.pi*mat.loss_factor_eta)
    gain = mic_gain*math.sqrt(AIR_IMPEDANCE*efficiency/(4*math.pi))
    y = np.where(active, gain*(response + .316*bed*np.sqrt(power)), 0.)
    # Recorded fracture work is separate from the continuous deformation
    # meter. Release it at the measured time, even when the meter is absent.
    if first < n:
        if adhesive:
            y += gain*band_filter(macro, (adhesive_lo, adhesive_hi), sr)
        else:
            y += gain*lfilter(_sheet_kernel(mat, paper, sr, gauge_ratio), [1.], macro)
    return (.88*np.tanh(y/.88)).astype(np.float32), {"mechanism": obs.soft_submode,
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


def _bed_compression(obs, props, events, grain, sr, mic_gain):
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
    for e in events:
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
        result[at:at+len(kernel)] += gain*kernel
    return result


def _bed_scatter(obs, props, events, grain, wall, sr, mic_gain):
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
    for event in events:
        at = round(event.time_s*sr)
        if not 0 <= at < len(result) or event.energy_j <= 0:
            continue
        velocity = event.v_impact_m_s or math.sqrt(2*event.energy_j/mass)
        tau = event.tau_c_s or hertz_duration(mass, radius, reduced_modulus(grain,wall), velocity)
        count = max(2, math.ceil(tau*sr))
        force = np.sin(math.pi*(np.arange(count)+.5)/count)**1.5
        force *= sr*math.sqrt(2*mass*event.energy_j)/force.sum()
        derivative = np.diff(force, prepend=0., append=0.)*sr
        direct = np.convolve(derivative, aperture)*rho_air*radius**3/(2*C_AIR*mass*math.sqrt(3))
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
        result[at:at+size] += gain*wave[:size]
        size = min(len(direct),len(result)-at)
        result[at:at+size] += mic_gain*direct[:size]
    return result


def _resolved_grain_tracks(obs, props, sr, mic_gain):
    """Radiate each independent contact at the material it actually strikes."""
    grain = replace(resolve_si_material(obs.primary_material), grain_radius_m=obs.grain_radius_m)
    radius = grain.grain_radius_m
    wall = resolve_si_material(obs.receiver_body_material)
    cup = resolve_si_material(obs.source_body_material)
    tool = resolve_si_material(props["tool_material"])
    span = props["receiver_span_m"]
    gauge = obs.vessel_floor_thickness_m
    bed_depth = props["bed_depth_m"]
    # A contacting pair loads its neighbours on a span of a few diameters.
    # One exposed hemisphere radiates; the other hemisphere is screened.
    surfaces = {
        "grain": (wall, span, gauge, 1.),
        # The bowl itself radiates to air. Added water mass loads the wet mode.
        "submerged_floor": (wall, span, gauge, wall.density_kg_m3*gauge /
                            (wall.density_kg_m3*gauge + 998.*span/2)),
        "dry_chute_grain": (cup, props["cup_span_m"], props["cup_gauge_m"], 1.),
        "tool_grain": (tool, props["tool_span_m"], props["tool_gauge_m"], 1.),
        "grain_pair": (grain, 6*radius, radius, .5),
    }
    impacts = np.zeros(obs.n_samples)
    strikes = {}
    for ev in obs.events:
        role = ev.event_role
        if obs.granular_submode == "block_drop" and role == "grain_pair":
            role = "bed_scatter"  # Previously captured surface collisions.
        strikes.setdefault(role, []).append(ev)
    if strikes.get("rim_packet"):
        # The lip friction speed is set by grain diameter and friction.
        # All grains have the same unit response; convolve their resolved
        # impulse train once instead of evaluating thousands of identical modes.
        packets = strikes["rim_packet"]
        lip_span, lip_gauge = props["cup_span_m"], props["cup_gauge_m"]
        ref = replace(packets[0], time_s=0., energy_j=1./sr, tau_c_s=None)
        _, _, _, rt = grain_response(grain, cup, lip_span, lip_gauge, sr, ref.v_impact_m_s, 1., obs.grain_mass_kg)
        kernel = grain_impacts([ref], max(2, math.ceil(max(rt)*sr)), sr, grain, cup, lip_span,
                               lip_gauge, 1., mic_gain, obs.grain_mass_kg, panel_mass=cup.density_kg_m3*lip_span**2*lip_gauge)
        drive = np.zeros(obs.n_samples)
        rng = np.random.default_rng(obs.seed+3)
        for e in packets:
            count = max(1, round(2*e.energy_j/(obs.grain_mass_kg*e.v_impact_m_s**2)))
            at = np.ceil((e.time_s + rng.random(count)*props["frame_duration_s"])*sr).astype(int)
            np.add.at(drive, at[at < obs.n_samples], math.sqrt(sr*e.energy_j/count))
        impacts += lfilter(kernel, [1.], drive)
    if strikes.get("bed_compression"):
        impacts += _bed_compression(obs, props, strikes["bed_compression"], grain, sr, mic_gain)
    if obs.granular_submode == "block_drop" and strikes.get("bed_scatter"):
        impacts += _bed_scatter(obs, props, strikes["bed_scatter"], grain, wall, sr, mic_gain)
    for role, (surface, length, thickness, fraction) in surfaces.items():
        events = strikes.get(role)
        if events:
            impacts += math.sqrt(fraction)*grain_impacts(
                events, obs.n_samples, sr, grain, surface,
                length, thickness, 1., mic_gain, obs.grain_mass_kg,
                panel_mass=surface.density_kg_m3*length**2*thickness if role != "grain_pair" else None)
    if strikes.get("water_slap"):
        # Balance the bead's momentum flux with the inertia of displaced water.
        # Bin in semitones to reuse the finite Minnaert response for nearby entries.
        liquid = resolve_si_material(obs.secondary_material)
        capillary = math.sqrt(liquid.surface_tension_n_m/(liquid.density_kg_m3*9.81))
        cavities = {}
        for e in strikes["water_slap"]:
            froude = e.v_impact_m_s**2/(2*9.81*radius)
            density_ratio = grain.density_kg_m3/liquid.density_kg_m3
            cavity = min(radius, capillary)*(froude*density_ratio)**.125
            band = round(12*math.log2(cavity/capillary))
            cavities.setdefault(band, []).append(e)
        for band, events in cavities.items():
            drive = _pulse_train(events, obs.n_samples, sr)
            impacts += mic_gain*liquid_entry(drive, capillary*2**(band/12), liquid.density_kg_m3,
                                             obs.viscosity_cst, sr)

    bed = np.zeros(obs.n_samples)
    speed = math.sqrt(2*9.81*radius)
    upstream = resolve_si_material(props["funnel_material"]) if obs.granular_submode == "fine_funnel" else cup
    digging = obs.granular_submode in {"scoop", "rake"}
    for index, (power, surface) in enumerate(((obs.power_w_48k, tool if digging else wall),
                                              (obs.aux_power_w_48k, upstream))):
        if not np.any(power):
            continue
        length, thickness = span, gauge
        if digging:
            length, thickness = props["tool_span_m"], props["tool_gauge_m"]
        elif index == 1:
            part = "funnel" if obs.granular_submode == "fine_funnel" else "cup"
            length, thickness = props[part+"_span_m"], props[part+"_gauge_m"]
        _, corner, _, _ = grain_response(grain, surface, length, thickness, sr, speed, 1., obs.grain_mass_kg)
        # The wall bends coherently over a finite contact patch. A packed
        # bed spreads that patch and attenuates transfer to the buried floor.
        cushion = 1. + (bed_depth/max(gauge, 2*radius) if index == 0 and not digging else 0.)
        flex = thickness*surface.wave_speed_m_s/math.sqrt(12*(1-surface.poisson**2))
        fundamental = math.pi*flex/length**2
        center = min(.28*sr, math.sqrt(corner*fundamental)/cushion**.25)
        loss = 1. - math.exp(-math.pi*(surface.loss_factor_eta + grain.loss_factor_eta))
        efficiency = plate_work_fraction(surface, thickness, obs.contact_kd or 0.)*loss/cushion
        rng = np.random.default_rng(obs.seed+index)
        if ((index == 1 and obs.granular_submode == "fine_funnel") or
                (index == 0 and obs.granular_submode == "mineral_pour" and radius < .003)):
            # Stratify real arrivals within each integrated count, carrying
            # the fractional count across frames. Squared pulse area is work.
            rate = obs.grain_rate_hz_48k
            phase = np.cumsum(rate)/sr
            if index == 0:
                # Loose grains cover the initially compact bed. The acoustic
                # path back through the deposit grows with landed volume.
                area = math.pi*span*min(span, props["cup_span_m"])/4
                cover = phase*obs.grain_mass_kg/(.64*grain.density_kg_m3*area)
                penetration = math.sqrt(radius*max(bed_depth, props["cup_span_m"]/2))
                power = power*np.exp(-cover/penetration)
            marks = np.arange(math.ceil(phase[-1]))
            at = np.searchsorted(phase, marks + rng.random(len(marks)), side="right")
            at = at[at < len(rate)]
            signs = np.random.default_rng(obs.seed+2).standard_normal(len(at))
            texture = np.bincount(at, weights=signs*np.sqrt(sr/rate[at]), minlength=len(rate))
        else:
            texture = rng.standard_normal(obs.n_samples)
        bed += mic_gain*math.sqrt(AIR_IMPEDANCE*efficiency/(4*math.pi))*band_filter(
            np.sqrt(power)*texture, (.28*center, 1.4*center), sr)
    return bed, impacts, {"grain_impacts": sum(len(strikes.get(role, ())) for role in surfaces) + len(strikes.get("bed_scatter", ())),
                          "surface_slaps": len(strikes.get("water_slap", ()))}


def render_grains(obs, sr, mic_gain):
    if "grain_contacts" in obs.scene_bodies:
        return _resolved_grain_tracks(obs, obs.scene_bodies["grain_contacts"], sr, mic_gain)
    grain = resolve_si_material(obs.primary_material)
    grain = replace(grain, grain_radius_m=obs.grain_radius_m or grain.grain_radius_m)
    wall = resolve_si_material(obs.secondary_material)
    span = obs.support_dims_m[0] if obs.support_dims_m else obs.support_length_m
    support = obs.scene_bodies.get("support", {})
    floor = support.get("floor_dims_m")
    # Derive physical gauge from actual floor/shell geometry:
    # - explicit floor submesh or shell shape uses floor thickness;
    # - tall USD vessel meshes (without a solid Cube/Cylinder/Sphere primitive) use vessel_floor_thickness_m;
    # - explicit solid blocks/plates (config/physical_spec/Cube) retain their full solid thickness.
    supp_shape = support.get("shape") or obs.secondary_shape
    supp_prims = set(support.get("primitives") or ())
    supp_name_lc = f"{support.get('asset', '')} {support.get('prim', '')}".lower()
    has_vessel_cue = any(
        tok in supp_name_lc
        for tok in ("basin", "bowl", "cup", "vessel", "pot", "jar", "beaker", "mug", "pan", "tray", "dish")
    )
    supp_mass = support.get("mass_kg")
    solid_box_mass = (
        wall.density_kg_m3 * math.prod(obs.support_dims_m)
        if (obs.support_dims_m and len(obs.support_dims_m) == 3) else 0.0
    )
    is_hollow_by_mass = bool(supp_mass and solid_box_mass > 0.0 and float(supp_mass) < 0.60 * solid_box_mass)
    is_tall_usd_vessel = bool(
        (support.get("asset") or support.get("basis") in {"usda", "usd", "archived_usda"})
        and not (supp_prims & {"Cube", "Cylinder", "Sphere", "Capsule", "Cone"})
        and (has_vessel_cue or is_hollow_by_mass)
        and obs.support_dims_m
        and obs.support_dims_m[2] > 0.25 * min(obs.support_dims_m[:2])
        and obs.vessel_floor_thickness_m > 0.0
    )
    if floor:
        gauge = floor[2]
    elif supp_shape in {"open_cyl_vessel", "thin_bowl_shell"} or is_tall_usd_vessel:
        gauge = obs.vessel_floor_thickness_m
    elif (not supp_shape) and obs.support_dims_m and obs.support_dims_m[2] > 0.25 * min(obs.support_dims_m[:2]) and obs.vessel_floor_thickness_m > 0:
        gauge = obs.vessel_floor_thickness_m
    elif obs.support_dims_m:
        gauge = obs.support_dims_m[2]
    else:
        gauge = obs.vessel_floor_thickness_m
    aspect = obs.support_dims_m[1]/span if obs.support_dims_m else 1/math.sqrt(2)
    speed = math.sqrt(2*9.81*(grain.grain_radius_m or .004))
    tau, cutoff, freq, _ = grain_response(grain, wall, span, gauge, sr, speed, aspect, obs.grain_mass_kg)
    bed_corner = cutoff
    if obs.source_body_material and obs.granular_submode in {"mineral_pour","shake_pour","fine_funnel","cup_shake"}:
        # Distributed work follows grains moving along the source vessel.
        # Timed arrivals below excite the receiving surface.
        cup = obs.scene_bodies.get("specimen",{})
        dims = cup.get("dims_m")
        if dims:
            surface = resolve_si_material(obs.source_body_material)
            floor_c = cup.get("floor_dims_m")
            thickness = floor_c[2] if floor_c else obs.vessel_floor_thickness_m
            _,bed_corner,_,_ = grain_response(grain,surface,dims[0],thickness,sr,speed,dims[1]/dims[0],obs.grain_mass_kg)
    power = np.maximum(obs.power_w_48k, 0.) if len(obs.power_w_48k) else np.zeros(obs.n_samples)
    count_lo_rng, count_hi_rng, shot_rng, micro_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(obs.seed).spawn(4)
    ]
    # Physical arrivals determine fine structure. Allow lambda > 1 Poisson occupancy
    # using independent index-aligned causal streams so suffix occupancy never shifts prefix draws!
    mass = obs.grain_mass_kg or 4*math.pi/3*grain.density_kg_m3*(grain.grain_radius_m or .004)**3
    true_rate = power/(.5*mass*speed**2)
    if len(obs.grain_rate_hz_48k) == len(power):
        true_rate = np.maximum(true_rate, obs.grain_rate_hz_48k*obs.grain_rate_scale)
    occupancy = np.maximum(true_rate / sr, 0.0)
    hi_occ = occupancy > 1.0e6
    z_hi = count_hi_rng.standard_normal(len(occupancy))
    counts_lo = count_lo_rng.poisson(np.where(hi_occ, 0.0, occupancy))
    counts_hi = np.maximum(0.0, occupancy + np.sqrt(occupancy) * z_hi)
    counts = np.where(hi_occ, counts_hi, counts_lo)
    # Smooth, strictly energy-conserving (E[source^2] == 1.0 for EVERY occupancy > 0) blend
    # between discrete whole-grain Poisson shots (dense flows) and continuous sub-grain micro-shear.
    pos_occ = occupancy > 0.0
    safe_occ = np.where(pos_occ, occupancy, 1.0)
    shot = np.where(pos_occ, shot_rng.standard_normal(len(power)) * np.sqrt(counts / safe_occ), 0.0)
    micro = micro_rng.standard_normal(len(power))
    # Sparse, macroscopically resolvable contacts stay impulsive even at
    # low occupancy. Only overlapping contacts approach a noise continuum.
    w_shot = 1. / (1. + true_rate * tau)
    source = np.where(pos_occ, np.sqrt(w_shot) * shot + np.sqrt(1.0 - w_shot) * micro, 0.0)
    # Weight each shot by its own sample-instant work BEFORE filtering so zero-power shots
    # never ring forward into later active bins!
    admittance = plate_work_fraction(wall, gauge, obs.contact_kd or 0.)
    grain_loss = 1.0 - math.exp(-math.pi * grain.loss_factor_eta)
    efficiency = admittance * grain_loss
    if obs.granular_submode == "tray_roll" and obs.support_dims_m:
        # Rolling particles feed plate modes ONLY from the work remaining after grain loss,
        # sharing the common receiver admittance so total acoustic efficiency stays strictly <= 1.0.
        mass_wall = obs.target_mass_kg or wall.density_kg_m3 * span**2 * aspect * gauge
        radiation = panel_radiation(wall, (span, span * aspect, gauge), mass_wall, bed_corner)
        efficiency = admittance * (grain_loss + (1.0 - grain_loss) * radiation)
    bed = mic_gain * math.sqrt(AIR_IMPEDANCE * efficiency / (4 * math.pi)) * band_filter(
        source * np.sqrt(power), (.35 * bed_corner, 1.15 * bed_corner), sr)
    strikes = [ev for ev in obs.events if ev.event_role == "grain"]
    impacts = grain_impacts(strikes, len(power), sr, grain, wall, span, gauge, aspect, mic_gain, obs.grain_mass_kg)
    return bed, impacts, {"grain_impacts": len(strikes), "grain_contact_s": tau,
                          "grain_modes_hz": freq.tolist(), "grain_cutoff_hz": cutoff,
                            "source_bed_cutoff_hz": bed_corner,"grain_rate_scale": obs.grain_rate_scale}


def grain_impacts(events, samples, sr, grain, wall, span, gauge, aspect, mic_gain, mass=None, *, panel_mass=None):
    """Render each arriving packet with its observed normal velocity, duration, and work."""
    impedance = math.sqrt(wall.youngs_pa*wall.density_kg_m3)
    transmission = 4*impedance*AIR_IMPEDANCE/(impedance+AIR_IMPEDANCE)**2
    gain = mic_gain*math.sqrt(AIR_IMPEDANCE*transmission/(4*math.pi))
    result = np.zeros(samples)
    kernels = {}
    clip_end = samples / float(sr)
    # Accumulate coincident packets sharing the same (sample, speed, tau) in JOULES before sqrt.
    grouped: dict[tuple[int, float, float | None], float] = {}
    grain_mass = mass or 4*math.pi*grain.density_kg_m3*(grain.grain_radius_m or .004)**3/3
    for ev in events:
        if not (0.0 <= ev.time_s < clip_end) or ev.energy_j <= 0.0:
            continue
        i = min(samples - 1, int(round(ev.time_s * sr)))
        if ev.v_impact_m_s is not None and math.isfinite(ev.v_impact_m_s) and abs(ev.v_impact_m_s) > 0.0:
            speed = abs(float(ev.v_impact_m_s))
        else:
            speed = math.sqrt(2.0 * float(ev.energy_j) / grain_mass)
        tau_ov = float(ev.tau_c_s) if (ev.tau_c_s is not None and math.isfinite(ev.tau_c_s) and ev.tau_c_s > 0.0) else None
        key = (i, speed, tau_ov)
        grouped[key] = grouped.get(key, 0.0) + float(ev.energy_j)

    for (i, speed, tau_ov), energy_j in grouped.items():
        k_key = (speed, tau_ov)
        if k_key not in kernels:
            _, corner, freq, rt = grain_response(grain, wall, span, gauge, sr, speed, aspect, mass, tau_override=tau_ov)
            # A finite contact footprint averages out shorter bending waves.
            weights = 1/np.sqrt(1+(freq/corner)**4)
            if panel_mass:
                # Asperity heights spread the loading front over sigma/v.
                # Compliant rough grains excite less high-frequency bending.
                rise_time = math.hypot(grain.surface_roughness_m, wall.surface_roughness_m)/speed
                weights /= np.sqrt(1.+(2*math.pi*freq*rise_time)**2)
            kernel = modal_kernel(freq, rt, weights, sr)
            if panel_mass:
                # A finite panel accepts momentum into its flexural modes.
                # Mean squared simply supported mode shape is one quarter.
                modal_mass = panel_mass/4
                transfer = 4*grain_mass*modal_mass/(grain_mass+modal_mass)**2
                # Air loading acts only during the mechanical decay time.
                decay_time = np.average(rt, weights=weights**2)/math.log(1000.)
                air_loss = -math.expm1(-AIR_IMPEDANCE*decay_time/(wall.density_kg_m3*gauge))
                kernel *= math.sqrt(1. + (1.-transmission)*transfer*air_loss/transmission)
            kernels[k_key] = kernel
        kernel = kernels[k_key][:samples-i]
        result[i:i+len(kernel)] += gain*math.sqrt(sr*energy_j)*kernel
    return result
