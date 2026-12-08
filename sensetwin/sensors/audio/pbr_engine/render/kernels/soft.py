"""Compliant rubbing and deformation pressure."""
from __future__ import annotations

import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE
from ...physics.modal.plate import plate_work_fraction
from scipy.signal import lfilter

from .modes import band_filter, driven_modes
from .patches import asperity_excitation, patch_excitation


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
