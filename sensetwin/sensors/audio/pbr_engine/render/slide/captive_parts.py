"""Captive slide parts: stock bank, excitation, thread rim and face texture."""
from __future__ import annotations

import math
import zlib

import numpy as np
from ...core.filters import lfilter

from ...core.constants import AIR_IMPEDANCE, C_AIR, SR
from ...core.contact_law import reduced_modulus
from ...physics.bodies import BodyGeometrySpec
from ...physics.body import compile_body_resonator
from ...physics.modal.plate import cantilever_bank
from ...physics.slide.fields import aperture_radiation
from ..constants import _CAPTIVE_RELAXATION_S
from ..kernels.modes import band_filter, driven_modes, project_source
from ..kernels.patches import spatial_renewal


def _captive_stock(obs, journal, radius):
    """Resolve the moving stock, its captive bank and the lead geometry."""
    stock = resolve_stock(obs, journal)
    dims = obs.specimen_dims_m or (obs.char_length_m, 2*radius, 2*radius)
    length, width, depth = sorted(dims, reverse=True)
    if obs.joint_submode == "screw_thread":
        # Circumferential flexure of the gripped envelope. Its effective
        # gauge follows its mass and developed area, including both ends.
        r = width/2
        gauge = min(r, obs.mass_kg/(stock.density_kg_m3*2*math.pi*r*(r+length)))
        if gauge < r/10:
            shell = BodyGeometrySpec(stock.name, "thin_bowl_shell", obs.mass_kg,
                                     (r, length, gauge), gauge)
            bank = compile_body_resonator(stock, shell)
        else:
            bank = cantilever_bank(stock, dims, length, obs.mass_kg, None)
        lead = obs.thread_pitch_m/(2*math.pi*radius)
        return bank, lead, stock, length, width, gauge, radius
    # The inserted blade bends about its thin axis. The bounding box
    # includes its bow; the loaded blade is at most one bore wide.
    width = min(width, 2*radius)
    gauge = min(depth, obs.mass_kg/(stock.density_kg_m3*length*width))
    bank = cantilever_bank(
        stock, (length, width, gauge), length, obs.mass_kg, None)
    return bank, 0., stock, length, width, gauge, radius


def resolve_stock(obs, journal):
    """Resolve the stock material from the observation or journal fallback."""
    from ...evidence.materials import material_name
    from ...material.si.catalog import resolve_si_material
    name = material_name(obs.source_body_material) or journal.name
    return resolve_si_material(name)


def _captive_drive(self, obs, journal, wall, bank, lead, radius, work):
    """Build the transverse drive and initial modal pressure."""
    # Independent opposing summits convert a fraction of tangential work
    # into transverse motion. A thread also climbs the helix angle.
    spacing = math.sqrt(radius*journal.surface_roughness_m)
    slope = journal.surface_roughness_m/spacing
    # A bristle unloads its elastic shear strain on the static-to-dynamic transition.
    shear = 0.
    if journal.mu_static > 0.:
        shear = obs.contact_mu*(1.-journal.mu_dynamic/journal.mu_static)
    if obs.joint_submode == "mortise_lock":
        # A key bit bears directly on the detents; traction resolves at the friction angle.
        shear = obs.contact_mu
    ratio = slope*slope + lead*lead + shear*shear
    transverse = ratio/(1.+ratio)
    travel = np.cumsum(obs.slip_speed_48k)/SR
    contact_width = min(2*radius, obs.thread_pitch_m) if lead > 0. else 2*radius
    renewal = spatial_renewal(travel, spacing, max(1., contact_width/spacing),
                              SR, abs(obs.slip_speed_48k), obs.seed)
    # Releasing the elastic fraction of local friction work excites a
    # short modal ring even below drive resolution.
    z1 = journal.density_kg_m3*journal.wave_speed_m_s
    z2 = wall.density_kg_m3*wall.wave_speed_m_s
    transmission = 4*z1*z2/(z1+z2)**2
    drive = renewal*np.sqrt(transverse*transmission*work/SR)
    bank = self._captive_bank(bank)
    pressure = driven_modes(drive, bank, SR)
    modes = bank.frequency_hz
    if not len(modes):
        pressure = _airborne_captive_pressure(drive, radius, z1)
    return pressure, drive, modes, transmission, bank


def _airborne_captive_pressure(drive, radius, z1):
    """Fallback compression wave when all resonances sit above the audio band."""
    air = AIR_IMPEDANCE
    corner = min(C_AIR/(2*math.pi*radius), SR/5)
    coupling = 4*air*z1/(air+z1)**2
    gain = math.sqrt(SR*air/(2*math.pi)*coupling)
    return band_filter(drive, (corner/2, 2*corner), SR)*gain


def _captive_thread(self, obs, journal, pressure, modes, release_transmission,
                    drive, radius, width, lead):
    """Add the engaged thread-collar ring and its damped flank."""
    if obs.joint_submode != "screw_thread" or obs.thread_pitch_m <= 0.:
        return pressure, modes, release_transmission
    # One engaged turn of the base flexes as a narrow ring. A rounded
    # flank of pitch p has curvature scale p/(2*pi).
    pitch = obs.thread_pitch_m
    flank_gauge = min(radius, pitch/(2*math.pi))
    collar_mass = 2*math.pi*radius*pitch*flank_gauge*journal.density_kg_m3
    collar = BodyGeometrySpec(journal.name, "thin_bowl_shell", collar_mass,
                              (radius, pitch, flank_gauge), flank_gauge)
    rim = self._captive_bank(compile_body_resonator(journal, collar))
    modes = np.r_[modes, rim.frequency_hz]
    r = width/2
    shell_share = min(1., (radius/r)**2)
    # Normal contact damping referred to the helical travel coordinate.
    impedance = journal.density_kg_m3*journal.wave_speed_m_s*pitch*flank_gauge
    flank_share = impedance/(impedance + (obs.contact_kd or 0.)*lead**2)
    release_transmission *= flank_share
    rim_pressure = driven_modes(drive, rim, SR)
    pressure = (math.sqrt(shell_share)*pressure
                + math.sqrt((1-shell_share)*flank_share)*rim_pressure)
    return pressure, modes, release_transmission


def _captive_housing(self, obs, pressure, drive, modes, radius):
    """Add the mounted housing reaction when its dimensions are known."""
    if not (obs.support_dims_m and obs.receiver_body_material):
        return pressure, modes
    from ...material.si.catalog import resolve_si_material
    housing = resolve_si_material(obs.receiver_body_material)
    dims = obs.support_dims_m
    mass = obs.target_mass_kg or housing.density_kg_m3*math.prod(dims)
    fixture = BodyGeometrySpec(housing.name, "solid_block", mass, dims)
    mounted = self._captive_bank(compile_body_resonator(housing, fixture))
    if not len(mounted.frequency_hz):
        return pressure, modes
    # The loaded footprint covers only part of the housing face.
    # Equal and opposite contact tractions drive the two ports.
    share = min(1., math.pi*radius**2/(dims[0]*dims[1]))
    mounted_pressure = driven_modes(drive, mounted, SR)
    pressure = math.sqrt(1-share)*pressure - math.sqrt(share)*mounted_pressure
    return pressure, np.r_[modes, mounted.frequency_hz]


def _captive_texture(obs, stock, journal, wall, radius, length, width, gauge,
                     drive, release_transmission):
    """Build the diffuse face texture and its event wavefronts."""
    # The mated strip also launches short bending waves over its contact
    # width. Partition work between this local face and global modes.
    footprint = min(1., 2*radius/width)
    local_share = footprint**2/(1+footprint**2)
    low = min(C_AIR/(2*math.pi*length), SR/8)
    high = min(C_AIR/(2*math.pi*radius), SR/3)
    high = max(2*low, high)
    stock_bank = compile_body_resonator(
        stock,
        BodyGeometrySpec(stock.name, "flat_table", obs.mass_kg,
                         (length, width, gauge), gauge, "free"))
    efficiency = aperture_radiation(stock_bank, math.sqrt(low*high))
    t, pulse, texture = _captive_face_pulse(
        stock, length, width, gauge, radius, low, high, drive)
    summit_work = (8./15 * reduced_modulus(journal, wall)
                   * journal.surface_roughness_m**3)
    front = _captive_front(t, low, high)
    loaded_fraction = min(1., 2*radius/length)
    for event in obs.events:
        at = round(event.time_s*SR)
        if 0 <= at < len(texture) and event.energy_j > 0.:
            # One hemisphere of the local wave leaves the interface, the
            # other loads the stock along with the remaining strain.
            first = .5*min(summit_work, event.energy_j)
            spread = (event.energy_j-first)*loaded_fraction
            size = min(len(pulse), len(texture)-at)
            first_gain = math.sqrt(first*release_transmission)
            spread_gain = math.sqrt(spread*release_transmission)
            texture[at:at+size] += (first_gain*front[:size]
                                    + spread_gain*pulse[:size])
    texture = project_source(texture, obs, "specimen", "support")
    return texture, local_share, efficiency


def _captive_face_pulse(stock, length, width, gauge, radius, low, high, drive):
    """Build the same diffuse impulse response used by every captive drive."""
    t = np.arange(math.ceil(SR*_CAPTIVE_RELAXATION_S*math.log(1000.)))/SR
    # Two successive reservoirs with the same energy decay rate give a
    # face energy envelope proportional to t*exp(-2*t/tau).
    envelope = np.sqrt(t/_CAPTIVE_RELAXATION_S)*np.exp(-t/_CAPTIVE_RELAXATION_S)
    seed_key = (stock.name, length, width, gauge, radius)
    face_seed = zlib.crc32(repr(seed_key).encode())
    diffuse = np.random.default_rng(face_seed).standard_normal(len(t))*envelope
    pulse = band_filter(diffuse, (low, high), SR)
    pulse /= np.linalg.norm(pulse)
    texture = lfilter(pulse, [1.], drive)
    return t, pulse, texture


def _captive_front(t, low, high):
    """Unit impulse response of the radiating face band."""
    impulse = np.zeros_like(t)
    impulse[0] = 1.
    return band_filter(impulse, (low, high), SR)
