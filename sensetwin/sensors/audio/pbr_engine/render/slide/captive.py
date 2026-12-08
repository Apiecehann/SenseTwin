"""Captive slide mechanism rendering."""
from __future__ import annotations
import math
import numpy as np
import zlib
from ...core.constants import AIR_IMPEDANCE, C_AIR, SR
from ...physics.bodies import BodyGeometrySpec
from ..constants import GLOBAL_MIC_GAIN, _CAPTIVE_RELAXATION_S
from ..kernels.modes import band_filter, driven_modes
from ...physics.modal.plate import cantilever_bank
from ...physics.body import compile_body_resonator
from scipy.signal import lfilter
from ...evidence.materials import material_name
from ...physics.slide.fields import panel_radiation
from ...core.contact_law import reduced_modulus
from dataclasses import replace
from ...material.si.catalog import resolve_si_material
from ..kernels.patches import spatial_renewal


class SlideCaptiveMixin:
    def _render_captive_slide(self, obs, journal, wall):
        """Prescribed slip on a conforming guide excites the moving stock in bending."""
        speed = abs(obs.slip_speed_48k)
        work = obs.contact_mu*obs.load_n_48k*speed
        if len(obs.power_w_48k):
            work = np.minimum(work, obs.power_w_48k)
        radius = obs.joint_radius_m if obs.joint_radius_m is not None else obs.char_length_m/2
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("Invalid joint radius")
        stock = resolve_si_material(material_name(obs.source_body_material) or journal.name)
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
        else:
            # The inserted blade bends about its thin axis. The bounding box
            # includes its bow; the loaded blade is at most one bore wide.
            width = min(width, 2*radius)
            gauge = min(depth, obs.mass_kg/(stock.density_kg_m3*length*width))
            bank = cantilever_bank(stock, (length,width,gauge),
                                                    length, obs.mass_kg, None)
            lead = 0.

        # Independent opposing summits convert a fraction of tangential work
        # into transverse motion. A thread also climbs the helix angle.
        spacing = math.sqrt(radius*journal.surface_roughness_m)
        slope = journal.surface_roughness_m/spacing
        # In addition to climbing a slope, a bristle unloads its elastic
        # shear strain on transition from static to dynamic traction.
        shear = obs.contact_mu*(1.-journal.mu_dynamic/journal.mu_static) if journal.mu_static > 0. else 0.
        if obs.joint_submode == "mortise_lock":
            # A key bit bears directly on the detents; the incident traction
            # resolves into shear and normal force at the friction angle.
            shear = obs.contact_mu
        ratio = slope*slope + lead*lead + shear*shear
        transverse = ratio/(1.+ratio)
        travel = np.cumsum(obs.slip_speed_48k)/SR
        contact_width = min(2*radius, obs.thread_pitch_m) if lead > 0. else 2*radius
        renewal = spatial_renewal(travel, spacing, max(1., contact_width/spacing),
                                  SR, speed, obs.seed)
        # Releasing the elastic fraction of the local friction work excites a
        # short modal ring even when the drive packets fall below resolution.
        z1 = journal.density_kg_m3*journal.wave_speed_m_s
        z2 = wall.density_kg_m3*wall.wave_speed_m_s
        transmission = 4*z1*z2/(z1+z2)**2
        drive = renewal*np.sqrt(transverse*transmission*work/SR)
        release_transmission = transmission
        bank = self._captive_bank(bank)
        pressure = driven_modes(drive, bank, SR)
        modes = bank.frequency_hz
        if not len(modes):
            # Sub-wavelength stock can have all resonances outside the audio band.
            # The local contact still transmits a compression wave to air.
            air = AIR_IMPEDANCE
            corner = min(C_AIR/(2*math.pi*radius), SR/5)
            pressure = band_filter(drive, (corner/2, 2*corner), SR)*math.sqrt(
                SR*air/(2*math.pi)*4*air*z1/(air+z1)**2)
        if obs.joint_submode == "screw_thread" and obs.thread_pitch_m > 0.:
            # One engaged turn of the base flexes as a narrow ring. A rounded
            # flank of pitch p has curvature scale p/(2*pi). The contact radius
            # relative to the envelope sets the fraction coupled to its shell.
            pitch = obs.thread_pitch_m
            flank_gauge = min(radius, pitch/(2*math.pi))
            collar_mass = 2*math.pi*radius*pitch*flank_gauge*journal.density_kg_m3
            collar = BodyGeometrySpec(journal.name, "thin_bowl_shell", collar_mass,
                                      (radius, pitch, flank_gauge), flank_gauge)
            rim = self._captive_bank(compile_body_resonator(journal, collar))
            modes = np.r_[modes, rim.frequency_hz]
            shell_share = min(1., (radius/r)**2)
            # Normal contact damping referred to the helical travel coordinate.
            impedance = journal.density_kg_m3*journal.wave_speed_m_s*pitch*flank_gauge
            flank_share = impedance/(impedance + (obs.contact_kd or 0.)*lead**2)
            # A catch impulse also unloads through this same damped flank.
            release_transmission *= flank_share
            pressure = (math.sqrt(shell_share)*pressure +
                        math.sqrt((1-shell_share)*flank_share)*driven_modes(drive, rim, SR))
        if obs.support_dims_m and obs.receiver_body_material:
            housing = resolve_si_material(obs.receiver_body_material)
            dims = obs.support_dims_m
            mass = obs.target_mass_kg or housing.density_kg_m3*math.prod(dims)
            fixture = BodyGeometrySpec(housing.name, "solid_block", mass, dims)
            mounted = self._captive_bank(compile_body_resonator(housing, fixture))
            if len(mounted.frequency_hz):
                # The loaded footprint covers only part of the housing face.
                # Equal and opposite contact tractions drive the two ports.
                share = min(1., math.pi*radius**2/(dims[0]*dims[1]))
                pressure = math.sqrt(1-share)*pressure - math.sqrt(share)*driven_modes(drive, mounted, SR)
                modes = np.r_[modes, mounted.frequency_hz]
        # The mated strip also launches short bending waves over its contact
        # width. Partition work between this local face and global modes.
        footprint = min(1., 2*radius/width)
        local_share = footprint**2/(1+footprint**2)
        low = min(C_AIR/(2*math.pi*length), SR/8)
        high = min(C_AIR/(2*math.pi*radius), SR/3)
        high = max(2*low, high)
        efficiency = panel_radiation(stock, (length, width, gauge), obs.mass_kg, math.sqrt(low*high))
        # A detent releases stored normal strain directly across the contact
        # footprint. Unresolved phases on the radiating face give a diffuse
        # impulse response with the same loaded decay as the resolved modes.
        t = np.arange(math.ceil(SR*_CAPTIVE_RELAXATION_S*math.log(1000.)))/SR
        # Energy travels from the patch to the face before radiating. Two
        # successive reservoirs with the same energy decay rate give a face
        # energy envelope proportional to t*exp(-2*t/tau).
        envelope = np.sqrt(t/_CAPTIVE_RELAXATION_S)*np.exp(-t/_CAPTIVE_RELAXATION_S)
        # The same face has the same impulse response across different drives.
        face_seed = zlib.crc32(repr((stock.name, length, width, gauge, radius)).encode())
        diffuse = np.random.default_rng(face_seed).standard_normal(len(t))*envelope
        pulse = band_filter(diffuse, (low, high), SR)
        pulse /= np.linalg.norm(pulse)
        texture = lfilter(pulse, [1.], drive)
        # The first unloading summit gives a compact wavefront. Bound its
        # energy by Hertz work (2/5 k delta^(5/2)) for a rounded summit of
        # radius and height h. Additional released strain spans the guide.
        summit_work = (8./15 * reduced_modulus(journal, wall)
                       * journal.surface_roughness_m**3)
        impulse = np.zeros_like(t)
        impulse[0] = 1.
        front = band_filter(impulse, (low, high), SR)
        loaded_fraction = min(1., 2*radius/length)
        for event in obs.events:
            at = round(event.time_s*SR)
            if 0 <= at < len(texture) and event.energy_j > 0.:
                # One hemisphere of the local wave leaves the interface, the
                # other loads the stock along with the remaining strain.
                first = .5*min(summit_work, event.energy_j)
                spread = (event.energy_j-first)*loaded_fraction
                size = min(len(pulse), len(texture)-at)
                texture[at:at+size] += (math.sqrt(first*release_transmission)*front[:size]
                                        + math.sqrt(spread*release_transmission)*pulse[:size])
        y = GLOBAL_MIC_GAIN*pressure
        y += self._render_modal_impacts(bank, obs.events, obs.n_samples, obs.mass_kg, journal, wall)
        y = math.sqrt(1-local_share)*y + GLOBAL_MIC_GAIN*texture*math.sqrt(
            local_share*efficiency*SR*AIR_IMPEDANCE/(2*math.pi))
        credit = self._contact_credit(replace(obs, power_w_48k=work))
        y = self._budget_pressure(y, GLOBAL_MIC_GAIN**2*credit)
        return (.84*np.tanh(y/.84)).astype(np.float32), {"mechanism":"joint_"+obs.joint_submode,
                "events_count":len(obs.events), "modes_hz":modes.tolist()}
