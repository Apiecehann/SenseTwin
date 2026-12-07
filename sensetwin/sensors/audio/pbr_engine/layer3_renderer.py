"""Pressure radiation from observed body contact, material deformation and fluid flow."""
from __future__ import annotations

import ctypes as C
from dataclasses import replace
import math
import os
from pathlib import Path
import sys
import zlib
from typing import Any

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from .layer1_extractor import CausalSceneObservation, SR, resolve_strike_kinematics
from .presets import PBRAcousticLibrary
from .sim_bridge import SDTFluidControls
from .distributed_contact import (driven_modes, spatial_renewal, modal_overlap_factor, traction_modes, patch_traction, asperity_excitation, band_filter, patch_excitation, panel_radiation, joint_panel_pressure, compliant_rubbing, film_drain, grain_impacts, entrained_bubbles, air_column_noise,
                                  liquid_entry, render_avalanche, render_grains, deforming_pressure,
                                  flexural_release, shell_buckling, limit_deformation_work, surface_bubbles)
from . import layer2_principled as PrincipledLayer2
from .layer2_principled import BodyGeometrySpec, CompiledImpactPlan, ImpactEvent
from .loaded_contact import _reconstruct_residual_pulse
from .si_materials import resolve_si_material
from .evidence_geometry import contact_parameters, bearing_radius, contact_pair_names, material_name, tabletop_material_name

GLOBAL_MIC_GAIN = 0.186  # digital full scale per pascal at the one-metre virtual microphone
_CAPTIVE_RELAXATION_S = .003  # amplitude e-folding time of the jaw and mating interface


class PBRPhysicalRenderer(SDTFluidControls):
    """Renders standalone 48 kHz physical audio from `CausalSceneObservation` + `PBRAcousticLibrary`."""

    def __init__(
        self,
        library: PBRAcousticLibrary,
        sdt_fluid_so_path: Path,
        worldsonus_repo_root: Path | None = None,
    ) -> None:
        self.lib = library
        ws_root = worldsonus_repo_root
        if ws_root is None:
            env_ws = os.environ.get("WORLDSONUS_ROOT")
            ws_root = Path(env_ws) if env_ws else None
        if ws_root is not None and str(ws_root) not in sys.path:
            sys.path.insert(0, str(ws_root))

        self.sdt_so = C.CDLL(str(sdt_fluid_so_path))
        self.sdt_so.sdt_pbr_render_fluid_stir.argtypes = [
            C.POINTER(C.c_double),  # power_w
            C.POINTER(C.c_double),  # aux_power_w
            C.POINTER(C.c_double),  # flow_mod
            C.POINTER(C.c_double),  # bubble_rate_hz
            C.POINTER(C.c_double),  # fill_fraction
            C.c_double,             # min_radius_m
            C.c_double,             # max_radius_m
            C.c_double,             # exp_radius
            C.c_double,             # rise_factor
            C.c_double,             # viscosity_cst
            C.c_double,             # shear_gain
            C.c_double,             # bubble_gain
            C.c_double,             # cup_height_m
            C.c_double,             # cup_radius_m
            C.c_double,             # cup_q
            C.c_double,             # cup_mix
            C.POINTER(C.c_double),  # drop_times_s
            C.POINTER(C.c_double),  # drop_radii_m
            C.POINTER(C.c_double),  # drop_amps
            C.c_int,                # n_drops
            C.c_uint64,              # seed
            C.c_double,             # sample_rate
            C.POINTER(C.c_double),  # out_audio
            C.c_int,                # n_samples
        ]
        self.sdt_so.sdt_pbr_render_fluid_stir.restype = C.c_int

        self.sdt_so.sdt_pbr_render_lugre_friction.argtypes = [
            C.POINTER(C.c_double),
            C.POINTER(C.c_double),
            C.POINTER(C.c_double),
            C.POINTER(C.c_double),
            C.c_int,
            C.c_double,
            C.c_double,
            C.c_double,
            C.c_double,
            C.c_double,
            C.c_double,
            C.c_double,
            C.c_double,
            C.c_uint64,
            C.c_double,
            C.POINTER(C.c_double),
            C.POINTER(C.c_double),
            C.POINTER(C.c_double),
            C.c_int,
        ]
        self.sdt_so.sdt_pbr_render_lugre_friction.restype = C.c_int

        # An older library remains usable by the other mechanisms.
        if hasattr(self.sdt_so, "sdt_pbr_render_principled_impacts"):
            arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
            fn = self.sdt_so.sdt_pbr_render_principled_impacts
            fn.argtypes = [arr, C.c_int, arr, arr, C.c_int, arr, arr, C.c_int,
                           arr, C.c_double, arr, arr, arr, arr, arr, C.c_int, C.c_int]
            fn.restype = C.c_int
        if hasattr(self.sdt_so, "sdt_pbr_render_principled_impacts_quad"):
            arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
            dptr = C.POINTER(C.c_double)
            fn_q = self.sdt_so.sdt_pbr_render_principled_impacts_quad
            fn_q.argtypes = [arr, C.c_int, dptr, arr, arr, C.c_int, dptr, arr, arr, C.c_int,
                             arr, C.c_double, arr, arr, arr, arr, arr, C.c_int, C.c_int]
            fn_q.restype = C.c_int

    def render_mono_48k(self, obs: CausalSceneObservation) -> tuple[np.ndarray, dict[str, Any]]:
        n = obs.n_samples
        if obs.verified_non_contact:
            return np.zeros(n, dtype=np.float32), {"active": False, "mechanism": obs.mechanism_kind}

        dispatch = {
            "curved_track_roll": self._render_principled_rigid_contact,
            "solid_block_slide_impact": self._render_principled_rigid_contact,
            "hollow_vessel_nesting": self._render_principled_rigid_contact,
            "elastic_bounce": self._render_principled_rigid_contact,
            "open_vessel_chime": self._render_principled_rigid_contact,
            "hollow_box_lid_tap": self._render_principled_rigid_contact,
            "solid_sphere_roll_collide": self._render_principled_rigid_contact,
            "heavy_disc_precession": self._render_principled_rigid_contact,
            "planar_guided_slide": self._render_principled_rigid_contact,
            "joint_lugre_and_seal": self._render_joint_lugre_and_seal,
            "soft_deform_fracture": self._render_soft_deform_fracture,
            "fluid_basin_stir": self._render_fluid_basin_stir,
            "granular_flow": self._render_granular_flow,
        }
        fn = dispatch.get(obs.mechanism_kind)
        if fn is None:
            raise ValueError(f"Unsupported mechanism_kind: {obs.mechanism_kind}")
        if fn in (self._render_principled_rigid_contact, self._render_joint_lugre_and_seal):
            for name in ("load_n_48k", "slip_speed_48k", "travel_speed_48k", "rail_load_n_48k",
                         "power_w_48k", "seam_fraction_48k"):
                channel = np.asarray(getattr(obs, name))
                if channel.shape not in {(0,), (n,)} or not np.isfinite(channel).all():
                    raise ValueError(f"{name} must be finite and sample-aligned")
        return fn(obs)

    @staticmethod
    def _render_modal_impacts(bank, events, n_samples, moving_mass, material, receiver, *, include_direct: bool = True):
        """Finite-duration contact impulses excite a bank with energy-bounded SI velocity pickups."""
        out = np.zeros(n_samples)
        if n_samples <= 0:
            return out
        impedance = math.sqrt(receiver.density_kg_m3*receiver.contact_modulus_pa)
        air = PrincipledLayer2.AIR_IMPEDANCE
        transmission = 4*air*impedance/(air+impedance)**2
        radius = (3*moving_mass/(4*math.pi*material.density_kg_m3))**(1/3)
        stiffness = PrincipledLayer2.reduced_modulus(material, receiver)
        clip_end = n_samples / float(SR)
        pickups_2d = np.asarray(bank.per_event_pickup_gains, dtype=np.float64)
        n_rows = pickups_2d.shape[0] if pickups_2d.ndim == 2 else 0
        for ev_idx, event in enumerate(events):
            if not (0.0 <= event.time_s < clip_end) or event.energy_j <= 0.0:
                continue
            at = int(round(event.time_s * SR))
            if at < 0 or at >= n_samples:
                continue
            speed = abs(event.v_impact_m_s or math.sqrt(2*event.energy_j/moving_mass))
            tau = event.tau_c_s or PrincipledLayer2.hertz_duration(moving_mass,radius,stiffness,speed)
            width = max(2, math.ceil(tau*SR))
            pulse = np.sin(math.pi*(np.arange(width)+.5)/width)
            impulse = math.sqrt(2*moving_mass*event.energy_j)
            # Compact compression wave from the change in contact force.
            if include_direct:
                edge = np.diff(pulse, prepend=0., append=0.)
                size = min(len(edge), n_samples-at)
                out[at:at+size] += (edge[:size]/np.linalg.norm(edge)
                                    *math.sqrt(SR*event.energy_j*air*transmission/(4*math.pi)))
            if len(bank.frequency_hz) == 0 or n_rows == 0:
                continue
            # Use per-event pickup row when provided, otherwise broadcast row 0 deliberately.
            row_p = pickups_2d[ev_idx] if ev_idx < n_rows else pickups_2d[0]
            # Bound total deposited modal kinetic energy (1/2)*J^2*sum(p_j^2/M_j) <= E_in.
            y_tot = float(np.sum((row_p ** 2) / bank.mass_kg))
            eff_impulse = min(impulse, math.sqrt(2.0 * event.energy_j / y_tot)) if y_tot > 0.0 else 0.0
            if eff_impulse <= 0.0:
                continue
            pulse_norm = pulse / pulse.sum()
            for hz, rt, mass, readout, pickup in zip(bank.frequency_hz, bank.rt60_s, bank.mass_kg,
                                                      bank.gain_rad, row_p):
                if pickup == 0.0 or readout == 0.0:
                    continue
                size = min(n_samples-at, math.ceil(rt*SR)+width)
                t = np.arange(size)/SR
                gamma = math.log(1000.0) / rt
                w = 2.0 * math.pi * hz
                # Exact damped-velocity Green function (zero displacement integral).
                response = np.exp(-gamma * t) * (np.cos(w * t) - (gamma / w) * np.sin(w * t))
                out[at:at+size] += (eff_impulse * readout * pickup / mass
                                    * np.convolve(response, pulse_norm)[:size])
        return GLOBAL_MIC_GAIN*out

    def _call_lugre_c(
        self,
        freqs: list[float],
        rt60s: list[float],
        masses: list[float],
        gains: list[float],
        mat_key: str,
        slip_48k: np.ndarray,
        load_48k: np.ndarray,
        seed: int,
        contact_mu: float,
    ) -> np.ndarray:
        preset = self.lib.get_material(mat_key)
        f_arr = np.ascontiguousarray(freqs, dtype=np.float64)
        rt_arr = np.ascontiguousarray(rt60s, dtype=np.float64)
        m_arr = np.ascontiguousarray(masses, dtype=np.float64)
        g_arr = np.ascontiguousarray(gains, dtype=np.float64)
        vs_arr = np.ascontiguousarray(slip_48k, dtype=np.float64)
        fn_arr = np.ascontiguousarray(load_48k, dtype=np.float64)
        if f_arr.ndim != 1 or rt_arr.ndim != 1 or m_arr.ndim != 1 or g_arr.ndim != 1:
            raise ValueError("LuGre modal arrays must be 1D")
        n_m = len(f_arr)
        if not (len(rt_arr) == len(m_arr) == len(g_arr) == n_m):
            raise ValueError(f"Mismatched LuGre modal lengths: {n_m}, {len(rt_arr)}, {len(m_arr)}, {len(g_arr)}")
        if n_m == 0:
            return np.zeros(len(vs_arr), dtype=np.float64)
        if n_m > 128:
            raise ValueError(f"LuGre modal count {n_m} exceeds native limit 128")
        if vs_arr.ndim != 1 or fn_arr.ndim != 1 or len(vs_arr) != len(fn_arr):
            raise ValueError(f"Mismatched LuGre control arrays: slip={vs_arr.shape}, load={fn_arr.shape}")
        if not (np.all(np.isfinite(f_arr)) and np.all(f_arr > 0.0)
                and np.all(np.isfinite(rt_arr)) and np.all(rt_arr > 0.0)
                and np.all(np.isfinite(m_arr)) and np.all(m_arr > 0.0)
                and np.all(np.isfinite(g_arr))
                and np.all(np.isfinite(vs_arr)) and np.all(np.isfinite(fn_arr))):
            raise ValueError("Non-finite or non-positive values in LuGre native inputs")
        if not math.isfinite(contact_mu) or contact_mu < 0.0:
            raise ValueError(f"Invalid LuGre contact_mu: {contact_mu!r}")
        n = len(vs_arr)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        # Preserve exact zero friction when contact_mu == 0.
        if contact_mu == 0.0:
            return np.zeros(n, dtype=np.float64)
        out = np.zeros(n, dtype=np.float64)
        mu_static = float(contact_mu * preset.mu_static / preset.mu_dynamic) if contact_mu > 0.0 else 0.0

        rc = self.sdt_so.sdt_pbr_render_lugre_friction(
            f_arr.ctypes.data_as(C.POINTER(C.c_double)),
            rt_arr.ctypes.data_as(C.POINTER(C.c_double)),
            m_arr.ctypes.data_as(C.POINTER(C.c_double)),
            g_arr.ctypes.data_as(C.POINTER(C.c_double)),
            C.c_int(n_m),
            C.c_double(mu_static),
            C.c_double(float(contact_mu)),
            C.c_double(preset.stribeck_v_m_s),
            C.c_double(0.18),
            C.c_double(preset.bristle_stiffness),
            C.c_double(preset.bristle_dissipation),
            C.c_double(preset.lugre_viscosity),
            C.c_double(0.),
            C.c_uint64(seed),
            C.c_double(float(SR)),
            vs_arr.ctypes.data_as(C.POINTER(C.c_double)),
            fn_arr.ctypes.data_as(C.POINTER(C.c_double)),
            out.ctypes.data_as(C.POINTER(C.c_double)),
            C.c_int(n),
        )
        if rc != 0:
            raise RuntimeError(f"sdt_pbr_render_lugre_friction failed with code {rc}")
        return out

    def _call_fluid_c(
        self,
        power_w: np.ndarray,
        aux_power_w: np.ndarray,
        flow_mod: np.ndarray,
        bubble_rate_hz: np.ndarray,
        fill_fraction: np.ndarray,
        min_r: float,
        max_r: float,
        exp_r: float,
        rise_f: float,
        visc_cst: float,
        shear_g: float,
        bub_g: float,
        cup_h_m: float,
        cup_r_m: float,
        cup_q: float,
        cup_mix: float,
        droplet_events: list[tuple[float, float, float]],
        seed: int,
        n_samples: int | None = None,
    ) -> np.ndarray:
        n = int(n_samples) if n_samples is not None else len(power_w)
        if n <= 0:
            return np.zeros(0, dtype=np.float64)

        def _req_buf(arr: np.ndarray, name: str) -> np.ndarray:
            a = np.asarray(arr, dtype=np.float64)
            if a.ndim != 1:
                raise ValueError(f"Fluid buffer {name!r} must be 1D, got shape {a.shape}")
            if len(a) == 0:
                return np.zeros(n, dtype=np.float64)
            if len(a) != n:
                raise ValueError(f"Fluid buffer {name!r} length {len(a)} does not match n_samples={n}")
            if not np.all(np.isfinite(a)):
                raise ValueError(f"Fluid buffer {name!r} contains non-finite values")
            return np.ascontiguousarray(a, dtype=np.float64)

        pw = _req_buf(power_w, "power_w")
        apw = _req_buf(aux_power_w, "aux_power_w")
        mod = _req_buf(flow_mod, "flow_mod")
        brate = _req_buf(bubble_rate_hz, "bubble_rate_hz")
        ffrac = _req_buf(fill_fraction, "fill_fraction")
        out = np.zeros(n, dtype=np.float64)

        # Stable-sort droplet tuples by event time so earlier unsorted entries never block/delay later drops.
        valid_drops = [
            (float(d[0]), float(d[1]), float(d[2]))
            for d in droplet_events
            if math.isfinite(d[0]) and math.isfinite(d[1]) and math.isfinite(d[2]) and 0.0 <= float(d[0]) < n / float(SR)
        ]
        valid_drops.sort(key=lambda d: d[0])
        n_drops = len(valid_drops)
        if n_drops > 0:
            d_t = np.ascontiguousarray([d[0] for d in valid_drops], dtype=np.float64)
            d_r = np.ascontiguousarray([d[1] for d in valid_drops], dtype=np.float64)
            d_a = np.ascontiguousarray([d[2] for d in valid_drops], dtype=np.float64)
            p_dt = d_t.ctypes.data_as(C.POINTER(C.c_double))
            p_dr = d_r.ctypes.data_as(C.POINTER(C.c_double))
            p_da = d_a.ctypes.data_as(C.POINTER(C.c_double))
        else:
            p_dt = C.POINTER(C.c_double)()
            p_dr = C.POINTER(C.c_double)()
            p_da = C.POINTER(C.c_double)()

        rc = self.sdt_so.sdt_pbr_render_fluid_stir(
            pw.ctypes.data_as(C.POINTER(C.c_double)),
            apw.ctypes.data_as(C.POINTER(C.c_double)),
            mod.ctypes.data_as(C.POINTER(C.c_double)),
            brate.ctypes.data_as(C.POINTER(C.c_double)),
            ffrac.ctypes.data_as(C.POINTER(C.c_double)),
            C.c_double(min_r),
            C.c_double(max_r),
            C.c_double(exp_r),
            C.c_double(rise_f),
            C.c_double(visc_cst),
            C.c_double(shear_g),
            C.c_double(bub_g),
            C.c_double(cup_h_m),
            C.c_double(cup_r_m),
            C.c_double(cup_q),
            C.c_double(cup_mix),
            p_dt,
            p_dr,
            p_da,
            C.c_int(n_drops),
            C.c_uint64(seed),
            C.c_double(float(SR)),
            out.ctypes.data_as(C.POINTER(C.c_double)),
            C.c_int(n),
        )
        if rc != 0:
            raise RuntimeError(f"sdt_pbr_render_fluid_stir failed with code {rc}")
        return out

    @staticmethod
    def _contact_geometry(obs):
        primary = resolve_si_material(obs.primary_material)
        secondary = resolve_si_material(obs.secondary_material)
        span = obs.support_length_m

        if obs.primary_shape and obs.secondary_shape:
            def body(shape, mat, mass, dims, radius, fixed, boundary):
                if shape == "thin_bowl_shell" and dims is None:
                    r_b = radius or (0.06 if mass is None else math.sqrt(mass / (mat.density_kg_m3 * math.pi * 0.0045 * (1 + 0.28**2))))
                    height = .28*r_b
                    gauge = min(.0045, .1*r_b)
                    dims = (r_b, height, gauge)
                elif shape == "solid_sphere" and dims is None:
                    r_s = radius if (radius is not None and radius > 0) else (
                        (3.0 * mass / (4.0 * math.pi * mat.density_kg_m3)) ** (1.0 / 3.0) if mass is not None else 0.025
                    )
                    dims = (r_s, r_s, r_s)
                if dims is None:
                    m_est = mass if mass is not None else 0.10
                    side = (m_est/mat.density_kg_m3)**(1/3)
                    dims = (side,)*3
                thickness = obs.lid_thickness_m if shape == "closed_hollow_box" else dims[2]
                if fixed and mass is None:
                    if shape == "wire_rack":
                        volume = math.pi*(dims[1]/2)**2*dims[0]
                    elif shape == "thin_bowl_shell":
                        volume = math.pi*(dims[0]**2+dims[1]**2)*thickness
                    elif shape == "solid_sphere":
                        volume = (4.0/3.0)*math.pi*(dims[0]**3)
                    elif shape == "solid_cylinder":
                        volume = math.pi*(dims[0]**2)*dims[1]
                    elif shape == "open_cyl_vessel":
                        r_v, h_v, g_v = dims
                        fl_v = obs.vessel_floor_thickness_m if boundary == "table_resting" else g_v
                        fl_r = min(r_v, obs.vessel_radius_m) if boundary == "table_resting" else r_v
                        volume = math.pi*(fl_r**2)*fl_v + 2.0*math.pi*r_v*h_v*max(g_v, 1.0e-4)
                    else:
                        volume = math.prod(dims)
                    mass = mat.density_kg_m3*volume
                if shape == "open_cyl_vessel":
                    r, h, g_in = dims
                    floor = obs.vessel_floor_thickness_m if boundary == "table_resting" else g_in
                    floor_r = min(r, obs.vessel_radius_m) if boundary == "table_resting" else r
                    wall = (mass/mat.density_kg_m3-math.pi*floor_r**2*floor)/(2*math.pi*r*h)
                    if not (0.0 < wall < r):
                        wall = max(1.0e-4, min(0.5 * r, g_in))
                    return BodyGeometrySpec(mat.name, shape, mass, (r,h,wall), floor, boundary,
                                            is_static=fixed,
                                            mount_damping_ns_m=obs.mount_damping_override or 0.,
                                            floor_radius_m=floor_r, material_prior=mat)
                return BodyGeometrySpec(mat.name, shape, mass, dims, thickness, boundary,
                                        contact_radius_m=radius, is_static=fixed, face_indentation=mat.category=="wood",
                                        material_prior=mat)

            nested = obs.mechanism_kind == "hollow_vessel_nesting"
            boundary_a = "nested_in_vessel" if nested else ("wire_rack" if obs.secondary_shape == "wire_rack" else "free")
            if obs.mechanism_kind == "solid_sphere_roll_collide" and not obs.separate_slide_surface:
                boundary_a = "table_resting"
            a = body(obs.primary_shape, primary, obs.mass_kg, obs.primary_dims_m, obs.primary_radius_m,
                     obs.primary_is_static, boundary_a)
            if obs.support_indentation_modulus_pa:
                secondary = replace(secondary, transverse_modulus_ratio=obs.support_indentation_modulus_pa/secondary.contact_modulus_pa)
            b = body(obs.secondary_shape, secondary, obs.secondary_total_mass_kg or obs.target_mass_kg,
                     obs.secondary_dims_m, obs.secondary_radius_m, obs.secondary_is_static,
                     obs.support_boundary_b or "table_resting")
            if b.support_boundary == "rail_supported":
                b = replace(b, rail_spacing_m=obs.rail_spacing_m, rail_sep_axis=obs.rail_sep_axis,
                            rail_radius_m=obs.rail_radius_m,
                            fixture_mass_kg=obs.fixture_mass_kg or 0., fixture_thickness_m=obs.fixture_thickness_m,
                            fixture_offset_m=obs.fixture_offset_m, fixture_footprint_m=obs.fixture_footprint_m,
                            flexural_modulus_pa=obs.support_flexural_modulus_pa)
            if obs.secondary_is_modal_mass:
                b = replace(b, modal_mass_kg=obs.target_mass_kg)
            table = None
            if obs.support_table_material:
                bench = resolve_si_material(tabletop_material_name(obs.support_table_material))
                dims = obs.table_dims_m or (span, .65*span, .035*span)
                table = BodyGeometrySpec(bench.name, "flat_table", bench.density_kg_m3*math.prod(dims), dims, material_prior=bench)
            return a, b, table

        def sphere(mat, mass, radius=None):
            r = radius or (3*mass/(4*math.pi*mat.density_kg_m3))**(1/3)
            return BodyGeometrySpec(mat.name, "solid_sphere", mass, (r, r, r), material_prior=mat)

        def stock_or_dish(mat, mass, length, dims, boundary):
            if dims is None and mat.category in {"ceramic", "glass"}:
                gauge, aspect = .0045, .28
                radius = math.sqrt(mass/(mat.density_kg_m3*math.pi*gauge*(1+aspect**2)))
                return BodyGeometrySpec(mat.name, "thin_bowl_shell", mass,
                                        (radius, radius*aspect, gauge), gauge, boundary,
                                        contact_radius_m=gauge/2, material_prior=mat)
            # Without an aspect ratio, use a rectangular stock prior of equal volume.
            dims = dims or (2*length, length, length/2)
            return BodyGeometrySpec(mat.name, "solid_block", mass, dims, support_boundary=boundary, material_prior=mat)

        rolling = obs.mechanism_kind in {"solid_sphere_roll_collide", "curved_track_roll", "heavy_disc_precession"}
        table_name = obs.table_material
        if not table_name and obs.mechanism_kind != "hollow_vessel_nesting":
            table_name = obs.slide_surface_material
        guided = obs.mechanism_kind == "planar_guided_slide"
        if guided:
            table_name = secondary.name
        if rolling:
            table_name = obs.slide_surface_material or secondary.name
        surface = resolve_si_material(tabletop_material_name(table_name))
        table_dims = obs.table_dims_m or (span, .65*span, .035*span)
        table = BodyGeometrySpec(surface.name, "flat_table", surface.density_kg_m3*np.prod(table_dims),
                                 table_dims, support_boundary="table_resting", material_prior=surface)
        if (guided or rolling) and obs.support_dims_m:
            dims = obs.support_dims_m
            table = BodyGeometrySpec(surface.name, "flat_table", surface.density_kg_m3*math.prod(dims), dims, material_prior=surface)
        if guided:
            length = (obs.mass_kg/primary.density_kg_m3)**(1/3)
            a = stock_or_dish(primary, obs.mass_kg, length, obs.specimen_dims_m, "free")
            if obs.slide_submode in {"spatula", "stylus", "ridged_scrape"}:
                # Rounded tool edge and rectangular strip of the observed mass.
                radius = .003
                width = min(span, 2*length)
                dims = obs.specimen_dims_m or (obs.mass_kg/(primary.density_kg_m3*width*radius), width, radius)
                a = BodyGeometrySpec(primary.name, "solid_block", obs.mass_kg, dims, contact_radius_m=radius, material_prior=primary)
            if obs.slide_submode == "strip":
                # Only the paid-out strip between lip and guide vibrates.
                dims = obs.specimen_dims_m or (obs.char_length_m, obs.char_length_m/3, .0002)
                a = BodyGeometrySpec(primary.name, "flat_table", primary.density_kg_m3*math.prod(dims),
                                     dims, contact_radius_m=.003, material_prior=primary)
            if obs.slide_submode == "abrasive":
                a = replace(a, contact_radius_m=primary.surface_roughness_m)
            b = table
        elif rolling:
            if obs.primary_shape == "solid_cylinder" and obs.primary_dims_m:
                a = BodyGeometrySpec(primary.name,"solid_cylinder",obs.mass_kg,obs.primary_dims_m,
                                     contact_radius_m=obs.primary_radius_m, material_prior=primary)
            else:
                a = sphere(primary, obs.mass_kg, obs.rolling_radius_m)
            if primary.name == "phenolic_sphere":
                a = replace(a, support_boundary="table_resting")
                b = a
            else:
                b = table
        elif obs.mechanism_kind == "open_vessel_chime":
            b = BodyGeometrySpec.cylinder(primary, obs.mass_kg, obs.vessel_radius_m,
                                          obs.vessel_height_m, obs.vessel_floor_thickness_m, "table_resting",
                                          mount_damping_ns_m=obs.mount_damping_ns_m)
            a = sphere(secondary, obs.target_mass_kg)
        elif obs.mechanism_kind == "hollow_box_lid_tap":
            a = sphere(secondary, obs.mass_kg)
            b = BodyGeometrySpec(primary.name, "closed_hollow_box", obs.target_mass_kg,
                                 obs.box_dims_m, obs.lid_thickness_m, "edge_clamped", material_prior=primary)
        elif obs.mechanism_kind == "elastic_bounce":
            a = sphere(primary, obs.mass_kg, obs.rolling_radius_m)
            dims = obs.support_dims_m or (span, .8*span, .0125)
            shape = "porous_mat" if secondary.porosity_fibrous > .5 else "flat_table"
            b = BodyGeometrySpec(secondary.name, shape, secondary.density_kg_m3*np.prod(dims),
                                 dims, support_boundary="table_resting", material_prior=secondary)
        elif obs.mechanism_kind == "hollow_vessel_nesting":
            # Infer missing envelope dimensions from sheet area and a spun-shell gauge.
            gauge = .0012
            r = math.sqrt(obs.mass_kg/(primary.density_kg_m3*math.pi*gauge*(1+2*1.7)))
            h = 1.7*r
            if obs.specimen_dims_m:
                sx, sy, h = obs.specimen_dims_m
                r = (sx+sy)/4
            a = BodyGeometrySpec.cylinder(primary, obs.mass_kg, r, h, gauge, "nested_in_vessel")
            r = math.sqrt(obs.target_mass_kg/(secondary.density_kg_m3*math.pi*gauge*(1+.45**2)))
            h = .45*r
            if obs.support_dims_m:
                sx, sy, h = obs.support_dims_m
                r = (sx+sy)/4
            gauge = obs.target_mass_kg/(secondary.density_kg_m3*math.pi*(r*r+h*h))
            b = BodyGeometrySpec(secondary.name, "thin_bowl_shell", obs.target_mass_kg,
                                 (r, h, gauge), gauge, "table_resting", material_prior=secondary)
        else:
            if obs.primary_shape == "solid_sphere":
                a = sphere(primary, obs.mass_kg, obs.primary_radius_m)
            elif obs.specimen_radius_m and obs.specimen_dims_m is None:
                a = sphere(primary, obs.mass_kg, obs.specimen_radius_m)
            else:
                a = stock_or_dish(primary, obs.mass_kg, obs.char_length_m, obs.specimen_dims_m, "free")
            b = stock_or_dish(secondary, obs.target_mass_kg, obs.target_char_length_m,
                      obs.support_dims_m, "table_resting")
            if (secondary.category in {"metal", "stone"} and table.material == b.material
                    and not obs.table_material and obs.table_dims_m is None):
                # A massive catch surface is itself the receiver. Matching slide
                # and impact materials do not establish another backing plate.
                table = None
        return a, b, table

    @staticmethod
    def _seating_decay(obs, contacts, moving, receiver):
        n = obs.n_samples
        decay = np.ones(n)
        if moving.support_boundary != "nested_in_vessel" or not contacts:
            return decay
        start = int(min(c.time_s for c in contacts)*SR)
        speed = obs.slip_speed_48k if len(obs.slip_speed_48k) == n else np.zeros(n)
        # After first contact the local settling distance is of order a sheet
        # thickness. Use the free-fall time across the mean contacting gauge.
        t_relax = math.sqrt((moving.dims_m[2]+receiver.dims_m[2])/9.81)
        a = -math.expm1(-1/(t_relax*SR))
        # A past rim contact enables seating. Continuing motion unloads the damper.
        seated = np.exp(-np.abs(speed[start:])/(receiver.wall_thickness_m/t_relax))
        fraction = lfilter([a], [1., a-1.], seated)
        # Once the two shells actually seat, their interface dashpot is a
        # persistent load on the common motion. An isolated strike has no
        # such post-release load.
        overlap = min(moving.dims_m[2]/moving.dims_m[1], receiver.dims_m[2]/receiver.dims_m[1])
        seating_rate = max(0., obs.contact_kd or 0.)*overlap/(2*(moving.mass_kg+receiver.mass_kg))
        decay[start:] = np.exp(-fraction*(1/t_relax+seating_rate)/SR)
        return decay

    @staticmethod
    def _contact_pulse_stride(contact) -> int:
        # Hunt-Crossley damped rebound duration scales with b = diss_hc * v as ~tau * b^0.65.
        b_hc = max(0.0, float(contact.law.diss_hc) * float(contact.velocity_m_s))
        factor = max(8.0, 2.5 + 1.2 * (b_hc ** 0.65))
        return math.ceil(SR * float(contact.law.tau_c_s) * factor) + 128

    @staticmethod
    def _render_quadrature_bank_py(bank, plan_contacts, pulses, seating, n: int) -> np.ndarray:
        """Exact complex Rayleigh radiation bank matching loaded_contact.py & sdt_pbr_render_principled_impacts_quad."""
        out = np.zeros(n, dtype=np.float64)
        nm = len(bank.frequency_hz)
        if nm == 0 or not len(plan_contacts):
            return out
        quad = bank.quadrature_gain if bank.quadrature_gain is not None else np.zeros(nm, dtype=np.float64)
        pickups = np.asarray(bank.per_event_pickup_gains, dtype=np.float64)
        seating_arr = np.asarray(seating, dtype=np.float64) if seating is not None else None
        ln1000 = math.log(1000.0)
        for j in range(nm):
            hz = float(bank.frequency_hz[j])
            rt = float(bank.rt60_s[j])
            mass = float(bank.mass_kg[j])
            gain = float(bank.gain_rad[j])
            q_gain = float(quad[j])
            drive = np.zeros(n, dtype=np.float64)
            for e_i, c in enumerate(plan_contacts):
                st = math.floor(c.time_s * SR)
                if st >= n:
                    continue
                nf = pulses[e_i]
                nz = np.flatnonzero(nf != 0.0)
                if not len(nz):
                    continue
                ln = min(int(nz[-1]) + 1, n - st)
                if ln > 0:
                    drive[st : st + ln] += (float(pickups[e_i, j]) / (mass * SR)) * nf[:ln]
            angle = 2.0 * math.pi * hz / SR
            gamma = ln1000 / rt
            rad = math.exp(-gamma / SR)
            c_rot = rad * math.cos(angle)
            s_rot = rad * math.sin(angle)
            q_r = gamma / (2.0 * math.pi * hz)
            re_v = 0.0
            im_v = 0.0
            for i in range(n):
                dec = float(seating_arr[i]) if seating_arr is not None else 1.0
                nxt = (c_rot * re_v - s_rot * im_v) * dec + float(drive[i])
                im_v = (s_rot * re_v + c_rot * im_v) * dec
                re_v = nxt
                out[i] += gain * (-2.0 * q_r * re_v - (1.0 - q_r * q_r) * im_v) - q_gain * (re_v - q_r * im_v)
        return out

    def _principled_native(self, plan: CompiledImpactPlan, n, seating):
        if not hasattr(self.sdt_so, "sdt_pbr_render_principled_impacts"):
            raise RuntimeError("Rigid contact requires the v6 native principled impact symbol")
        def modes(bank):
            return np.column_stack((bank.frequency_hz, bank.rt60_s, bank.mass_kg, bank.gain_rad))
        a, b = plan.body_a, plan.body_b
        rows = np.array([(c.time_s, c.velocity_m_s, c.mass_eff_kg, c.law.k_hertz,
                          c.law.diss_hc, c.law.tau_c_s) for c in plan.contacts], dtype=np.float64)
        # Room for heavily damped Hunt-Crossley release and the causal decimation filter tail.
        stride = max(self._contact_pulse_stride(c) for c in plan.contacts)
        pulses = np.zeros((len(rows), stride))
        derivatives = np.zeros_like(pulses)
        audio, force, df = (np.zeros(n) for _ in range(3))
        # Causal rail-punch receiver dispatch: always advance body_b via single chronological
        # slab solver whenever punch_mass_kg > 0 so appending a late hold never alters earlier strikes!
        held = plan.punch_mass_kg > 0.0
        modes_a = np.ascontiguousarray(modes(a), dtype=np.float64)
        native_b = np.ascontiguousarray(modes(b)[:0] if held else modes(b), dtype=np.float64)
        pickup_a = np.ascontiguousarray(a.per_event_pickup_gains, dtype=np.float64)
        native_pickup_b = np.ascontiguousarray(b.per_event_pickup_gains[:, :len(native_b)], dtype=np.float64)
        seating_arr = np.ascontiguousarray(seating, dtype=np.float64)
        if seating_arr.ndim != 1 or len(seating_arr) != n:
            raise ValueError(f"seating_decay length mismatch: got {seating_arr.shape}, expected ({n},)")
        if len(modes_a) > 0 and pickup_a.shape != (len(rows), len(modes_a)):
            raise ValueError(f"ev_pickup_a shape mismatch: got {pickup_a.shape}, expected ({len(rows)}, {len(modes_a)})")
        if len(native_b) > 0 and native_pickup_b.shape != (len(rows), len(native_b)):
            raise ValueError(f"ev_pickup_b shape mismatch: got {native_pickup_b.shape}, expected ({len(rows)}, {len(native_b)})")
        has_quad_a = a.quadrature_gain is not None and len(modes_a) > 0
        has_quad_b = (not held) and b.quadrature_gain is not None and len(native_b) > 0
        if has_quad_a and np.asarray(a.quadrature_gain).shape != (len(modes_a),):
            raise ValueError(f"quad_a length mismatch: {np.asarray(a.quadrature_gain).shape} vs {len(modes_a)}")
        if has_quad_b and np.asarray(b.quadrature_gain).shape != (len(native_b),):
            raise ValueError(f"quad_b length mismatch: {np.asarray(b.quadrature_gain).shape} vs {len(native_b)}")
        has_quad_sym = hasattr(self.sdt_so, "sdt_pbr_render_principled_impacts_quad")
        if has_quad_sym and (has_quad_a or has_quad_b):
            qa_arr = np.ascontiguousarray(a.quadrature_gain, dtype=np.float64) if has_quad_a else None
            qb_arr = np.ascontiguousarray(b.quadrature_gain, dtype=np.float64) if has_quad_b else None
            p_qa = qa_arr.ctypes.data_as(C.POINTER(C.c_double)) if qa_arr is not None else C.POINTER(C.c_double)()
            p_qb = qb_arr.ctypes.data_as(C.POINTER(C.c_double)) if qb_arr is not None else C.POINTER(C.c_double)()
            rc = self.sdt_so.sdt_pbr_render_principled_impacts_quad(
                modes_a, len(modes_a), p_qa, pickup_a,
                native_b, len(native_b), p_qb, native_pickup_b,
                rows, len(rows), seating_arr, SR, audio, force, df, pulses, derivatives, stride, n)
        else:
            # Fallback for older DLL/SO without _quad symbol: exclude quad banks from legacy call
            # and render them in Python with exact complex Rayleigh quadrature!
            call_a = modes_a[:0] if has_quad_a else modes_a
            call_pa = pickup_a[:, :len(call_a)]
            call_b = native_b[:0] if has_quad_b else native_b
            call_pb = native_pickup_b[:, :len(call_b)]
            rc = self.sdt_so.sdt_pbr_render_principled_impacts(
                call_a, len(call_a), np.ascontiguousarray(call_pa, dtype=np.float64),
                call_b, len(call_b), np.ascontiguousarray(call_pb, dtype=np.float64),
                rows, len(rows), seating_arr, SR, audio, force, df, pulses, derivatives, stride, n)
            if not rc:
                if has_quad_a:
                    audio += self._render_quadrature_bank_py(a, plan.contacts, pulses, seating_arr, n)
                if has_quad_b:
                    audio += self._render_quadrature_bank_py(b, plan.contacts, pulses, seating_arr, n)
        if rc:
            raise RuntimeError(f"Principled native impact solver returned {rc}")
        if held:
            from .loaded_contact import held_receiver
            held_receiver(audio, plan, pulses, SR)
        return audio, force, df, pulses, derivatives

    @staticmethod
    def _porous_breath(pressure, band, seed):
        """One diffuse vent packet. Each pressure sample feeds acoustic energy, not phase."""
        lo, hi = band
        if not 0 < lo < min(hi, .48*SR):
            return np.zeros_like(pressure)
        hi = min(hi, .48*SR)
        width = hi-lo
        rng = np.random.default_rng(seed)
        phase = rng.uniform(0., 2*math.pi)
        # The central half of the vent band is frequency spread between flow
        # paths. The other half is the local packet's half-power bandwidth.
        tick = max(1, round(SR/width))
        ticks = np.arange(0, len(pressure)+tick, tick)
        rates = rng.uniform(lo+width/4, hi-width/4, len(ticks))
        omega = (2*math.pi/SR)*np.interp(np.arange(len(pressure)), ticks, rates)
        coupling = np.sqrt(-np.expm1(-2*math.pi*width/SR))*np.cos(phase+np.cumsum(omega))
        # Radiate through one real pressure port. Unradiated energy carries
        # forward, so short gated bursts retain their work at every random phase.
        out = np.empty_like(pressure)
        energy = 0.
        for i, p in enumerate(pressure):
            energy += p*p
            out[i] = coupling[i]*math.sqrt(energy)
            energy -= out[i]*out[i]
        return out

    @staticmethod
    def _driven_load(audio, start, bank, event_index, contact, force):
        """Modal velocity from actuator impulse continuing after the elastic collision."""
        from scipy.signal import fftconvolve
        impulse, duration, peak_force = contact.measured_load
        residual = float(impulse) - float(np.sum(force)) / SR
        remaining = float(duration) - float(contact.law.tau_c_s)
        if residual <= 0.0 or remaining <= 1.0 / SR or not len(bank.frequency_hz):
            return
        # Align with the native 96-sample linear-phase decimator's 48-sample transport delay.
        start += 48 + round(contact.law.tau_c_s * SR)
        if start >= len(audio):
            return
        # Peak-bounded smooth residual force conserving impulse and honoring peak_force ceiling.
        res_force = _reconstruct_residual_pulse(residual, remaining, float(peak_force), SR)
        size = min(len(audio) - start, len(res_force))
        if size <= 0:
            return
        impulses = res_force[:size] / SR
        tail = min(len(audio)-start, math.ceil(SR*max(bank.rt60_s)))
        t = np.arange(tail)/SR
        # Same damped-velocity / complex Rayleigh Green function and signed pickup as the native solver.
        decay = np.log(1000.)/bank.rt60_s
        omega = 2*np.pi*bank.frequency_hz
        readout = bank.per_event_pickup_gains[event_index]*bank.gain_rad/bank.mass_kg
        has_quad = bank.quadrature_gain is not None
        quad_read = (bank.per_event_pickup_gains[event_index]*bank.quadrature_gain/bank.mass_kg) if has_quad else np.zeros_like(readout)
        response = np.zeros(tail)
        for rate, w, gain, qg in zip(decay, omega, readout, quad_read):
            env = np.exp(-rate * t)
            c_wt = np.cos(w * t)
            s_wt = np.sin(w * t)
            q_r = rate / w
            if has_quad:
                response += env * (gain * (-2.0 * q_r * c_wt - (1.0 - q_r * q_r) * s_wt) - qg * (c_wt - q_r * s_wt))
            else:
                response += gain * env * (c_wt - q_r * s_wt)
        contribution = fftconvolve(impulses,response)
        count = min(len(audio)-start,len(contribution))
        audio[start:start+count] += contribution[:count]

    @staticmethod
    def _radiate_contacts(audio, plan, pulses, derivatives, pair_seed):
        # Retarded acceleration of an equivalent volume source. A sphere's
        # slice-area density integrates to 3u^2-2u^3 over transit fraction u.
        # Integrate each sample bin exactly to preserve impulse at any size.
        width = plan.acoustic_transit_s*SR
        u = np.minimum(np.arange(math.ceil(width)+1)/width, 1.)
        aperture = np.diff(u*u*(3-2*u))
        for index,(c, force, df) in enumerate(zip(plan.contacts, pulses, derivatives)):
            start = math.floor(c.time_s*SR)
            if c.measured_load and plan.punch_mass_kg <= 0.0:
                PBRPhysicalRenderer._driven_load(audio,start,plan.body_b,index,c,force)
            stride = PBRPhysicalRenderer._contact_pulse_stride(c)
            force, df = force[:stride], df[:stride]
            # Include the causal low-pass ring-down even for an isolated short pulse.
            count = min(len(audio)-start, len(force)+len(aperture)-1+math.ceil(8*SR/c.cutoff_hz))
            size = min(count, len(force))
            direct = np.convolve(df[:size], aperture)[:count]
            # The native derivative already has the Hertz pulse spectrum
            # and anti-alias filter. Retardation across the body is the
            # remaining spatial filter on rigid-body acceleration sound.
            if plan.resolved_contact:
                audio[start:start+len(direct)] += direct*c.direct_pa_per_n_s
            else:
                # Compatibility transfer for old observations with inferred geometry.
                excitation = np.zeros(count)
                excitation[:len(direct)] = direct*c.direct_pa_per_n_s
                rng = np.random.default_rng(pair_seed + start)
                excitation[:size] += force[:size]*rng.standard_normal(size)*c.texture_pa_per_n
                audio[start:start+count] += sosfilt(butter(4, c.cutoff_hz, fs=SR, output="sos"), excitation)
            if c.skin_pa_per_n:
                # The contact-radius breathing motion follows the compressive
                # force envelope over the loading half-cycle.
                skin = np.zeros(count)
                skin[:size] = force[:size]*c.skin_pa_per_n
                skin_lp = butter(2, min(.45*SR, .5/c.law.tau_c_s), fs=SR, output="sos")
                audio[start:start+count] += sosfilt(skin_lp, skin)
            for pressure,low,high in c.panel_fronts:
                high = min(high,.45*SR)
                if low < high:
                    length = min(len(audio)-start, len(force)+math.ceil(8*SR/(2*math.pi*low)))
                    drive = np.zeros(length)
                    drive[:min(length,len(force))] = force[:length]
                    band = butter(1,[low,high],btype="bandpass",fs=SR,output="sos")
                    audio[start:start+length] += pressure*sosfilt(band,drive)
            for port_index, port in enumerate(c.volume_radiators):
                # H(s) = s^2/(s^2+2*gamma*s+omega0^2). A full compression-
                # release cycle displaces zero net air; the force itself has DC.
                gamma = math.log(1000)/port.rt60_s
                omega0_sq = (2*math.pi*port.frequency_hz)**2+gamma**2
                k = 2*SR
                den = [k*k+2*gamma*k+omega0_sq, 2*(omega0_sq-k*k), k*k-2*gamma*k+omega0_sq]
                num = np.array([1., -2., 1.])*k*k*port.pressure_per_n
                length = min(len(audio)-start, len(force)+math.ceil(2*port.rt60_s*SR))
                padded_force = np.zeros(length)
                padded_force[:min(length, len(force))] = force[:length]
                pressure = lfilter(num, den, padded_force)
                # Add the missing coherence time in quadrature with the
                # contact pulse width. Long pulses already resolve the face.
                spread_sq = 1/port.coherent_bandwidth_hz**2 - 1/c.cutoff_hz**2
                if spread_sq > (2/SR)**2:
                    aperture_lp = butter(2, 1/math.sqrt(spread_sq), fs=SR, output="sos")
                    pressure = sosfilt(aperture_lp, pressure)
                if port.vent_time_s:
                    release = -math.expm1(-1/(SR*port.vent_time_s))
                    pressure = lfilter([release], [1., release-1.], pressure)
                    if port.puff_pa_per_n:
                        scattered = PBRPhysicalRenderer._porous_breath(pressure, port.breath_band_hz,
                                                                       (pair_seed, start, port_index))
                        pressure += scattered*(port.puff_pa_per_n/port.pressure_per_n)
                audio[start:start+length] += pressure
        if plan.enclosure_work_j:
            PBRPhysicalRenderer._bound_enclosure_pressure(audio, plan)

    @staticmethod
    def _bound_enclosure_pressure(audio, plan):
        # Pressure is in Pa at one metre. The hemispherical sum includes the
        # direct pulse, bending front and all ringing modes of both bodies.
        # Credit work at each strike, so overlapping tails cannot spend a
        # future strike's energy. Only an overdriven port needs sample updates.
        strikes = sorted((math.floor(c.time_s*SR), work, c.cutoff_hz)
                         for c, work in zip(plan.contacts, plan.enclosure_work_j))
        balance = 0.  # Sum of squared one-metre pressure samples available.
        for i, (start, work, cutoff) in enumerate(strikes):
            balance += work * (SR * PrincipledLayer2.AIR_IMPEDANCE / (2*math.pi))
            end = strikes[i+1][0] if i+1 < len(strikes) else len(audio)
            segment = audio[start:end]
            if not len(segment):
                continue
            # Release at most one contact-bandwidth energy decay per sample.
            fraction = -math.expm1(-4*math.pi*cutoff/SR)
            demand = np.sum(segment**2)
            if demand <= fraction*balance:
                balance -= demand
                continue
            for j, pressure in enumerate(segment):
                available = max(0., balance*fraction)
                if pressure**2 > available:
                    segment[j] = math.copysign(math.sqrt(available), pressure)
                balance -= segment[j]**2

    @staticmethod
    def _smooth_contact_patch(obs):
        return (obs.mechanism_kind == "planar_guided_slide"
                and bool(obs.scene_bodies or obs.specimen_dims_m or obs.primary_dims_m))

    def _spatial_slide(self, obs, plan, speed, power, travel, seed):
        load = obs.load_n_48k if len(obs.load_n_48k) == len(speed) else plan.reference_load_n
        patch = np.minimum(plan.footprint_width_m/2,
                           plan.hertz_m_per_cuberoot_n*np.cbrt(np.maximum(load, 0.)))
        width = sorted(obs.specimen_dims_m)[1] if obs.specimen_dims_m else plan.footprint_width_m
        tool = obs.scene_bodies.get(contact_pair_names(obs.scene_bodies)[0], {})
        if obs.slide_submode in {"stylus", "ridged_scrape"} or obs.primary_shape == "solid_sphere":
            width = 2*plan.hertz_m_per_cuberoot_n*plan.reference_load_n**(1/3)
        elif obs.primary_shape == "solid_cylinder":
            width = 2*(obs.primary_radius_m or width/2)
        # A blade spans the board across its edge. Its gauge sets the contact
        # radius along travel, while its transverse span sets the aperture.
        tracks = np.maximum(1., width/plan.correlation_m)
        if tool.get("bristle_count"):
            tracks = np.minimum(tracks, tool["bristle_count"])
        renewal = spatial_renewal(travel, plan.correlation_m, tracks, SR, speed, seed)
        # Across a rough face, independent microcontacts share the normal
        # force. Their Hertz radii scale with the cube root of load per track.
        aperture = 2*patch/np.cbrt(tracks)
        length = np.hypot(plan.correlation_m, aperture)
        cutoff = np.minimum(plan.cutoff_hz, speed/np.maximum(length, 1.e-12))
        slope = np.zeros_like(travel)
        curvature = np.zeros_like(travel)
        profiles = plan.surface_profiles or ((plan.strip, 1., plan.correlation_m),)
        norm = math.sqrt(sum(weight**2 for _, weight, _ in profiles))
        for index, (strip, weight, correlation) in enumerate(profiles):
            face_seed = zlib.crc32(str(index).encode(), seed)
            height_slope, bending = self.lib.spatial_profile(strip, travel, aperture, face_seed, correlation)
            slope += weight/norm*height_slope
            curvature += weight/norm*bending
        drive = np.sqrt(power)
        # A compact fluctuating contact cannot radiate a static surface slope.
        # The baffled face becomes efficient at ka ~ 1.
        radiation_corner = PrincipledLayer2.C_AIR/(2*math.pi*max(width/2, .001))
        radiation = butter(1, min(radiation_corner, .45*SR), btype="highpass", fs=SR, output="sos")
        dipole = radiation
        if obs.primary_shape == "flat_plate" and obs.primary_radius_m and obs.primary_dims_m:
            # A line load spans many tracks, but its two opposed traction
            # fields cancel over a narrower area than a square rubbing face.
            # Use the area-equivalent radius of the elliptical loaded edge.
            edge_radius = math.sqrt(width*min(obs.primary_dims_m))/2
            edge_corner = PrincipledLayer2.C_AIR/(2*math.pi*edge_radius)
            dipole = butter(1, min(edge_corner, .45*SR), btype="highpass", fs=SR, output="sos")
        diffuse = patch_traction(renewal*drive, cutoff, SR)
        # At fixed speed the time derivative of surface slope is proportional
        # to its spatial curvature. A common profile adds across tracks while
        # statistically independent summit pulses add in variance.
        compact = butter(1, min(radiation_corner, .45*SR), fs=SR, output="sos")
        velocity = np.diff(travel, prepend=0.)*SR
        # d(slope)/dt is measured in inverse seconds. The compact face time
        # constant converts it to the dimensionless direct pressure drive.
        profile = curvature*velocity/(2*math.pi*radiation_corner)
        near_field = (np.sqrt(tracks)*profile*drive + diffuse)/np.sqrt(1+tracks)
        # Opposite contact tractions form a compact dipole. The far field
        # loses one additional order at low ka through spatial cancellation.
        direct = sosfilt(np.vstack((compact, radiation, dipole)), near_field)
        # Structural modes integrate the two opposite forces. The bandwidth
        # of the forcing enters once, upstream of the resonators.
        exc = slope*drive/math.sqrt(2)
        # Elastic strain releases locally. The fraction coherent across a
        # summit falls as the loaded aperture exceeds its roughness height.
        coherent = plan.roughness_m / np.hypot(plan.roughness_m, aperture)
        impulses = renewal*drive*np.sqrt(coherent/2)
        # Local elastic release lasts one summit collision. Its repetition
        # rate follows travel even when the structural ring is much faster.
        # A summit of curvature ell^2/sigma bears its share of the load.
        # Its passage under traction and its elastic unloading both take
        # finite time. A compliant summit cannot snap faster than either.
        contact_length = min(width, plan.footprint_width_m)
        contacts = tracks*max(1., contact_length/plan.correlation_m)
        summit = plan.summit_hertz_m_per_cuberoot_n*np.cbrt(np.maximum(load, 0.)/contacts)
        passage = speed/np.maximum(2*summit, 1.e-12)
        release = plan.release_corner_hz*passage/np.hypot(plan.release_corner_hz, passage)
        # A finite contact supplies band-limited traction. Applying its
        # transfer to the signal also attenuates off-resonance forcing.
        contact_filter = butter(2, min(.45*SR, plan.cutoff_hz), fs=SR, output="sos")
        exc = sosfilt(contact_filter, exc)
        # Local junction releases can excite a high free mode even if the
        # load cell cannot follow it. Their own release corner enters below.
        # At one metre the compact source radiates volume acceleration.
        # Apply each body's piston radiation impedance to its modal velocity.
        def modal_pressure(bank, radius):
            corner = PrincipledLayer2.C_AIR/(2*math.pi*max(radius, .001))
            air = butter(1, min(corner, .45*SR), btype="highpass", fs=SR, output="sos")
            # Separate modes accumulate independent power. Coincident modes
            # driven by the same impulse retain their pressure cross terms.
            junctions = impulses*modal_overlap_factor(bank)
            return sosfilt(air, traction_modes(bank, exc, junctions, release, SR))

        body = (math.sqrt(1-plan.slider_share)*modal_pressure(plan.receiver, plan.baffle_radius_m)
                - math.sqrt(plan.slider_share)*modal_pressure(plan.slider, plan.footprint_width_m/2))
        # Calibrate the delivered branch powers after their complete transfer
        # functions. Running integrals depend only on work delivered so far.
        # A finite observation bandwidth spans several cycles of the lowest
        # structural mode and avoids following individual pressure oscillations.
        modes = np.r_[plan.receiver.frequency_hz, plan.slider.frequency_hz]
        cutoff_env = min(np.min(modes, initial=plan.cutoff_hz), plan.cutoff_hz)
        alpha = -math.expm1(-min(cutoff_env, 1/0.02)/SR)
        def mean_square(values):
            return lfilter([alpha], [1., alpha-1.], values)
        reference = mean_square(power)
        active_index = np.maximum.accumulate(np.where(power > 0, np.arange(len(power)), 0))
        def calibrated(field, share):
            energy = mean_square(field**2)
            gain = np.sqrt(np.divide(reference, energy, out=np.zeros_like(power),
                                     where=energy > np.finfo(float).eps*reference))
            return field*gain[active_index]*(plan.pressure_per_sqrt_w*math.sqrt(share))

        texture = calibrated(direct, (1-plan.click_share)*(1-plan.structural_share))
        modal = calibrated(body, (1-plan.click_share)*plan.structural_share)
        edge = butter(2, min(.45*SR, plan.click_corner_hz), fs=SR, output="sos")
        pulse = calibrated(sosfilt(radiation, sosfilt(edge, np.diff(renewal*drive, prepend=0.))), plan.click_share)
        pressure = texture + modal + pulse
        # Coherent cross terms can overdraw the three statistical allocations.
        # Credit the radiative fraction of Coulomb work at its arrival sample.
        available = min(plan.pressure_per_sqrt_w**2, PrincipledLayer2.AIR_IMPEDANCE/(2*math.pi))*power
        return self._budget_pressure(pressure, available)

    @staticmethod
    def _budget_pressure(pressure, credit):
        """Limit cumulative squared pressure to the work credited up to each sample."""
        cost = pressure**2
        deficit = np.cumsum(cost - credit)
        excess = np.diff(np.maximum.accumulate(np.maximum(deficit, 0.)), prepend=0.)
        return np.where(excess > 0, np.copysign(np.sqrt(np.maximum(0., cost-excess)), pressure), pressure)

    def _principled_slide(self, obs, plan, speed, power, seed, normal_share=None, signed_speed=None):
        n = len(power)
        travel = np.cumsum(signed_speed if signed_speed is not None and len(signed_speed) == n else speed)/SR
        if plan.slider is not None:
            return self._spatial_slide(obs, plan, speed, power, travel, seed)
        grain = self.lib.eval_scrape_grain_envelope(plan.strip, travel, seed, plan.grain_depth)
        if (obs.mechanism_kind in {"planar_guided_slide","curved_track_roll","heavy_disc_precession"} or
                (obs.mechanism_kind=="solid_sphere_roll_collide" and obs.scene_bodies
                 and obs.primary_geometry_basis!="physical_spec")):
            # Consume closed Layer 2 correlation spacing & contact parameters read-only.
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
        # Consume compiled receiver bank read-only (dashpot loading already closed in Layer 2).
        bank = plan.receiver
        weights = bank.gain_rad/np.sqrt(1+(bank.frequency_hz/max(plan.cutoff_hz, 1.0))**8)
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
            ka = 2*math.pi*hz*plan.baffle_radius_m/PrincipledLayer2.C_AIR
            directivity = 1+ka**2/(1+ka**2)
            body += (gain/norm)*math.sqrt(directivity/b0)*lfilter(b_res, a_res, exc_drive)
        slide = plan.pressure_per_sqrt_w*(math.sqrt(max(0.0, 1.0 - plan.structural_share))*tex*drive
                                         + math.sqrt(max(0.0, plan.structural_share))*sosfilt(lp, body))
        if normal_share is None:
            if plan.pressure_credit_per_w is not None:
                return self._budget_pressure(slide, plan.pressure_credit_per_w*power)
            return slide
        # A coherent rolling patch drives normal tabletop motion directly.
        accel = butter(1, min(plan.cutoff_hz, 0.45 * SR), btype="highpass", fs=SR, output="sos")
        normal_filter = np.vstack((lp, accel))
        n_norm = float(np.linalg.norm(sosfilt(normal_filter, impulse)))
        normal_tex = sosfilt(normal_filter, noise) / max(n_norm, 1.0e-15)
        normal_pressure = normal_tex*drive
        if obs.bowl_curvature_m and len(bank.frequency_hz):
            # The wall follows normal force below its first resonance too.
            # Only the portion inside the modal bandwidth drives a free ring.
            overlap = plan.cutoff_hz/np.hypot(plan.cutoff_hz, np.min(bank.frequency_hz))
            ring = traction_modes(bank, np.zeros(n), noise*drive, plan.cutoff_hz, SR)
            normal_pressure = math.sqrt(1-overlap**2)*normal_pressure + overlap*ring
        pressure = (np.sqrt(1-normal_share)*slide
                    + np.sqrt(normal_share)*plan.normal_pressure_per_sqrt_w*normal_pressure)
        return self._budget_pressure(pressure, power*(PrincipledLayer2.AIR_IMPEDANCE/(2*math.pi)))

    def _render_principled_rigid_contact(self, obs: CausalSceneObservation):
        if any(e.v_impact_m_s is None for e in obs.events):
            obs = replace(obs,events=[replace(e) for e in obs.events])
            resolve_strike_kinematics(obs)
        a, b, table = self._contact_geometry(obs)
        source, _ = contact_pair_names(obs.scene_bodies)
        if a.is_static and obs.scene_bodies.get(source,{}).get("kinematic"):
            # The actuator prescribes rigid motion. Its elastic modes still have inertia.
            a = replace(a,is_static=False)
        guided = obs.mechanism_kind == "planar_guided_slide"
        # Bind guided slide receiver to b (not an unrelated backing table).
        surface = (b if guided or b.shape == "thin_bowl_shell" or a.support_boundary == "nested_in_vessel" or obs.is_rolling_cascade else table) or b
        if (obs.separate_slide_surface or
                (obs.primary_shape and a.shape == b.shape == "solid_block" and table is None and obs.slide_surface_material)
                or (obs.primary_shape and obs.slide_surface_material
                                         and obs.slide_surface_material != surface.material and not obs.is_rolling_cascade)):
            surface_mat = resolve_si_material(obs.slide_surface_material)
            dims = obs.slide_dims_m or obs.table_dims_m or (obs.support_length_m, .65*obs.support_length_m, .035*obs.support_length_m)
            thick_platform = obs.separate_slide_surface and a.shape == "solid_block" and dims[2] >= min(dims[:2])/4
            surface = BodyGeometrySpec(surface_mat.name, "solid_block" if thick_platform else "flat_table",
                                       surface_mat.density_kg_m3*math.prod(dims), dims, material_prior=surface_mat)
        if obs.scene_bodies and (obs.separate_slide_surface or obs.mechanism_kind in {"curved_track_roll","solid_sphere_roll_collide"}):
            support = obs.scene_bodies.get("support",{})
            dims = support.get("dims_m")
            floor = support.get("floor_dims_m")
            mesh_panel = (surface.shape == "flat_plate" and support.get("kinematic") and
                          "Mesh" in support.get("primitives", ()) and support.get("mass_kg"))
            if dims and surface.shape != "thin_bowl_shell" and obs.primary_geometry_basis!="physical_spec" and (floor or mesh_panel or dims[2] > 0.25 * min(dims[:2])):
                # A formed mesh panel's enclosing box includes air. Its measured
                # areal mass gives the equivalent flat gauge when no floor is tagged.
                mat = surface.material_prior if surface.material_prior is not None else resolve_si_material(surface.material)
                mass = support.get("mass_kg") or mat.density_kg_m3*math.prod(dims)
                gauge = min(dims[2], mass / (mat.density_kg_m3 * dims[0] * dims[1]))
                plate = floor or (dims[0], dims[1], gauge)
                surface = BodyGeometrySpec(mat.name, "flat_table", mass, plate, plate[2], "table_resting", material_prior=mat)
        mat_a = a.material_prior if a.material_prior is not None else resolve_si_material(a.material)
        mat_b = b.material_prior if b.material_prior is not None else resolve_si_material(b.material)
        events = []
        rail_events = []
        landing_events = []
        rail = obs.scene_bodies.get("guide_left", {}) or obs.scene_bodies.get("guide_right", {})
        for ev in obs.events:
            if 0 <= ev.time_s < min(obs.duration_s, obs.n_samples/SR) and ev.energy_j > 0:
                # Older observations expose radius without azimuth.
                dx = ev.rel_dx_m if ev.rel_dx_m or ev.rel_dy_m else ev.rel_r_xy_m
                dy = ev.rel_dy_m
                if a.support_boundary == "nested_in_vessel":
                    # Tracked centre offsets locate the cup lip on the bowl.
                    offset = math.hypot(dx, dy)
                    radius = min(b.radius_m, offset+a.radius_m)
                    dx, dy = (dx*radius/offset, dy*radius/offset) if offset else (radius, 0.)
                i = math.ceil(ev.time_s*SR)-1
                on_support = i >= 0 and (
                    (len(obs.load_n_48k) == obs.n_samples and obs.load_n_48k[i] > 0)
                    or (len(obs.power_w_48k) == obs.n_samples and obs.power_w_48k[i] > 0))
                dest = rail_events if ev.event_role=="rail_clank" and rail.get("dims_m") else events
                if ev.event_role == "landing" and obs.mechanism_kind == "curved_track_roll" and table is not None:
                    dest = landing_events
                dest.append(ImpactEvent(ev.time_s, ev.v_impact_m_s or 0., (dx, dy, ev.rel_dz_m),
                                          ev.energy_j, a_on_support=on_support and (table is not None) and (b != table),
                                          contact_kd=ev.contact_kd, measured_load=ev.measured_load, load_intervals=ev.load_intervals))
        bases = (obs.primary_geometry_basis, obs.secondary_geometry_basis)
        authored = {"physical_spec","config","usda","usd","archived_usda","collider_floor"}
        resolved = bool(obs.primary_shape and obs.secondary_shape and
                        (obs.scene_bodies or all(basis in authored for basis in bases) or
                         ("physical_spec" in bases and obs.reduced_contact_radius_m is not None)))
        plan = PrincipledLayer2.compile_two_body_impact_plan(mat_a, mat_b, a, b, events,
                                                            table, obs.contact_kd, pair_contact_radius_m=obs.reduced_contact_radius_m,
                                                            pair_damping_scale=obs.source_damping_scale,
                                                            resolved_geometry=resolved)
        n = obs.n_samples
        audio = np.zeros(n)
        seed = zlib.crc32(repr((a, surface)).encode())
        if obs.joint_submode == "tape_measure" and plan.contacts:
            plan = replace(plan, body_a=self._captive_bank(plan.body_a),
                           body_b=self._captive_bank(plan.body_b))
        if obs.slide_submode == "ridged_scrape" and plan.contacts:
            # Sliding maintains a dissipative constraint across each tooth.
            # Plate point impedance loads both free banks during this contact.
            h = b.wall_thickness_m or min(b.dims_m)
            load = 8*h*h*math.sqrt(mat_b.density_kg_m3*mat_b.youngs_pa/(12*(1-mat_b.poisson**2)))
            def loaded(bank):
                rt_new = math.log(1000)/(math.log(1000)/bank.rt60_s + load/(2*bank.mass_kg))
                eta_new = np.log(1000.0)/(math.pi*bank.frequency_hz*rt_new) if len(bank.frequency_hz) else bank.loss_eta
                return replace(bank, rt60_s=rt_new, loss_eta=eta_new)
            plan = replace(plan, body_a=loaded(plan.body_a), body_b=loaded(plan.body_b))
        if plan.contacts:
            decay = self._seating_decay(obs, plan.contacts, a, b)
            audio, _, _, pulses, derivatives = self._principled_native(plan, n, decay)
            self._radiate_contacts(audio, plan, pulses, derivatives, seed)
        if landing_events:
            tabletop = table.material_prior or resolve_si_material(table.material)
            landing_plan = PrincipledLayer2.compile_two_body_impact_plan(mat_a, tabletop, a, table, landing_events)
            landing_audio, _, _, pulses, derivatives = self._principled_native(landing_plan, n, np.ones(n))
            self._radiate_contacts(landing_audio, landing_plan, pulses, derivatives, seed)
            audio += landing_audio
        rolling = obs.mechanism_kind in {"solid_sphere_roll_collide", "curved_track_roll", "heavy_disc_precession"} or obs.is_rolling_cascade
        # Resolve moving body and friction coefficient BEFORE converting work/speed.
        moving = b if obs.slide_body_is_secondary else a
        slide_mu = obs.contact_mu if obs.slide_mu_override is None else obs.slide_mu_override
        split = n
        if obs.separate_slide_surface and not rolling:
            # Only a landing transfers the slider. A lateral collision with
            # another body leaves the original supporting surface in use.
            landing = min((e.time_s for e in obs.events if e.energy_j > 0 and
                           ("landing" in e.event_role or
                            (e.event_role == "primary" and b.shape in {"flat_plate", "porous_mat"}))),
                          default=obs.duration_s)
            split = min(n, max(0, math.ceil(landing*SR)))
        friction_mu = slide_mu if split == n else np.where(np.arange(n) < split, slide_mu, obs.contact_mu)
        raw_speed = obs.travel_speed_48k if rolling else obs.slip_speed_48k
        signed_speed = np.asarray(raw_speed, dtype=np.float64) if len(raw_speed) == n else None
        speed = np.abs(raw_speed)
        slip_48k = np.abs(obs.slip_speed_48k) if len(obs.slip_speed_48k) == n else np.zeros(n)
        power = np.maximum(obs.power_w_48k, 0.)
        measured_power = len(power) == n
        has_load = len(obs.load_n_48k) == n
        load_48k = np.maximum(obs.load_n_48k, 0.) if has_load else np.zeros(n)
        smooth_patch = self._smooth_contact_patch(obs)
        preload = obs.initial_contact_load_n
        edge_contact = bool(
            obs.scene_bodies and obs.primary_geometry_basis != "physical_spec"
            and (obs.slide_submode in {"spatula", "ridged_scrape"} or obs.mechanism_kind == "curved_track_roll")
        )
        slide_kd = (
            obs.contact_kd
            if (obs.contact_kd and (smooth_patch or obs.scene_bodies and obs.primary_geometry_basis != "physical_spec"))
            else None
        )
        roll_rad = (obs.primary_radius_m or obs.rolling_radius_m or moving.radius_m) if rolling else None
        roll_fric = (obs.rolling_friction_m if (obs.rolling_friction_m is not None and not obs.is_rolling_cascade) else None)
        slide = None
        is_seam_cross = bool(guided and obs.slide_submode == "seam_cross")
        seam_before = None
        seam_mu0 = obs.seam_panel_mu[0] if len(obs.seam_panel_mu) >= 1 else slide_mu
        seam_mu1 = obs.seam_panel_mu[1] if len(obs.seam_panel_mu) >= 2 else slide_mu
        mov_mat = moving.material_prior if (moving.material_prior is not None and moving.material_prior.name == moving.material) else resolve_si_material(moving.material)
        surf_mat = surface.material_prior if (surface.material_prior is not None and surface.material_prior.name == surface.material) else resolve_si_material(surface.material)
        # A prescribed support has infinite fixture inertia at the contact
        # port. Its local elastic modes can still radiate on a shaped ramp.
        fixture_mass = math.inf if obs.scene_bodies.get("support", {}).get("kinematic") else 0.
        def slider_stock():
            stock = material_name(obs.source_body_material) if smooth_patch and obs.source_body_material else None
            return resolve_si_material(stock) if stock else mov_mat

        if is_seam_cross:
            if len(obs.seam_fraction_48k) == n:
                seam_before = 1.-obs.seam_fraction_48k
            elif len(obs.seam_state_48k) == n:
                seam_before = obs.seam_state_48k == 0
            else:
                crossing = min((e.time_s for e in obs.events if e.event_role == "seam_tick"), default=obs.duration_s)
                seam_before = np.arange(n) < math.ceil(crossing * SR)
        rail_work = np.zeros(0)
        rail_loaded = guided and rail.get("dims_m") and len(obs.rail_load_n_48k)==n and len(speed)==n
        if rail_loaded:
            rail_name = "guide_left" if obs.scene_bodies.get("guide_left") else "guide_right"
            source_name, _ = contact_pair_names(obs.scene_bodies)
            params = contact_parameters(obs.contact_materials, (source_name, rail_name), obs.scene_bodies)
            rail_mu = params.get("contact_mu", slide_mu)
            rail_work = np.maximum(0., obs.rail_load_n_48k)*speed*rail_mu
        if guided and has_load and len(speed) == n:
            mu_t = (seam_before*seam_mu0 + (1.-seam_before)*seam_mu1
                    if seam_before is not None else slide_mu)
            floor_work = mu_t*load_48k*speed
            if measured_power:
                demand = floor_work + rail_work if rail_loaded else floor_work
                fraction = np.minimum(1., np.divide(power, demand, out=np.zeros(n), where=demand>0))
                if rail_loaded:
                    rail_work *= fraction
                floor_work *= fraction
            power = floor_work
        elif rolling and not measured_power and has_load and (len(speed) == n or len(obs.slip_speed_48k) == n):
            # Compute both normal rolling work and tangential slip work BEFORE testing positive power,
            # so pure slip at zero center travel is never silently dropped!
            slide = PrincipledLayer2.compile_two_body_slide_plan(
                mov_mat, surf_mat,
                moving, surface, slide_mu, support_table=table, rolling=True, guided=False, fixture_mass_kg=fixture_mass,
                contact_kd=slide_kd, smooth_patch=smooth_patch, edge_contact=edge_contact, preload_n=preload,
                slider_material=slider_stock(),
                rolling_friction_m=roll_fric, roll_radius_m=roll_rad,
            )
            trav = speed if len(speed) == n else np.zeros(n)
            normal_work_roll = trav * slide.roll_slope
            power = load_48k * (normal_work_roll + slide.mu * slip_48k)
            speed = np.where(trav > 0.0, trav, slip_48k)
        elif rolling and measured_power and len(obs.slip_speed_48k) == n:
            # Even with a measured power meter, pure-slip rolling at zero center travel drives asperities via slip!
            trav = speed if len(speed) == n else np.zeros(n)
            speed = np.where(trav > 0.0, trav, slip_48k)
        elif not measured_power and has_load and len(speed) == n:
            power = np.maximum(0., friction_mu * load_48k * speed)

        if len(power) == n and np.any(power > 0):
            if len(speed) != n:
                denom_load = np.where(load_48k > 0., load_48k, moving.mass_kg*9.81)
                speed = power / np.maximum(friction_mu * denom_load, 1.e-12)
            if slide is None:
                slide = PrincipledLayer2.compile_two_body_slide_plan(
                    mov_mat, surf_mat,
                    moving, surface, slide_mu, support_table=table, rolling=rolling, guided=guided, fixture_mass_kg=fixture_mass,
                    contact_kd=slide_kd, smooth_patch=smooth_patch, edge_contact=edge_contact, preload_n=preload,
                    slider_material=slider_stock(),
                    rolling_friction_m=roll_fric, roll_radius_m=roll_rad,
                )
            normal_share = None
            if rolling:
                load_eff = load_48k if has_load else np.full(n, moving.mass_kg * 9.81)
                trav_eff = np.abs(obs.travel_speed_48k) if len(obs.travel_speed_48k) == n else speed
                if measured_power:
                    traction_work = slide.rolling_work_fraction * slide.mu * load_eff * speed
                    normal_share = np.clip(1.0 - power / np.maximum(traction_work, 1.e-12), 0.0, 1.0)
                    # Build rolling arc over one radius; reset cleanly at any observed stop or contact loss!
                    travel_arc = np.cumsum(trav_eff / SR)
                    stopped = (trav_eff <= 1.0e-6) | (load_eff <= 0.0) | (power <= 0.0)
                    origin = np.maximum.accumulate(np.where(~stopped, 0.0, travel_arc))
                    normal_share *= -np.expm1(-(travel_arc - origin) / max(slide.roll_radius_m, 1.0e-9))
                    if roll_fric and obs.scene_bodies:
                        # Measured total power already includes rolling resistance torque work F_n * v * b / R.
                        torque_work = load_eff * trav_eff * roll_fric / max(slide.roll_radius_m, 1.0e-9)
                        torque_frac = np.clip(torque_work / np.maximum(power, 1.0e-15), 0.0, 1.0)
                        normal_share = np.maximum(normal_share, torque_frac)
                if not measured_power or (surface.shape in {"flat_plate", "flat_table"} and not fixture_mass
                                          and surface.support_boundary == "table_resting" and not surface.is_static
                                          and has_load and len(obs.slip_speed_48k) == n):
                    # With both kinematic ports on a mobile panel, split its
                    # metered work using relative rolling and material slip.
                    normal_work = trav_eff * slide.roll_slope
                    normal_share = normal_work / np.maximum(normal_work + slide.mu * slip_48k, 1.e-12)
            apply_pw_share = bool(
                obs.scene_bodies and obs.contact_kd
                and (guided or (rolling and not obs.is_rolling_cascade and obs.primary_geometry_basis != "physical_spec"))
            )
            if is_seam_cross and seam_before is not None:
                # Dual-panel seam: honor per-panel materials/mu/kd and apply plate_work_share symmetrically to BOTH panels!
                before = seam_before
                def unload_patch(field, overlap, panel_plan):
                    # The moving contact port loses coupling to a panel after
                    # the last asperity leaves it. Release its residual traction
                    # at the same contact bandwidth used during loading.
                    samples = np.arange(n)
                    last_touch = np.maximum.accumulate(np.where(overlap > 0., samples, 0))
                    corner = panel_plan.release_corner_hz or panel_plan.cutoff_hz
                    return field*np.exp((-2*math.pi*corner/SR)*(samples-last_touch))

                parts = obs.scene_bodies.get("support", {}).get("bound_parts", ())
                def panel_geometry(mat):
                    dims = next((part["dims_m"] for part in parts
                                 if material_name(part.get("material")) == mat.name), surface.dims_m)
                    return replace(surface, shape="flat_plate", dims_m=dims, wall_thickness_m=dims[2],
                                   material=mat.name, mass_kg=mat.density_kg_m3*math.prod(dims), material_prior=mat)
                m0_name = obs.seam_panel_materials[0] if len(obs.seam_panel_materials) >= 1 else mat_a.name
                m0 = resolve_si_material(m0_name)
                kd0 = obs.seam_panel_kd[0] if len(obs.seam_panel_kd) >= 1 else slide_kd
                panel0 = panel_geometry(m0)
                panel0_plan = PrincipledLayer2.compile_two_body_slide_plan(
                    mov_mat, m0, moving, panel0, seam_mu0,
                    support_table=table, rolling=False, guided=True,
                    contact_kd=kd0, smooth_patch=smooth_patch, edge_contact=edge_contact, preload_n=preload,
                    slider_material=slider_stock(),
                )
                fraction0 = (np.divide(before*seam_mu0, mu_t, out=np.zeros(n), where=mu_t>0)
                             if has_load else before)
                p0_work = power*fraction0*(panel0_plan.plate_work_share if apply_pw_share else 1.)
                if np.any(p0_work > 0.0):
                    friction = self._principled_slide(obs, panel0_plan, speed, p0_work, seed, signed_speed=signed_speed)
                    audio += unload_patch(friction, before, panel0_plan)
                if len(obs.seam_panel_materials) >= 2:
                    m1 = resolve_si_material(obs.seam_panel_materials[1])
                    kd1 = obs.seam_panel_kd[1] if len(obs.seam_panel_kd) >= 2 else slide_kd
                    panel1 = panel_geometry(m1)
                    slide = PrincipledLayer2.compile_two_body_slide_plan(
                        mov_mat, m1, moving, panel1, seam_mu1,
                        support_table=table, rolling=False, guided=True,
                        contact_kd=kd1, smooth_patch=smooth_patch, edge_contact=edge_contact, preload_n=preload,
                        slider_material=slider_stock(),
                    )
                power = power*(1.-fraction0)
            if split < n:
                lower = PrincipledLayer2.compile_two_body_slide_plan(
                    mov_mat, mat_b, moving, b, obs.contact_mu, support_table=table,
                    rolling=rolling, guided=guided, contact_kd=obs.contact_kd)
                upper_drive = np.arange(n) < split
                surfaces = ((slide, power*upper_drive), (lower, power*(~upper_drive)))
            else:
                surfaces = ((slide, power),)
            for surface_plan, work in surfaces:
                if apply_pw_share:
                    work = work * surface_plan.plate_work_share
                if np.any(work > 0.):
                    friction = self._principled_slide(obs, surface_plan, speed, work, seed, normal_share,
                                                      signed_speed=signed_speed)
                    if is_seam_cross:
                        friction = unload_patch(friction, 1.-seam_before, surface_plan)
                    audio += np.where(work > 0., friction, 0.) if rolling else friction
        if guided and rail.get("dims_m") and (rail_loaded or rail_events):
            mat = resolve_si_material(material_name(rail.get("material")) or "steel")
            dims = tuple(sorted(rail["dims_m"], reverse=True))
            geom = BodyGeometrySpec(mat.name, "flat_plate", mat.density_kg_m3*math.prod(dims), dims)
            if rail_events:
                strikes = PrincipledLayer2.compile_two_body_impact_plan(mov_mat, mat, moving, geom, rail_events)
                rail_audio, _, _, pulses, derivatives = self._principled_native(strikes, n, np.ones(n))
                self._radiate_contacts(rail_audio, strikes, pulses, derivatives, seed)
                audio += rail_audio
            if rail_loaded and np.any(rail_work):
                rp = PrincipledLayer2.compile_two_body_slide_plan(mov_mat, mat, moving, geom, rail_mu,
                    contact_kd=params.get("contact_kd"), guided=True, smooth_patch=True, preload_n=preload,
                    slider_material=slider_stock())
                audio += self._principled_slide(replace(obs, load_n_48k=obs.rail_load_n_48k), rp, speed,
                    rail_work*rp.plate_work_share, seed, signed_speed=signed_speed)
        if guided and measured_power:
            credit = self._contact_credit(obs)
            audio = self._budget_pressure(audio, credit)
        meta = {"mechanism": obs.mechanism_kind, "primary_material": obs.primary_material,
                "secondary_material": obs.secondary_material, "slide_surface_material": surface.material,
                "events_count": len(plan.contacts)+len(rail_events)+len(landing_events), "resolved_geometry": resolved,
                "resolved_contact": plan.resolved_contact, "modes_hz_top5": plan.body_b.frequency_hz[:5].tolist(),
                "contact_kd": obs.contact_kd, "tau_c_s": [c.law.tau_c_s for c in plan.contacts]}
        if guided:
            meta["mechanism"] = f"planar_slide_{obs.slide_submode}"
        if "air_column" in plan.body_b.labels:
            column = plan.body_b.labels.index("air_column")
            meta["strike_zones"] = ["inner_floor" if g > 0 else "rim"
                                    for g in plan.body_b.per_event_pickup_gains[:, column]]
        return (GLOBAL_MIC_GAIN*audio).astype(np.float32), meta

    @staticmethod
    def _contact_credit(obs):
        watts = np.maximum(obs.power_w_48k, 0.)
        for event in obs.events:
            at = round(event.time_s*SR)
            if 0 <= at < len(watts):
                watts[at] += SR*event.energy_j
        return watts*(PrincipledLayer2.AIR_IMPEDANCE/(2*math.pi))

    @staticmethod
    def _mount_pressure(velocity, obs, radius):
        if obs.support_dims_m is None and obs.specimen_dims_m is None:
            # A span-only observation specifies the legacy extended-leaf
            # approximation: refer the contact velocity to the RMS leaf speed.
            return (GLOBAL_MIC_GAIN*PrincipledLayer2.AIR_IMPEDANCE*velocity*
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
        tau = area/(2*math.pi*PrincipledLayer2.C_AIR)
        pole = 2*SR*tau
        pressure = lfilter([pole/(1+pole),-pole/(1+pole)],[1.,(1-pole)/(1+pole)],velocity)
        return GLOBAL_MIC_GAIN*PrincipledLayer2.AIR_IMPEDANCE*pressure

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
                bank = PrincipledLayer2.compile_body_resonator(stock, shell)
            else:
                bank = PrincipledLayer2.cantilever_bank(stock, dims, length, obs.mass_kg, None)
            lead = obs.thread_pitch_m/(2*math.pi*radius)
        else:
            # The inserted blade bends about its thin axis. The bounding box
            # includes its bow; the loaded blade is at most one bore wide.
            width = min(width, 2*radius)
            gauge = min(depth, obs.mass_kg/(stock.density_kg_m3*length*width))
            bank = PrincipledLayer2.cantilever_bank(stock, (length,width,gauge),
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
            air = PrincipledLayer2.AIR_IMPEDANCE
            corner = min(PrincipledLayer2.C_AIR/(2*math.pi*radius), SR/5)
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
            rim = self._captive_bank(PrincipledLayer2.compile_body_resonator(journal, collar))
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
            mounted = self._captive_bank(PrincipledLayer2.compile_body_resonator(housing, fixture))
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
        low = min(PrincipledLayer2.C_AIR/(2*math.pi*length), SR/8)
        high = min(PrincipledLayer2.C_AIR/(2*math.pi*radius), SR/3)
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
        summit_work = (8./15 * PrincipledLayer2.reduced_modulus(journal, wall)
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
            local_share*efficiency*SR*PrincipledLayer2.AIR_IMPEDANCE/(2*math.pi))
        credit = self._contact_credit(replace(obs, power_w_48k=work))
        y = self._budget_pressure(y, GLOBAL_MIC_GAIN**2*credit)
        return (.84*np.tanh(y/.84)).astype(np.float32), {"mechanism":"joint_"+obs.joint_submode,
                "events_count":len(obs.events), "modes_hz":modes.tolist()}

    def _render_joint_lugre_and_seal(self, obs: CausalSceneObservation) -> tuple[np.ndarray, dict[str, Any]]:
        n = obs.n_samples
        sub = obs.joint_submode
        if sub in {"wood_drawer", "tape_measure"}:
            tool = "strip" if sub == "tape_measure" else "planar"
            guide = replace(obs, mechanism_kind="planar_guided_slide", slide_submode=tool)
            if sub=="wood_drawer" and obs.specimen_dims_m and len(obs.slip_speed_48k)==n and len(obs.load_n_48k)==n:
                moving = resolve_si_material(obs.primary_material)
                power = obs.contact_mu*obs.load_n_48k*np.abs(obs.slip_speed_48k)
                panel_fraction = obs.contact_mu**2/(1+obs.contact_mu**2)
                if len(obs.power_w_48k)==n:
                    power = np.minimum(power, np.maximum(obs.power_w_48k, 0.))
                rail_work = (1-panel_fraction)*power
                guide = replace(guide, power_w_48k=rail_work)
                signal, meta = self._render_principled_rigid_contact(guide)
                power *= panel_fraction
                combined = signal.astype(np.float64) + GLOBAL_MIC_GAIN*joint_panel_pressure(
                    obs, moving, resolve_si_material(obs.secondary_material), power, SR
                )
                if len(obs.power_w_48k)==n:
                    combined = self._budget_pressure(combined, GLOBAL_MIC_GAIN**2*self._contact_credit(obs))
                signal = (0.95 * np.tanh(combined / 0.95)).astype(np.float32)
            else:
                signal, meta = self._render_principled_rigid_contact(guide)
            meta["mechanism"] = "joint_" + sub
            return np.asarray(signal, dtype=np.float32), meta
        moving = resolve_si_material(obs.primary_material)
        wall = resolve_si_material(obs.secondary_material)
        if sub in {"screw_thread", "mortise_lock"} and len(obs.load_n_48k) == len(obs.slip_speed_48k) == n:
            return self._render_captive_slide(obs, moving, wall)
        y = np.zeros(n)
        name, _ = contact_pair_names(obs.scene_bodies)
        mechanism = obs.scene_bodies.get(name,{})
        if sub == "cantilever_pluck":
            dimensions = obs.beam_dims_m or mechanism.get("beam_dims_m")
            if dimensions:
                length,width,gauge = sorted(dimensions,reverse=True)
                stiffness = mechanism.get("beam_stiffness_n_m")
                if not obs.beam_dims_m and stiffness:
                    length = min(length,(moving.youngs_pa*width*gauge**3/(4*stiffness))**(1/3))
                    dimensions = (length,width,gauge)
                blade_mass = moving.density_kg_m3*length*width*gauge
                # Root compliance transmits shear into the clamp. Convert either force-drive
                # damping (N*s/m) or acceleration-drive damping (s^-1 * blade_mass) cleanly.
                damping = obs.beam_damping_ns_m
                if damping is None:
                    damping = mechanism.get("beam_damping_ns_m")
                if damping is None:
                    accel_damp = mechanism.get("beam_damping_accel_s_inv")
                    damping = float(accel_damp) * blade_mass if accel_damp is not None else 0.0
                beam = PrincipledLayer2.cantilever_bank(moving,dimensions,length,blade_mass,damping)
                y = self._pluck_pressure(obs,beam,moving,length,width,gauge)
                return (.95*np.tanh(GLOBAL_MIC_GAIN*y/.95)).astype(np.float32), {
                    "mechanism":sub,"modes_hz":beam.frequency_hz.tolist(),"free_span_m":length}
            beam = PrincipledLayer2.cantilever_bank(moving,None,obs.support_length_m,obs.mass_kg,obs.contact_kd)
            tip = self._render_modal_impacts(beam,obs.events,n,obs.mass_kg,moving,wall)
            return (.95*np.tanh(.5*tip/.95)).astype(np.float32), {"mechanism":sub,"modes_hz":beam.frequency_hz.tolist()}
        bank = self._fixture_bank(obs, wall)
        if obs.specimen_dims_m:
            dims = obs.specimen_dims_m
            moving = resolve_si_material(material_name(obs.source_body_material) or moving.name)
            if sub == "ratchet_pawl":
                def plate(envelope, mass):
                    length, width, depth = sorted(envelope, reverse=True)
                    gauge = min(depth, mass/(moving.density_kg_m3*length*width))
                    body = BodyGeometrySpec(moving.name, "flat_plate", mass, (length, width, gauge), gauge)
                    modes = PrincipledLayer2.compile_body_resonator(moving, body)
                    # Unresolved tooth position: RMS of sin(m*pi*x/L) sin(n*pi*y/W)
                    # over the plate. Average the normal force across the pawl face.
                    face = sorted(obs.spring_face_dims_m or (0., 0.))[:2]
                    pickup = [.5*np.sinc(m*face[0]/(2*length))*np.sinc(n*face[1]/(2*width))
                              for m, n, _ in PrincipledLayer2._table_modes(moving, body)]
                    return replace(modes, per_event_pickup_gains=np.asarray([pickup]))

                base_mass = float((mechanism.get("rigid_body_masses_kg") or {}).get("base") or obs.mass_kg)
                source = plate(dims, base_mass)
                bank = self._captive_bank(bank)
                travel = (mechanism.get("joint_links") or {}).get("travel") or {}
                if travel.get("dims_m") and travel.get("mass_kg"):
                    # The rail and fixture react together against the carriage.
                    rail = self._captive_bank(source)
                    bank = PrincipledLayer2.ModalBank(
                        np.r_[rail.frequency_hz, bank.frequency_hz], np.r_[rail.rt60_s, bank.rt60_s],
                        np.r_[rail.mass_kg, bank.mass_kg], np.r_[rail.gain_rad, bank.gain_rad],
                        np.column_stack((rail.per_event_pickup_gains, bank.per_event_pickup_gains)),
                        rail.labels + bank.labels, np.r_[rail.loss_eta, bank.loss_eta])
                    source = plate(travel["dims_m"], travel["mass_kg"])
                source = self._captive_bank(source, obs.spring_damping_ns_m or 0., obs.spring_stiffness_n_m or 0.)
            else:
                shape = "flat_plate" if obs.primary_shape == "flat_plate" else "solid_block"
                body = BodyGeometrySpec(moving.name, shape, obs.mass_kg, dims)
                source = PrincipledLayer2.compile_body_resonator(moving, body)
            # Both contact ports receive the same impulse. Their opposite
            # tractions drive their respective modal masses and radiation.
            bank = PrincipledLayer2.ModalBank(np.r_[source.frequency_hz,bank.frequency_hz],
                    np.r_[source.rt60_s,bank.rt60_s],np.r_[source.mass_kg,bank.mass_kg],
                    np.r_[source.gain_rad,bank.gain_rad],
                    np.column_stack((-source.per_event_pickup_gains,bank.per_event_pickup_gains)),
                    source.labels+bank.labels,np.r_[source.loss_eta,bank.loss_eta])
        captive = sub in {"spring_latch", "interference_plug", "ratchet_pawl", "cork_bottle"}
        if sub == "ratchet_pawl" and not obs.specimen_dims_m:
            bank = self._captive_bank(bank, obs.spring_damping_ns_m or 0., obs.spring_stiffness_n_m or 0.)
        elif sub in {"spring_latch", "interference_plug", "cork_bottle", "screw_thread", "mortise_lock"}:
            bank = self._captive_bank(bank, obs.spring_damping_ns_m or 0.)
        metered_joint = sub in {"hinge","screw_thread","mortise_lock"} and len(obs.power_w_48k)==n
        if metered_joint:
            work = np.maximum(obs.power_w_48k, 0.)
            if sub == "hinge" and len(obs.load_n_48k)==len(obs.slip_speed_48k)==n:
                work = np.minimum(work, obs.contact_mu*obs.load_n_48k*abs(obs.slip_speed_48k))
        elif len(obs.load_n_48k)==len(obs.slip_speed_48k)==n:
            work = obs.contact_mu*obs.load_n_48k*abs(obs.slip_speed_48k)
        if captive and len(obs.power_w_48k) == n and len(obs.load_n_48k) == len(obs.slip_speed_48k) == n:
            work = np.minimum(work, obs.power_w_48k)
        if sub == "spring_latch":
            if len(obs.travel_speed_48k) == n and obs.spring_face_dims_m:
                # Changing displaced volume drives a compact baffled piston.
                # The dashpot limits acceleration on its mechanical m/c time.
                area = math.prod(sorted(obs.spring_face_dims_m)[:2])
                mass = obs.spring_moving_mass_kg or obs.mass_kg
                stiffness = obs.spring_stiffness_n_m or 0.
                resistance = math.sqrt(mass*stiffness) + (obs.spring_damping_ns_m or 0.)
                pole = math.exp(-resistance/(mass*SR))
                accel = lfilter([(1-pole)*SR, -(1-pole)*SR], [1., -pole], obs.travel_speed_48k)
                y += GLOBAL_MIC_GAIN*PrincipledLayer2.RHO_AIR*area*accel/(2*math.pi)
            if len(obs.angular_speed_48k) == n and np.any(obs.angular_speed_48k):
                # Rotation gives actual tangential travel at the lid bearing.
                radius = bearing_radius(mechanism, obs.mass_kg, moving)
                bearing = replace(obs, slip_speed_48k=radius*obs.angular_speed_48k)
                y += GLOBAL_MIC_GAIN*compliant_rubbing(bearing, moving, obs.power_w_48k, SR, obs.seed)
        elif len(obs.load_n_48k)==len(obs.slip_speed_48k)==n and (metered_joint or np.any(obs.load_n_48k*obs.slip_speed_48k)):
            # Roughness changes the bristle preload as the bearing traverses
            # the measured geometry. SDT supplies velocity at the moving port.
            mech_default = {"hinge":"lubricated_hinge_bearing", "cork_bottle":"cork"}.get(sub,"copper_spring")
            if sub == "ratchet_pawl" and obs.primary_material and obs.primary_material != "wood_medium":
                key = obs.primary_material
            else:
                key = mech_default
            journal = resolve_si_material(key)
            radius = obs.joint_radius_m if obs.joint_radius_m is not None else (bearing_radius(mechanism,obs.mass_kg,journal) if sub=="hinge" else obs.char_length_m/2)
            if radius <= 0 or not math.isfinite(radius):
                raise ValueError("Invalid joint radius")
            spacing = math.sqrt(radius*journal.surface_roughness_m)
            width = min((obs.specimen_dims_m or (radius,))[:2])
            rough = patch_excitation(obs.slip_speed_48k,spacing,width,SR,obs.seed)
            if sub == "cork_bottle":
                # The net neck preload averages independent cells around
                # the seal circumference. Their forces add in variance.
                rough /= math.sqrt(max(1.,2*math.pi*obs.neck_radius_m/spacing))
            preload = obs.load_n_48k*np.maximum(0.,1+math.sqrt(spacing/radius)*rough)
            if len(bank.frequency_hz):
                # Cap modes passed to SDT LuGre at its native 128-mode ceiling using strongest modes.
                if len(bank.frequency_hz) > 128:
                    idx128 = np.argsort(np.abs(bank.per_event_pickup_gains[0]) * bank.gain_rad)[::-1][:128]
                    idx128 = np.sort(idx128)
                    lg_f, lg_rt, lg_m, lg_g = (
                        bank.frequency_hz[idx128], bank.rt60_s[idx128],
                        bank.mass_kg[idx128], np.abs(bank.per_event_pickup_gains[0, idx128]),
                    )
                else:
                    lg_f, lg_rt, lg_m, lg_g = (
                        bank.frequency_hz, bank.rt60_s, bank.mass_kg, np.abs(bank.per_event_pickup_gains[0])
                    )
                if sub == "hinge" and obs.specimen_dims_m:
                    # LuGre uses journal displacement r*theta. Refer each
                    # rotational inertia I=M*L?/3 to that coordinate as I/r?.
                    # The tangential force then does exactly (F*r)*dtheta work.
                    gyration = max(obs.specimen_dims_m)/math.sqrt(3)
                    lg_m = lg_m*(gyration/radius)**2
                vel = self._call_lugre_c(freqs=lg_f, rt60s=lg_rt, masses=lg_m,
                                         gains=lg_g, mat_key=key,
                                         slip_48k=obs.slip_speed_48k, load_48k=preload,
                                         contact_mu=obs.contact_mu, seed=obs.seed)
                y += self._mount_pressure(vel,obs,radius)
                if obs.specimen_dims_m or obs.support_dims_m:
                    # Normal work on the opposing summit slopes is radiated
                    # locally even when the mounting panel scarcely moves.
                    normal = work*(journal.surface_roughness_m/spacing)**2
                    y += GLOBAL_MIC_GAIN*compliant_rubbing(obs,journal,normal,SR,obs.seed)
            else:
                # All elastic eigenfrequencies can lie above the audio band
                # for short stock. The moving contact still radiates locally.
                y += GLOBAL_MIC_GAIN*compliant_rubbing(obs,moving,work,SR,obs.seed)
        elif len(obs.power_w_48k)==n:
            y += GLOBAL_MIC_GAIN*compliant_rubbing(obs,moving,obs.power_w_48k,SR,obs.seed)
        # A compliant seal loads the neck through its pore frame. Its
        # separate release into the air column is modeled below.
        # Open pawl teeth and tape spools radiate through their direct contact
        # and modal paths rather than an enclosed sliding housing panel.
        if (not captive and sub != "tape_measure" and len(obs.slip_speed_48k) == n
                and (obs.specimen_dims_m or obs.support_dims_m)
                and (metered_joint or len(obs.load_n_48k)==n)):
            housing = resolve_si_material(material_name(obs.source_body_material) or moving.name)
            y += GLOBAL_MIC_GAIN*joint_panel_pressure(obs,housing,wall,work,SR)
        if metered_joint:
            # Reserve the discrete-event credit for the impact renderer.
            y = self._budget_pressure(y, GLOBAL_MIC_GAIN**2*work*(PrincipledLayer2.AIR_IMPEDANCE/(2*math.pi)))
        events = obs.events
        if sub == "cork_bottle":
            # Released air drives both the neck slug and the finite cavity.
            # Partition by the two acoustic compliances at the seal.
            area = math.pi*obs.neck_radius_m**2
            neck = obs.neck_length_m+1.7*obs.neck_radius_m
            volume = obs.cavity_volume_m3
            f = PrincipledLayer2.C_AIR/(2*math.pi)*math.sqrt(area/(neck*volume))
            ka = 2*math.pi*f*obs.neck_radius_m/PrincipledLayer2.C_AIR
            air_share = area*neck/(volume+area*neck)
            events = []
            clip_end = min(obs.duration_s, n / float(SR))
            for event in obs.events:
                if event.event_role != "cork_pop":
                    events.append(event)
                    continue
                events.append(replace(event,energy_j=event.energy_j*(1-air_share)))
                if not (0.0 <= event.time_s < clip_end) or event.energy_j <= 0.0:
                    continue
                at = min(n - 1, int(round(SR*event.time_s)))
                if 0 <= at < n:
                    t = np.arange(n-at)/SR
                    energy = event.energy_j*air_share
                    rho = PrincipledLayer2.RHO_AIR
                    sound = PrincipledLayer2.C_AIR
                    jet_speed = math.sqrt(2*energy/(rho*area*neck))
                    radiation = ka**2/2
                    viscothermal = math.sqrt(1.5e-5/(math.pi*f))/obs.neck_radius_m
                    flow_loss = jet_speed/sound
                    loss = math.pi*f*(radiation+viscothermal+flow_loss)
                    pulse = np.exp(-loss*t)*np.sin(2*math.pi*f*t)
                    norm = (2*math.pi*f)**2/(4*loss*(loss**2+(2*math.pi*f)**2))
                    # Plane-wave energy transmission at the abrupt area change
                    # between the cavity and its neck, Z_volume = rho*c/area.
                    cavity_area = volume/obs.vessel_height_m
                    ratio = area/cavity_area
                    wave_share = 4*ratio/(1+ratio)**2
                    ring_share = (1-wave_share)*radiation/(radiation+viscothermal+flow_loss)
                    gain = GLOBAL_MIC_GAIN*obs.seal_pressure_scale*math.sqrt(
                        energy*PrincipledLayer2.AIR_IMPEDANCE/(4*math.pi))
                    y[at:] += gain*math.sqrt(ring_share/norm)*pulse
                    # The initial compression and its reflection are separated
                    # by the acoustic round trip along the open neck.
                    width = max(3,round(SR*2*neck/sound))
                    front = np.sin(2*math.pi*(np.arange(width)+.5)/width)
                    front *= math.sqrt(wave_share*SR)/np.linalg.norm(front)
                    size = min(width,n-at)
                    y[at:at+size] += gain*front[:size]
        spring = mechanism.get("spring_dims_m")
        mass = obs.mass_kg
        if sub == "ratchet_pawl" and obs.spring_moving_mass_kg:
            mass = obs.spring_moving_mass_kg
        elif spring:
            # Only the local portion of the actuator travels with the spring.
            mass = min(mass, moving.density_kg_m3*math.prod(spring))
        if sub == "mortise_lock" and obs.specimen_dims_m and events:
            # At a seated stop the opposite impulse excites the housing. The
            # reduced-mass transfer bounds the share of the released work.
            length,width,_ = sorted(obs.specimen_dims_m,reverse=True)
            gauge = min(min(obs.specimen_dims_m),obs.mass_kg/(moving.density_kg_m3*length*width))
            flex = gauge*moving.wave_speed_m_s/math.sqrt(12*(1-moving.poisson**2))
            f = math.pi*flex*(length**-2+width**-2)/2
            f = min(f,SR/8)
            panel_mass = moving.density_kg_m3*length*width*gauge/4
            transfer = 4*mass*panel_mass/(mass+panel_mass)**2
            efficiency = panel_radiation(moving,(length,width,gauge),obs.mass_kg,f)
            impulse_j = np.zeros(n)
            clip_end = min(obs.duration_s, n / float(SR))
            for ev in events:
                if not (0.0 <= ev.time_s < clip_end) or ev.energy_j <= 0.0:
                    continue
                at = min(n - 1, int(round(ev.time_s * SR)))
                impulse_j[at] += float(ev.energy_j) * transfer
            impulse = np.sqrt(SR * impulse_j)
            y += GLOBAL_MIC_GAIN*math.sqrt(PrincipledLayer2.AIR_IMPEDANCE*efficiency/(2*math.pi))*band_filter(
                impulse,(max(20.,f/2),max(80.,2*f)),SR)
            events = [replace(ev,energy_j=ev.energy_j*(1-transfer)) for ev in events]
        if sub == "spring_latch" and "item" in obs.scene_bodies:
            item = obs.scene_bodies["item"]
            seats = [e for e in events if e.event_role == "item_seat"]
            if seats:
                events = [e for e in events if e.event_role != "item_seat"]
                item_material = resolve_si_material(material_name(item.get("material")) or wall.name)
                y += self._render_modal_impacts(bank, seats, n, item["mass_kg"], item_material, wall)
        if sub in {"spring_latch", "interference_plug"} and obs.specimen_dims_m and events:
            # Each body has a finite mobility at the seat. The opposite
            # impulse transfers the reduced-mass share into the housing.
            mass = obs.spring_moving_mass_kg or mass
            face = obs.support_dims_m if sub == "interference_plug" else obs.specimen_dims_m
            housing_mass = obs.target_mass_kg if sub == "interference_plug" else obs.mass_kg
            housing_mass = housing_mass or mass
            panel_mass = housing_mass/4
            transfer = 4*mass*panel_mass/(mass+panel_mass)**2
            # A moving piston in a baffle radiates rho*A*acceleration/(2*pi*r).
            # Average the retarded wave across the face and subtract its actual
            # acoustic work before distributing the residual to flexural modes.
            residual = []
            for event in events:
                at = round(SR*event.time_s)
                if not (obs.spring_face_dims_m and 0 <= at < n and event.energy_j > 0):
                    residual.append(event)
                    continue
                sides = sorted(obs.spring_face_dims_m)
                area = sides[0]*sides[1]
                count = max(2, math.ceil(SR*(event.tau_c_s or 0.)))
                front = np.sin(math.pi*(np.arange(count)+.5)/count)
                transit = max(1, math.ceil(2*SR*math.sqrt(area/math.pi)/PrincipledLayer2.C_AIR))
                front = np.convolve(front, np.ones(transit))
                front *= SR/front.sum()
                delta_v = math.sqrt(2*event.energy_j/mass)
                front *= PrincipledLayer2.RHO_AIR*area*delta_v/(2*math.pi)
                radiated = (2*math.pi/PrincipledLayer2.AIR_IMPEDANCE)*np.dot(front, front)/SR
                if radiated > event.energy_j:
                    front *= math.sqrt(event.energy_j/radiated)
                size = min(len(front), n-at)
                y[at:at+size] += GLOBAL_MIC_GAIN*front[:size]
                residual.append(replace(event, energy_j=max(0., event.energy_j-radiated)))
            events = residual
            y += self._seated_face(events, n, face or obs.specimen_dims_m, housing_mass,
                                   wall, obs.spring_damping_ns_m or 0., transfer)
            if obs.spring_face_dims_m:
                y += self._seated_face(events, n, obs.spring_face_dims_m, mass, moving,
                                       obs.spring_damping_ns_m or 0., 1-transfer)
            events = [] if obs.spring_face_dims_m else [replace(e, energy_j=e.energy_j*(1-transfer)) for e in events]
        impacts = self._render_modal_impacts(bank,events,n,mass,moving,wall)
        if sub == "ratchet_pawl" and obs.specimen_dims_m:
            # Hertz strain energy divides in proportion to contact compliance.
            # Only the seat-side work excites the carriage and its supports.
            pawl = resolve_si_material(obs.primary_material)
            pawl_compliance = (1-pawl.poisson**2)/pawl.contact_modulus_pa
            seat_compliance = (1-moving.poisson**2)/moving.contact_modulus_pa
            seat_share = seat_compliance/(seat_compliance+pawl_compliance)
            y = limit_deformation_work(y+math.sqrt(seat_share)*impacts, obs, SR, GLOBAL_MIC_GAIN)
        else:
            y += impacts
        if sub in {"spring_latch", "interference_plug"} and len(obs.power_w_48k)==n:
            y = self._budget_pressure(y, GLOBAL_MIC_GAIN**2*self._contact_credit(obs))
            return y.astype(np.float32), {"mechanism":"joint_"+sub, "events_count":len(obs.events),
                                         "modes_hz":bank.frequency_hz.tolist()}
        if metered_joint:
            y = self._budget_pressure(y, GLOBAL_MIC_GAIN**2*self._contact_credit(obs))
        return (.84*np.tanh(y/.84)).astype(np.float32), {"mechanism":"joint_"+sub,
                "events_count":len(events),"modes_hz":bank.frequency_hz.tolist()}

    @staticmethod
    def _seated_face(events, n, dims, mass, material, dashpot, share):
        """Unit-impulse bending response with separate air and support losses."""
        length, width, depth = sorted(dims, reverse=True)
        gauge = min(depth, mass/(material.density_kg_m3*length*width))
        modal_mass = material.density_kg_m3*length*width*gauge/4
        flex = gauge*material.wave_speed_m_s/math.sqrt(12*(1-material.poisson**2))
        hz = math.pi*flex*(length**-2+width**-2)/2
        out = np.zeros(n)
        if hz >= SR/2 or share <= 0:
            return out
        area = length*width/4
        ka2 = (2*math.pi*hz/PrincipledLayer2.C_AIR)**2*area/math.pi
        radiation = PrincipledLayer2.AIR_IMPEDANCE*area*ka2/(1+ka2)
        intrinsic = 2*math.pi*hz*modal_mass*material.loss_factor_eta*(hz/250)**material.eta_freq_exp
        resistance = radiation + intrinsic + dashpot + 2*modal_mass/_CAPTIVE_RELAXATION_S
        gamma = resistance/(2*modal_mass)
        t = np.arange(max(2, math.ceil(SR*math.log(1000.)/gamma)))/SR
        ring = np.exp(-gamma*t)*np.sin(2*math.pi*hz*t)
        ring /= np.linalg.norm(ring)
        for event in events:
            at = round(event.time_s*SR)
            if not (0 <= at < n and event.energy_j > 0):
                continue
            count = max(2, math.ceil(SR*(event.tau_c_s or 0.)))
            front = np.sin(math.pi*(np.arange(count)+.5)/count)
            pulse = np.convolve(ring, front/front.sum())
            size = min(n-at, len(pulse))
            power = SR*event.energy_j*share*radiation/resistance
            out[at:at+size] += (GLOBAL_MIC_GAIN*math.sqrt(power*PrincipledLayer2.AIR_IMPEDANCE/(2*math.pi))
                                *pulse[:size])
        return out

    @staticmethod
    def _pluck_pressure(obs, bank, material, length, width, gauge):
        """Release the static tip deflection into clamped-free bending modes and release front."""
        y = np.zeros(obs.n_samples)
        omega = 2*math.pi*bank.frequency_hz
        has_modes = len(omega) > 0
        if has_modes:
            compliance = 1/(bank.mass_kg*omega**2)
            share = compliance/compliance.sum()
            kw = omega*width/PrincipledLayer2.C_AIR
            pickup = bank.gain_rad*kw/np.sqrt(1+kw**2)
            bench = resolve_si_material(obs.table_material or "hardwood")
            a,b,h = obs.table_dims_m or (obs.support_length_m,obs.support_length_m,width)
            flex = h*bench.wave_speed_m_s/math.sqrt(12*(1-bench.poisson**2))
            impedance = 8*bench.density_kg_m3*h*flex
            beta = length*np.sqrt(omega/(gauge*material.wave_speed_m_s/math.sqrt(12)))
            root_ratio = 4*(np.sinh(beta)-np.sin(beta))/(beta*(np.cosh(beta)+np.cos(beta)))
            force_per_speed = bank.mass_kg*omega*root_ratio
            root_loss = force_per_speed**2/impedance
            bench_efficiency = np.array([panel_radiation(bench,(a,b,h),bench.density_kg_m3*a*b*h,f)
                                         for f in bank.frequency_hz])
            mount_gain = np.sqrt(PrincipledLayer2.AIR_IMPEDANCE*root_loss*bench_efficiency/(2*math.pi))
            if obs.specimen_dims_m:
                u,v,_ = sorted(obs.specimen_dims_m,reverse=True)
                thickness = min(obs.specimen_dims_m[2],obs.mass_kg/(material.density_kg_m3*u*v))
                flex_base = thickness*material.wave_speed_m_s/math.sqrt(12*(1-material.poisson**2))
                base_f = math.pi*flex_base*(u**-2+v**-2)/2
                base_z = 8*material.density_kg_m3*thickness*flex_base
                base_loss = force_per_speed**2/(base_z*(1+(base_f/bank.frequency_hz)**2))
                base_eff = np.array([panel_radiation(material,(u,v,thickness),obs.mass_kg,f)
                                     for f in bank.frequency_hz])
                mount_gain = np.hypot(mount_gain,np.sqrt(PrincipledLayer2.AIR_IMPEDANCE*base_loss*base_eff/(2*math.pi)))
                root_loss += base_loss
            pickup = np.hypot(pickup,mount_gain)
            decay = math.log(1000)/bank.rt60_s + root_loss/(2*bank.mass_kg)
        stiffness = material.youngs_pa*width*gauge**3/(4*length**3)
        clip_end = min(obs.duration_s, len(y) / float(SR))
        for event in obs.events:
            if not (0.0 <= event.time_s < clip_end) or event.energy_j <= 0.0:
                continue
            at = min(len(y) - 1, int(round(event.time_s * SR)))
            t = np.arange(len(y)-at)/SR
            force = math.sqrt(2*stiffness*event.energy_j)
            if has_modes:
                tip_work = obs.contact_mu**2/(1+obs.contact_mu**2)
                wavenumber = np.sqrt(omega/(gauge*material.wave_speed_m_s/math.sqrt(12)))
                footprint = min(width,length)*np.sinc(wavenumber*width/(2*math.pi))
                impulse_share = footprint**2/bank.mass_kg
                weights = (1-tip_work)*share + tip_work*impulse_share/impulse_share.sum()
                pressure = np.sqrt(2*event.energy_j*weights/bank.mass_kg)*pickup
                for w,rate,amplitude in zip(omega,decay,pressure):
                    y[at:] += amplitude*np.sin(w*t)*np.exp(-rate*t)
            # Independent fingertip/root release front runs even if all bending modes exceed 20 kHz.
            flex = gauge*material.wave_speed_m_s/math.sqrt(12)
            duration = max(3.0 / SR, length*width/(math.pi*flex))
            nt = max(3, round(duration*SR))
            front = np.sin(2*math.pi*(np.arange(nt)+.5)/nt)
            n_seg = min(nt, len(y)-at)
            y[at:at+n_seg] += force*front[:n_seg]/(4*math.pi*PrincipledLayer2.C_AIR*duration)
        return y

    @staticmethod
    def _fixture_bank(obs, material):
        dims = obs.support_dims_m
        if dims is None:
            length = obs.support_length_m
            width = length/math.sqrt(2)
            dims = (length,width,(obs.target_mass_kg or obs.mass_kg)/(material.density_kg_m3*length*width))
        mass = obs.target_mass_kg or material.density_kg_m3*math.prod(dims)
        panel = BodyGeometrySpec(material.name,"flat_plate",mass,dims,dims[2],"table_resting")
        nodes, weights = np.polynomial.legendre.leggauss(5)
        points = [(x*dims[0]/2,y*dims[1]/2,0.) for x in nodes for y in nodes]
        bank = PrincipledLayer2.compile_body_resonator(material,panel,strike_points=points)
        mean_square = np.outer(weights,weights).ravel() @ (bank.per_event_pickup_gains**2)/4
        bank = replace(bank,per_event_pickup_gains=np.sqrt(mean_square)[None,:])
        load = obs.contact_kd or 0.
        if obs.mechanism_kind=="joint_lugre_and_seal":
            h = dims[2]
            impedance = 8*h*h*math.sqrt(material.density_kg_m3*material.youngs_pa/(12*(1-material.poisson**2)))
            radius = min(obs.specimen_dims_m or (obs.char_length_m,))/2
            modulus = PrincipledLayer2.reduced_modulus(resolve_si_material(obs.primary_material),material)
            stiffness = (6*modulus**2*radius*obs.mass_kg*9.81)**(1/3)
            load += impedance/(1+(2*math.pi*bank.frequency_hz*impedance/stiffness)**2)
        loss = load/(2*bank.mass_kg)
        rt_new = math.log(1000)/(math.log(1000)/bank.rt60_s+loss)
        eta_new = np.log(1000.0)/(math.pi*bank.frequency_hz*rt_new) if len(bank.frequency_hz) else bank.loss_eta
        return replace(bank, rt60_s=rt_new, loss_eta=eta_new)

    def _render_soft_deform_fracture(self, obs):
        pcm, meta = self._deformation_sources(obs)
        return limit_deformation_work(pcm, obs, SR, GLOBAL_MIC_GAIN), meta

    def _deformation_sources(self, obs):
        sub = obs.soft_submode
        if sub in {"paper_tear","adhesive_peel"}:
            return render_avalanche(obs, SR, GLOBAL_MIC_GAIN)
        if sub == "polymer_crinkle":
            y = GLOBAL_MIC_GAIN*shell_buckling(obs, SR)
            return (.88*np.tanh(y/.88)).astype(np.float32), {"mechanism":sub, "events_count":len(obs.events)}
        default = {"fabric_rub":"fabric","fabric_drape":"fabric","fabric_fold":"fabric",
                   "open_cell_foam":"open_cell_foam","yarn_creak":"braided_rope"}
        name = obs.primary_material
        if name=="wood_medium" and not obs.source_body_material:
            name = default.get(sub,name)
        moving = resolve_si_material(name)
        wall = resolve_si_material(obs.secondary_material)
        props = obs.scene_bodies.get("deforming_surface", {})
        stock = props.get("stock_scale", 1.)
        if sub == "porcelain_crush":
            bank = self._fixture_bank(obs,wall)
            y = GLOBAL_MIC_GAIN*compliant_rubbing(obs,moving,obs.power_w_48k,SR,obs.seed,bank,wall)
            y += self._fracture_cascade(obs,moving,wall,bank)
            return (.95*np.tanh(y/.95)).astype(np.float32), {"mechanism":sub,"events_count":len(obs.events)}
        y = deforming_pressure(obs, moving, SR)
        if sub in {"slice_board_sweep","crisp_fruit_slice"}:
            # The knife strikes the wooden board independently of the cut face.
            board = resolve_si_material(props["board_material"]) if props.get("board_material") else wall
            board = replace(board, youngs_pa=board.youngs_pa*props.get("board_modulus_scale", 1.))
            dims = (props.get("board_dims_m") or obs.scene_bodies.get("board", {}).get("dims_m")
                    or obs.support_dims_m or (.35,.23,.018))
            span = math.sqrt(dims[0]*dims[1])/2
            y += flexural_release(obs.events, obs.n_samples, SR, board, span, min(dims), .12, .09)
            if len(obs.aux_power_w_48k):
                # Many blade-edge contacts across the wood grain share a dry
                # high-frequency scrape; harder grain shortens each indentation.
                hardness = math.sqrt(props.get("board_modulus_scale", 1.))
                power = np.maximum(obs.aux_power_w_48k, 0.)
                v = power / max(obs.contact_mu*obs.mass_kg*9.81, .001)
                exc = patch_excitation(v, board.surface_roughness_m, span/2, SR, obs.seed+1)
                y += math.sqrt(PrincipledLayer2.AIR_IMPEDANCE*.004/(4*math.pi))*band_filter(
                    exc*np.sqrt(power), (540.*hardness, 3600.*hardness), SR)
        elif sub == "wood_cleave":
            y *= GLOBAL_MIC_GAIN
            y += self._fracture_cascade(obs,moving,wall,self._fixture_bank(obs,wall))
            return (.88*np.tanh(y/.88)).astype(np.float32), {"mechanism":sub,"events_count":len(obs.events)}
        elif sub == "wood_fan_snap":
            y += flexural_release(obs.events, obs.n_samples, SR, moving, .045, .0018, .055, .08)
        elif sub in {"velcro_rip","rope_snap","cardboard_score"}:
            # A released bundle or crease has a small free bending length.
            # Flexural frequency decreases as geometrically similar bundles thicken.
            gauge = moving.surface_roughness_m*stock
            span = math.sqrt(gauge*moving.wave_speed_m_s/(2*math.pi*1800))*stock**.25
            y += flexural_release(obs.events, obs.n_samples, SR, moving, span, gauge, .06,
                                  max(.10, moving.loss_factor_eta))
        elif obs.events and sub != "open_cell_foam":
            y += self._render_modal_impacts(self._fixture_bank(obs,wall),obs.events,obs.n_samples,
                                            obs.mass_kg,moving,wall)/GLOBAL_MIC_GAIN
        y *= GLOBAL_MIC_GAIN
        return (.88*np.tanh(y/.88)).astype(np.float32), {"mechanism":sub,"events_count":len(obs.events)}

    def _fracture_cascade(self, obs, moving, wall, bank):
        if obs.soft_submode == "wood_cleave":
            # Longitudinal splitting launches a flexural wave into each half.
            # Delay the smaller fibre failures by crack travel across the grain.
            pieces = [body["dims_m"] for key, body in obs.scene_bodies.items()
                      if key.startswith("piece_") and body.get("dims_m")]
            surface = obs.scene_bodies.get("deforming_surface", {})
            dims = sorted(surface.get("fragment_dims_m") or
                          (pieces[0] if pieces else obs.specimen_dims_m or (.12,.065,.035)))
            span = dims[-1]
            grain = obs.scene_bodies.get("deforming_surface", {}).get("texture_scale",1.)
            rng = np.random.default_rng(obs.seed)
            cracks = []
            for ev in sorted(obs.events, key=lambda event: event.time_s):
                count = max(2, round(math.sqrt(span/(moving.surface_roughness_m*grain))))
                weights = rng.dirichlet(np.ones(count))
                # A crack is fastest along the grain. Local bridging delays
                # failures across fibres; the first release is at the observed time.
                transit = span/(moving.wave_speed_m_s*math.sqrt(moving.loss_factor_eta))
                delays = np.r_[0., np.cumsum(rng.exponential(transit*grain, count-1))]
                cracks.extend(replace(ev, time_s=ev.time_s+dt, energy_j=ev.energy_j*w)
                              for dt,w in zip(delays, weights))
            # While opening, each half is clamped at the intact ligament
            # and free at the wedge. Use cantilever, not simply-supported roots.
            roots = (1.875, 4.694, 7.855, 10.996)
            body = flexural_release(obs.events,obs.n_samples,SR,moving,span,dims[0],.045,.10,roots)
            fibres = flexural_release(cracks,obs.n_samples,SR,moving,span*.58,dims[0]*.50,.026,.14,roots)
            return GLOBAL_MIC_GAIN*(body+fibres)
        pieces = [v for k,v in sorted(obs.scene_bodies.items()) if k.startswith("piece_") and v.get("dims_m")]
        result = np.zeros(obs.n_samples)
        rng = np.random.default_rng(obs.seed)
        # Pre-compute authored mass total so missing fragment masses never exceed parent mass.
        authored_masses = [float(p["mass_kg"]) for p in pieces if p.get("mass_kg")]
        authored_sum = sum(authored_masses)
        missing_count = sum(1 for p in pieces if not p.get("mass_kg"))
        remaining_mass = max(1.0e-6, obs.mass_kg - authored_sum) if pieces else obs.mass_kg
        for event in obs.events:
            if event.energy_j <= 0.0:
                continue
            span = min(obs.specimen_dims_m or (obs.char_length_m,))
            toughness = moving.fracture_energy_j_m2
            if not toughness:
                toughness = moving.contact_modulus_pa*moving.surface_roughness_m*0.01**2/2
            area = event.energy_j/toughness
            length = min(span,math.sqrt(area))
            if length <= 0:
                continue
            count = len(pieces) or max(2,math.ceil(math.log2(1+length/moving.surface_roughness_m)))
            weights = rng.dirichlet(np.ones(count))
            missing_w_sum = sum(float(weights[i]) for i in range(count) if pieces and not pieces[i].get("mass_kg"))
            delay = 0.
            for i, weight in enumerate(weights):
                piece = pieces[i] if pieces else {}
                if piece.get("mass_kg"):
                    mass = float(piece["mass_kg"])
                elif pieces and missing_count > 0:
                    mass = remaining_mass * (float(weight) / max(missing_w_sum, 1.0e-12))
                else:
                    mass = obs.mass_kg * float(weight)
                mass = max(mass, 1.0e-6)
                size = piece.get("dims_m") or (length*weight**(1/3),)*3
                speed = math.sqrt(2*event.energy_j*weight/mass)
                ev = replace(event,time_s=event.time_s+delay,energy_j=event.energy_j*weight,
                             v_impact_m_s=speed,tau_c_s=None)
                fragment = BodyGeometrySpec(moving.name,"solid_block",mass,size)
                fragment_bank = PrincipledLayer2.compile_body_resonator(moving,fragment)
                # Emit direct compression wave ONCE per fragment contact (include_direct=True on full ev,
                # modal banks split half-and-half without duplicating the direct wave).
                result += self._render_modal_impacts(fragment_bank,[replace(ev,energy_j=ev.energy_j/2)],
                                                     obs.n_samples,mass,moving,wall,include_direct=False)
                result += self._render_modal_impacts(bank,[replace(ev,energy_j=ev.energy_j/2)],
                                                     obs.n_samples,mass,moving,wall,include_direct=False)
                # Single direct compression wave carrying full fragment energy once.
                empty_bank = PrincipledLayer2.ModalBank(
                    np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros((1, 0)), (), np.zeros(0)
                )
                result += self._render_modal_impacts(empty_bank, [ev], obs.n_samples, mass, moving, wall, include_direct=True)
                delay += min(size)/moving.wave_speed_m_s + 2*speed*weight/9.81
        return result

    def _container_contact(self, obs, events, receiver):
        """Resolve a recorded tool–wall or cup–table event independently of the liquid or grain voice."""
        source_key, receiver_key = contact_pair_names(obs.scene_bodies)
        source = obs.scene_bodies.get(source_key,{})
        target = obs.scene_bodies.get("table" if receiver=="table" else receiver_key,{})
        dims = source.get("dims_m")
        surface = target.get("floor_dims_m") or target.get("dims_m")
        material = resolve_si_material(obs.source_body_material or
            (obs.secondary_material if obs.mechanism_kind=="fluid_basin_stir" else obs.primary_material))
        if not dims:
            side = (obs.mass_kg/material.density_kg_m3)**(1/3)
            dims = obs.specimen_dims_m or (side,)*3
        if not surface:
            surface = obs.table_dims_m if receiver=="table" else obs.support_dims_m
            surface = surface or (obs.support_length_m,2*obs.vessel_radius_m,obs.vessel_floor_thickness_m)
        substrate = (obs.table_material or "hardwood") if receiver=="table" else (obs.receiver_body_material or "ceramic")
        target_mat = resolve_si_material(target.get("material") or substrate)
        mass = source.get("mass_kg") or obs.mass_kg
        rigid = replace(obs, mechanism_kind="solid_block_slide_impact",events=events,
                        primary_shape="solid_block",primary_material=material.name,
                        primary_dims_m=dims,mass_kg=mass,primary_is_static=False,
                        secondary_shape="flat_plate",secondary_material=target_mat.name,
                        secondary_dims_m=surface,secondary_is_static=True,
                        target_mass_kg=target.get("mass_kg") or math.prod(surface)*target_mat.density_kg_m3,
                        support_boundary_b="fixed_static",power_w_48k=np.empty(0),
                        slip_speed_48k=np.empty(0),travel_speed_48k=np.empty(0),load_n_48k=np.empty(0))
        return self._render_principled_rigid_contact(rigid)[0]

    @staticmethod
    def _water_entry(obs, events, liquid):
        if not events:
            return np.zeros(obs.n_samples)
        if not liquid.surface_tension_n_m:
            liquid = resolve_si_material("water")
        imp_j = np.zeros(obs.n_samples, dtype=np.float64)
        clip_end = min(obs.duration_s, obs.n_samples / float(SR))
        for event in events:
            if not (0.0 <= event.time_s < clip_end) or event.energy_j <= 0.0:
                continue
            at = min(obs.n_samples - 1, int(round(event.time_s * SR)))
            imp_j[at] += float(event.energy_j)
        impulses = np.sqrt(SR * imp_j)
        radius = math.sqrt(liquid.surface_tension_n_m/(liquid.density_kg_m3*9.81))
        return GLOBAL_MIC_GAIN*liquid_entry(impulses,radius,liquid.density_kg_m3,obs.viscosity_cst,SR)

    @staticmethod
    def _fluid_wall_coupling(obs):
        if not obs.contact_kd or not obs.support_dims_m:
            return 1.
        wall = resolve_si_material(obs.receiver_body_material or obs.secondary_material)
        return PrincipledLayer2.plate_work_fraction(wall,obs.vessel_floor_thickness_m,obs.contact_kd)

    def _mix_fluid_discrete_events(self, obs: CausalSceneObservation, out: np.ndarray) -> None:
        """Mix discrete water slaps, vessel wall/basin hits, and table set-downs onto a fluid buffer."""
        if not obs.events:
            return
        slap_evs = [e for e in obs.events if e.event_role == "water_slap"]
        wall_evs = [e for e in obs.events if e.event_role in ("wall_graze", "basin_hit")]
        bottom = [e for e in obs.events if e.event_role == "submerged_floor"]
        set_evs = [e for e in obs.events if e.event_role not in ("water_slap", "wall_graze", "basin_hit", "submerged_floor")]
        if slap_evs:
            liquid = resolve_si_material(obs.primary_material)
            if obs.source_body_material:
                tool = resolve_si_material(obs.source_body_material)
                if tool.category != "liquid" and tool.poisson < 0.499:
                    longitudinal = tool.youngs_pa * (1.0 - tool.poisson) / ((1.0 + tool.poisson) * (1.0 - 2.0 * tool.poisson))
                else:
                    longitudinal = tool.bulk_modulus_pa
                z_tool = math.sqrt(tool.density_kg_m3 * longitudinal)
                z_liquid = math.sqrt(liquid.density_kg_m3 * liquid.bulk_modulus_pa)
                transmission = 4.0 * z_tool * z_liquid / ((z_tool + z_liquid) ** 2)
                slap_evs = [replace(e, energy_j=e.energy_j * transmission) for e in slap_evs]
            if obs.fluid_submode == "stir":
                # Small wetted spoon tip entrains only a capillary pocket.
                slap_evs = [replace(e, energy_j=.08*e.energy_j) for e in slap_evs]
            out += self._water_entry(obs, slap_evs, liquid)
            if obs.fluid_submode == "surface_slap":
                # Rapid displacement across the blade produces a short
                # broadband pulse, with duration set by the wet contact span.
                rng = np.random.default_rng(obs.seed)
                for e in slap_evs:
                    at = round(e.time_s*SR)
                    length = max(1, round(.028*SR))
                    pulse = band_filter(rng.standard_normal(length), (800., 4500.), SR)
                    pulse *= np.exp(-4*np.arange(length)/length)
                    gain = math.sqrt(e.energy_j*SR*PrincipledLayer2.AIR_IMPEDANCE*.024/(4*math.pi))
                    end = min(len(out), at+length)
                    if 0 <= at < end:
                        out[at:end] += GLOBAL_MIC_GAIN*gain*pulse[:end-at]/max(np.linalg.norm(pulse), 1e-15)
        if bottom:
            impact = self._container_contact(obs, bottom, "wall")
            # Water loading damps the ringing basin and transmits primarily
            # the first low-frequency flexural pulse through its wall.
            out += .48*sosfilt(butter(2, 1200., fs=SR, output="sos"), impact)
        if wall_evs:
            wall = self._container_contact(obs, wall_evs, "wall")
            if obs.fluid_submode == "wall_stir":
                wall = .14*sosfilt(butter(2, 580., fs=SR, output="sos"), wall)
            out += wall
        if set_evs:
            out += self._container_contact(obs, set_evs, "table")

    def _render_fluid_basin_stir(self, obs: CausalSceneObservation) -> tuple[np.ndarray, dict[str, Any]]:
        n = obs.n_samples
        visc = max(obs.viscosity_cst, .05)
        sub = obs.fluid_submode
        liquid = resolve_si_material(obs.primary_material)
        if not liquid.surface_tension_n_m:
            liquid = resolve_si_material("clear_water")
        rho, sigma = liquid.density_kg_m3, liquid.surface_tension_n_m
        capillary = math.sqrt(sigma/(rho*9.81))
        # Relative Ohnesorge number at the capillary length. Viscous and
        # interfacial losses preferentially extinguish the smallest cavities.
        oh_rel = visc*math.sqrt((rho/998.)*(.0728/sigma)*(.002727/capillary))
        size = capillary*np.clip(oh_rel**.60, .45, 3.8)
        head = rho*9.81*(obs.jet_fall_m or 0.)
        size *= (101325/(101325+head))**(1/4.2)
        lo, hi = .27*size, 1.38*size
        exponent = 1 + 1.2/(1+oh_rel*.5)
        rise = .30/(1+.55*oh_rel)
        mobility = 1/(1+oh_rel)
        jet = sub in {"pour", "fill", "shake_pour"}
        gentle = sub in {"slosh", "stir", "wall_stir", "surface_slap", "liquid_impact", "object_drop"}
        zero = np.zeros(n)
        power = obs.power_w_48k if len(obs.power_w_48k) else zero
        aux = obs.aux_power_w_48k if len(obs.aux_power_w_48k) else zero
        drops = list(obs.droplet_events)
        film_count = 0
        if sub == "viscous_lift":
            pressure, film_count = film_drain(obs, SR)
            out = GLOBAL_MIC_GAIN*pressure
        else:
            out = zero.copy()

        if sub != "viscous_lift" or drops:
            rate = np.clip(obs.bubble_rate_48k, 0., 420.)
            if len(rate):
                for event in obs.events:
                    at = max(0, round(event.time_s*SR))
                    rate[at:at+round(.045*SR)] = 0.
                rate *= 1. if jet else .035
                # Supply both populations as individual SDT bubbles so that
                # their radii, birth rate and energy follow this interface.
                drops += entrained_bubbles(rate, power, lo, hi, exponent, .19,
                                           obs.seed ^ 0x29, SR, rho, visc)
                if jet:
                    drops += entrained_bubbles(rate*(2*mobility)**2, power, .46*lo, .44*hi,
                                               exponent, .10*(2*mobility)**2, obs.seed ^ 0x39, SR, rho, visc)

            wall = math.sqrt(self._fluid_wall_coupling(obs))
            mix = obs.vessel_cup_mix
            if sub == "slosh":
                f0 = obs.fill_fraction_48k[0] if len(obs.fill_fraction_48k) else .5
                depth = obs.vessel_height_m*(f0 or .5)
                mix = 2*depth/(2*depth+obs.vessel_radius_m)
            native = self._call_fluid_c(
                power_w=power if jet else zero, aux_power_w=zero,
                flow_mod=obs.flow_mod_48k, bubble_rate_hz=zero, fill_fraction=obs.fill_fraction_48k,
                min_r=lo, max_r=hi, exp_r=exponent, rise_f=rise, visc_cst=visc,
                shear_g=self.shear_source*.52 if jet else 0., bub_g=self.bubble_source,
                cup_h_m=obs.vessel_height_m, cup_r_m=obs.vessel_radius_m,
                cup_q=(5.4 if jet else 3.2)*wall, cup_mix=mix*wall,
                droplet_events=drops, seed=obs.seed, n_samples=n)
            transfer = math.sqrt(PrincipledLayer2.AIR_IMPEDANCE/(4*math.pi))
            cutoff = min(.43*SR, 7300*(2*mobility)**1.65)
            out += GLOBAL_MIC_GAIN*transfer*sosfilt(butter(2, max(220., cutoff), fs=SR, output="sos"), native)
            noise = np.random.default_rng(obs.seed ^ 0x4F).uniform(-math.sqrt(3), math.sqrt(3), n)
            z = math.sqrt(rho*liquid.bulk_modulus_pa)
            transmission = 4*z*PrincipledLayer2.AIR_IMPEDANCE/(z+PrincipledLayer2.AIR_IMPEDANCE)**2
            scale = GLOBAL_MIC_GAIN*transfer*math.sqrt(transmission)
            milky_jet = jet and liquid.name == "milk_liquid"
            if milky_jet:
                # Keep open-jet cavities independent of the low-passed spray.
                glugs = surface_bubbles(power, rate, capillary*1.25, rho, visc, obs.seed+7, SR) if len(rate) else zero
                out += 2.6*scale*glugs
            if jet:
                spray = band_filter(noise, (.16*cutoff, cutoff), SR)
                out += scale*np.sqrt(power)*spray*(2*mobility)**2
            if sub == "fill" and len(obs.fill_fraction_48k):
                resonant = air_column_noise(noise*np.sqrt(power), obs.fill_fraction_48k,
                                           obs.vessel_height_m, obs.vessel_radius_m, 10., SR)
                out += 2.5*scale*resonant
            bed = power if gentle else aux
            if np.any(bed):
                upper = (850. if sub == "stir" else 650.)*math.sqrt(2*mobility)
                lap = band_filter(noise, (120., max(230., upper)), SR)
                lubricated = sub in {"stir", "wall_stir"} and obs.source_body_material == "silicone"
                coupling = math.sqrt(1-mix + mix*wall**2) if sub == "slosh" else 1.
                if sub == "object_drop":
                    # The submerged wake couples to the lowest basin surface
                    # mode with evanescent amplitude exp(-k*z) at body depth.
                    depth = .5*min(obs.specimen_dims_m or (.043,))
                    coupling *= math.exp(-math.pi*depth/obs.vessel_radius_m)
                if lubricated or sub == "wall_stir":
                    coupling *= .45
                if sub in {"stir", "wall_stir", "surface_slap"} or (milky_jet and sub == "shake_pour"):
                    enclosed = sub == "shake_pour"
                    creamy = lubricated or sub == "wall_stir" or enclosed
                    radius = capillary*(1.5 if creamy else .76)*max(1., (visc/3)**.28)
                    coupling /= max(1., (visc/3)**.25)
                    f = math.sqrt(3*1.4*101325/rho)/(2*math.pi*radius)
                    ripple = band_filter(noise, (.55*f, 1.7*f), SR)
                    rate_hz = np.minimum(45., (65. if enclosed else 100.)*np.sqrt(bed)*math.sqrt(mobility))
                    pops = surface_bubbles(bed, rate_hz, radius, rho, visc, obs.seed+5, SR)
                    lap = .55*lap+.55*ripple
                    out += .70*scale*pops*coupling
                    if sub == "surface_slap":
                        lap += .7*ripple
                out += scale*np.sqrt(bed)*lap*coupling
        self._mix_fluid_discrete_events(obs, out)
        return (.89*np.tanh(out/.89)).astype(np.float32), {
            "mechanism": "fluid_slap" if sub == "surface_slap" else "fluid_"+sub,
            "viscosity_cst": visc, "droplets_count": len(obs.droplet_events)+film_count,
            "events_count": len(obs.events),
        }

    def _render_granular_flow(self, obs: CausalSceneObservation) -> tuple[np.ndarray, dict[str, Any]]:
        n = obs.n_samples
        sub = obs.granular_submode

        if sub == "water_plunge" and "grain_contacts" not in obs.scene_bodies:
            visc_plunge = max(float(obs.viscosity_cst), 0.8)
            out_fluid = GLOBAL_MIC_GAIN*math.sqrt(PrincipledLayer2.AIR_IMPEDANCE/(4*math.pi))*self._call_fluid_c(
                power_w=obs.power_w_48k if len(obs.power_w_48k) else np.zeros(n),
                aux_power_w=np.zeros(n, dtype=np.float64),
                flow_mod=obs.flow_mod_48k,
                bubble_rate_hz=obs.bubble_rate_48k,
                fill_fraction=np.zeros(n, dtype=np.float64),
                min_r=0.0010,
                max_r=0.0038,
                exp_r=1.75,
                rise_f=0.15,
                visc_cst=visc_plunge,
                shear_g=self.shear_source * 0.45,
                bub_g=self.bubble_source * 1.40,
                cup_h_m=obs.vessel_height_m,
                cup_r_m=obs.vessel_radius_m,
                cup_q=3.0,
                cup_mix=0.0,
                droplet_events=obs.droplet_events,
                seed=obs.seed,
                n_samples=n,
            )
            # Recompute dry chute Hertz duration against the solid cup/chute material (never inherit water tau_c_s).
            dry_evs = [replace(e, tau_c_s=None) for e in obs.events if e.event_role == "dry_chute_grain"]
            wet_evs = [e for e in obs.events if e.event_role != "dry_chute_grain"]
            grain = resolve_si_material(obs.primary_material)
            cup = resolve_si_material(obs.source_body_material or "ceramic")
            dims = obs.specimen_dims_m
            y_dry = grain_impacts(dry_evs,n,SR,replace(grain,grain_radius_m=obs.grain_radius_m or grain.grain_radius_m),
                                  cup,dims[0] if dims else 2*obs.vessel_radius_m,obs.vessel_floor_thickness_m,
                                  dims[1]/dims[0] if dims else 1., GLOBAL_MIC_GAIN,obs.grain_mass_kg)
            y_slap = self._water_entry(obs,wet_evs,resolve_si_material(obs.secondary_material))

            y = np.tanh((out_fluid + y_dry + y_slap) / 0.95) * 0.95
            return y.astype(np.float32), {
                "mechanism": "granular_water_plunge",
                "dry_cup_grains": len(dry_evs),
                "surface_slaps": len(wet_evs),
                "entrained_bubbles": len(obs.droplet_events),
            }

        y_bed, y_grains, grain_meta = render_grains(obs, SR, GLOBAL_MIC_GAIN)
        setdown_evs = [e for e in obs.events if e.event_role == "set_down"]
        y_setdown = np.zeros(n, dtype=np.float64)
        if setdown_evs:
            y_setdown = self._container_contact(obs,setdown_evs,"table")

        grain_e_tot = float(np.sum(y_grains ** 2)) / float(SR)
        bed_e_tot = float(np.sum(y_bed ** 2)) / float(SR)
        # Strictly causal per-sample headroom ceiling: bit-exact identity below 0.653,
        # smooth knee asymptotic to 0.753 so both 48 kHz and 24 kHz (including FIR overshoot on
        # sharp steps and impulsive glass-grain packets) stay strictly below 0.85 with zero lookahead.
        y = np.tanh((y_bed + y_grains + y_setdown) / 0.95) * 0.95
        if "grain_contacts" in obs.scene_bodies:
            y = limit_deformation_work(y, obs, SR, GLOBAL_MIC_GAIN)
        ay = np.abs(y)
        over = ay > 0.653
        if np.any(over):
            y = np.where(over, np.sign(y) * (0.653 + 0.100 * np.tanh((ay - 0.653) / 0.100)), y)
        return y.astype(np.float32), {
            "mechanism": f"granular_{sub}",
            **grain_meta,
            "setdown_impacts": len(setdown_evs),
            "grain_track_energy": grain_e_tot,
            "bed_track_energy": bed_e_tot,
        }
