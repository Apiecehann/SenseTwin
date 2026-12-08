"""Geometry mechanisms for the acoustic renderer."""
from __future__ import annotations

import math
import numpy as np
from ..physics.bodies import BodyGeometrySpec
from ..core.constants import SR
from .constants import _CAPTIVE_RELAXATION_S
from scipy.signal import lfilter
from dataclasses import replace
from ..material.si.catalog import resolve_si_material
from ..evidence.materials import tabletop_material_name


class GeometryMixin:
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
    def _smooth_contact_patch(obs):
        return (obs.mechanism_kind == "planar_guided_slide"
                and bool(obs.scene_bodies or obs.specimen_dims_m or obs.primary_dims_m))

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
