"""Scene extraction pipeline coordinator."""
from __future__ import annotations

from .context import SceneContext, SceneFinished
import math
import numpy as np
from ..evidence.materials import material_name
from ..material.si.catalog import resolve_si_material
from ..core.calibration import infer_coarse_dem_rate_scale
from .regex import SR
from .dsp import _causal_hold_to_48k, _causal_one_pole_lp
from ..core.observation import CausalSceneObservation, DiscreteStrikeEvent

from .setup import _stage_driver, _stage_observation_factories, _stage_prelude
from .scene_join import (
    _stage_contact_parameters,
    _stage_documents,
    _stage_geometry,
)
from .branches.a import (
    _stage_contact_archive,
    _stage_disc_spin,
    _stage_driver_window,
    _stage_rolling_curves,
)
from .branches.a_roll import _stage_rolling_motion, _stage_slide_kinematics
from .branches.a_slide import _stage_ridge_impulses, _stage_slide_meter
from .branches.a_final import _stage_rigid_finalize
from .branches.b import _stage_branch_gates, _stage_event_document
from .branches.b_events import _stage_event_packets
from .branches.b_materials import _stage_impact_plan, _stage_impact_variants
from .branches.c_joint import (
    _stage_joint_archive,
    _stage_joint_channels,
    _stage_joint_mechanisms,
    _stage_joint_prelude,
)
from .branches.c_mech import (
    _stage_cork_and_ratchet,
    _stage_joint_drives,
    _stage_tape_and_beam,
)
from .branches.c_final import _stage_plug_and_finalize
from .branches.d import _stage_wood_spin
from .branches.e import (
    _stage_arrival_budget,
    _stage_continuum_seed,
    _stage_granular_scene,
)
from .branches.e_flow import (
    _stage_arrival_variants,
    _stage_granular_finalize,
    _stage_granular_submodes,
)
from .branches.f_setup import _stage_deform_prelude
from .branches.f_cut import _stage_brittle_families
from .branches.f_soft import _stage_deform_finalize, _stage_soft_families
from .branches.g import _stage_fluid_channels
from .branches.g_gate import _stage_fluid_gates
from .branches.g_flow import _stage_fluid_body
from .branches.g_vessel import _stage_shake_and_slosh, _stage_vessel_geometry
from .branches.g_pour import _stage_pour_and_stir


def _extract_scene(row, resources, duration_s, files, drv,
                   audit_geometry=False):
    """Run the scene extraction stages over a shared context."""
    ctx = SceneContext(
        row=row,
        resources=resources,
        duration_s=duration_s,
        files=files,
        drv=drv,
        audit_geometry=audit_geometry,
    )
    try:
        _stage_prelude(ctx)

        _stage_driver(ctx)

        _stage_geometry(ctx)

        _stage_documents(ctx)

        _stage_contact_parameters(ctx)

        _stage_observation_factories(ctx)

        # BRANCH A: Scenes with rich `contact-evidence/*.npz` 3D kinematics
        # =========================================================================
        if ctx.contact_npz_path.is_file():
            _stage_contact_archive(ctx)
            if "support_load_n" in ctx.cz.files and "slip_speed_m_s" in ctx.cz.files:
                _stage_driver_window(ctx)
                _stage_disc_spin(ctx)

                _stage_rolling_curves(ctx)

                _stage_rolling_motion(ctx)

                _stage_slide_kinematics(ctx)

                _stage_ridge_impulses(ctx)

                _stage_slide_meter(ctx)

                _stage_rigid_finalize(ctx)

        _stage_branch_gates(ctx)
        if ctx.enter_branch_b:
            _stage_event_document(ctx)
            _stage_event_packets(ctx)

            _stage_impact_variants(ctx)

            _stage_impact_plan(ctx)
            raise SceneFinished(ctx.observation(
                mechanism_kind=ctx.mech_b,
                duration_s=ctx.duration_s,
                n_samples=ctx.n_samples,
                seed=ctx.seed,
                verified_non_contact=(not bool(np.any(ctx.active_slide)) and len(ctx.parsed_events) == 0),
                primary_material=ctx.p_mat_b,
                secondary_material=ctx.s_mat_b,
                slide_surface_material=ctx.slide_surf_mat,
                mass_kg=ctx.mass_kg,
                target_mass_kg=ctx.target_mass_kg,
                specimen_dims_m=ctx.specimen_dims,
                specimen_radius_m=ctx.spec_radius_m,
                support_dims_m=ctx.support_dims,
                table_dims_m=ctx.table_dims,
                table_material=ctx.table_material,
                char_length_m=ctx.len_a_m,
                target_char_length_m=ctx.len_b_m,
                support_length_m=ctx.table_length_m,
                contact_kd=ctx.contact_kd,
                contact_mu=ctx.contact_mu,
                load_n_48k=ctx.load_48k,
                travel_speed_48k=ctx.v_48k,
                slip_speed_48k=ctx.v_48k,
                power_w_48k=ctx.pw_48k,
                events=ctx.parsed_events,
                provenance_note=f"{ctx.mech_b}_{ctx.p_mat_b}_on_{ctx.s_mat_b}",
            ))

        # =========================================================================
        # BRANCH C: Joint, Screw-Thread, Mortise-Lock, Ratchet, Latch, Tape & Cantilever
        # =========================================================================
        if ctx.is_mech_joint:
            _stage_joint_prelude(ctx)

            # C.1: `_joint.npz` guided mechanisms (drawer, screw_thread, mortise_lock, hinge)
            if ctx.joint_npz_path.is_file():
                _stage_joint_archive(ctx)
                if "signed_velocity" in ctx.jz.files:
                    _stage_joint_channels(ctx)
                    if len(ctx.sv) > 0:
                        _stage_joint_mechanisms(ctx)

            _stage_joint_drives(ctx)

            _stage_cork_and_ratchet(ctx)

            _stage_tape_and_beam(ctx)

            _stage_plug_and_finalize(ctx)
            raise SceneFinished(ctx.observation(
                mechanism_kind="joint_lugre_and_seal",
                joint_submode="hinge",
                duration_s=ctx.duration_s,
                n_samples=ctx.n_samples,
                seed=ctx.seed,
                primary_material="lubricated_hinge_bearing",
                secondary_material="lubricated_hinge_bearing",
                power_w_48k=ctx.pw_48k,
                provenance_note="lubricated_hinge_lugre",
            ))

        # =========================================================================
        # BRANCH D: Planar Rotational Wood Spin (`ch_kinds == ["slide"]` without `contact_npz`, `deform`, or `fabric`)
        # =========================================================================
        if ctx.ch_kinds == ["slide"] and "wood" in ctx.ch_mats_flat and "fabric" not in ctx.ch_mats_flat:
            _stage_wood_spin(ctx)

        _stage_continuum_seed(ctx)
        if "granular" in ctx.ch_kinds:
            _stage_granular_scene(ctx)

            _stage_arrival_budget(ctx)

            _stage_arrival_variants(ctx)

            _stage_granular_submodes(ctx)

            _stage_granular_finalize(ctx)

        # =========================================================================
        # BRANCH F: Deformable Continuum, Foams, Shells, Adhesives & Fracture
        # =========================================================================
        if ctx.is_deform_or_fracture:
            _stage_deform_prelude(ctx)

            _stage_brittle_families(ctx)

            _stage_soft_families(ctx)

            _stage_deform_finalize(ctx)

        _stage_fluid_channels(ctx)
        _stage_fluid_gates(ctx)

        _stage_fluid_body(ctx)

        _stage_vessel_geometry(ctx)

        _stage_shake_and_slosh(ctx)

        _stage_pour_and_stir(ctx)
    except SceneFinished as finished:
        return finished.result
