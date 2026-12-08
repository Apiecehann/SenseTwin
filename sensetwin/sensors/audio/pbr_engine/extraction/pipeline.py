"""Scene extraction pipeline coordinator."""
from __future__ import annotations

from .context import SceneContext, SceneFinished
import numpy as np
from .regex import SR
from .dsp import _causal_hold_to_48k, _causal_one_pole_lp

from .setup import _stage_observation_factories, _stage_prelude
from .setup_driver import _stage_driver
from .scene_join import (
    _stage_contact_parameters,
    _stage_documents,
    _stage_geometry,
)
from .branches.contact.archive import (
    _stage_contact_archive,
    _stage_disc_spin,
    _stage_driver_window,
    _stage_rolling_curves,
)
from .branches.contact.rolling import _stage_rolling_motion
from .branches.contact.planar_roll import _stage_slide_kinematics
from .branches.contact.slide import _stage_ridge_impulses, _stage_slide_meter
from .branches.contact.finalize import _stage_rigid_finalize
from .branches.impact.gates import _stage_branch_gates, _stage_event_document
from .branches.impact.packets import _stage_event_packets
from .branches.impact.plan import _stage_impact_plan, _stage_impact_variants
from .branches.joint.archive import (
    _stage_joint_archive,
    _stage_joint_channels,
    _stage_joint_mechanisms,
    _stage_joint_prelude,
)
from .branches.joint.mechanisms import (
    _stage_cork_and_ratchet,
    _stage_joint_drives,
    _stage_tape_and_beam,
)
from .branches.joint.latch import _stage_plug_and_finalize
from .branches.wood_spin import _stage_wood_spin
from .branches.granular_arrival.scene import (
    _stage_continuum_seed,
    _stage_granular_scene,
)
from .branches.granular_arrival.budget import _stage_arrival_budget
from .branches.granular_arrival.arrivals import (
    _stage_arrival_variants,
    _stage_granular_finalize,
    _stage_granular_submodes,
)
from .branches.deformation.setup import _stage_deform_prelude
from .branches.deformation.fracture import _stage_brittle_families
from .branches.deformation.finish import _stage_deform_finalize
from .branches.deformation.soft import _stage_soft_families
from .branches.fluid.channels import _stage_fluid_channels
from .branches.fluid.gate import _stage_fluid_gates
from .branches.fluid.body import _stage_fluid_body
from .branches.fluid.shake import _stage_shake_and_slosh
from .branches.fluid.vessel import _stage_vessel_geometry
from .branches.fluid.pour import _stage_pour_and_stir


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
        _run_scene_stages(ctx)
    except SceneFinished as finished:
        return finished.result


def _run_scene_stages(ctx):
    """Run setup, mechanism branches and the shared tail in order."""
    _stage_prelude(ctx)
    _stage_driver(ctx)
    _stage_geometry(ctx)
    _stage_documents(ctx)
    _stage_contact_parameters(ctx)
    _stage_observation_factories(ctx)
    _run_contact_archive(ctx)
    _run_event_branch(ctx)
    _run_joint_branch(ctx)
    _run_granular_branch(ctx)
    _run_deform_branch(ctx)
    _run_fluid_branch(ctx)


def _run_contact_archive(ctx):
    """Run the rich 3D contact archive branch when its file exists."""
    if not ctx.contact_npz_path.is_file():
        return
    _stage_contact_archive(ctx)
    has_load = "support_load_n" in ctx.cz.files
    has_slip = "slip_speed_m_s" in ctx.cz.files
    if not (has_load and has_slip):
        return
    _stage_driver_window(ctx)
    _stage_disc_spin(ctx)
    _stage_rolling_curves(ctx)
    _stage_rolling_motion(ctx)
    _stage_slide_kinematics(ctx)
    _stage_ridge_impulses(ctx)
    _stage_slide_meter(ctx)
    _stage_rigid_finalize(ctx)


def _run_event_branch(ctx):
    """Run event-packet extraction and the impact observation."""
    _stage_branch_gates(ctx)
    if not ctx.enter_branch_b:
        return
    _stage_event_document(ctx)
    _stage_event_packets(ctx)
    _stage_impact_variants(ctx)
    _stage_impact_plan(ctx)
    raise SceneFinished(_impact_observation(ctx))


def _run_joint_branch(ctx):
    """Run joint mechanisms and the hinge fallback observation."""
    if not ctx.is_mech_joint:
        return
    _stage_joint_prelude(ctx)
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
    raise SceneFinished(_joint_observation(ctx))


def _run_granular_branch(ctx):
    """Run wood spin, the continuum seed and granular branches."""
    wood_spin = ctx.ch_kinds == ["slide"] and "wood" in ctx.ch_mats_flat
    if wood_spin and "fabric" not in ctx.ch_mats_flat:
        _stage_wood_spin(ctx)
    _stage_continuum_seed(ctx)
    if "granular" not in ctx.ch_kinds:
        return
    _stage_granular_scene(ctx)
    _stage_arrival_budget(ctx)
    _stage_arrival_variants(ctx)
    _stage_granular_submodes(ctx)
    _stage_granular_finalize(ctx)


def _run_deform_branch(ctx):
    """Run the deformable/fracture families when the scene selects them."""
    if not ctx.is_deform_or_fracture:
        return
    _stage_deform_prelude(ctx)
    _stage_brittle_families(ctx)
    _stage_soft_families(ctx)
    _stage_deform_finalize(ctx)


def _run_fluid_branch(ctx):
    """Run the shared fluid channels and vessel branches."""
    _stage_fluid_channels(ctx)
    _stage_fluid_gates(ctx)
    _stage_fluid_body(ctx)
    _stage_vessel_geometry(ctx)
    _stage_shake_and_slosh(ctx)
    _stage_pour_and_stir(ctx)


def _impact_observation(ctx):
    """Build the branch-B impact observation."""
    slide_active = bool(np.any(ctx.active_slide))
    no_contact = not slide_active and len(ctx.parsed_events) == 0
    return ctx.observation(
        mechanism_kind=ctx.mech_b,
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        verified_non_contact=no_contact,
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
    )


def _joint_observation(ctx):
    """Build the joint hinge fallback observation."""
    return ctx.observation(
        mechanism_kind="joint_lugre_and_seal",
        joint_submode="hinge",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        primary_material="lubricated_hinge_bearing",
        secondary_material="lubricated_hinge_bearing",
        power_w_48k=ctx.pw_48k,
        provenance_note="lubricated_hinge_lugre",
    )
