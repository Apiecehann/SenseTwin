"""Compatibility surface of the acoustic engine."""
from __future__ import annotations

from importlib import import_module

import pytest

import sensetwin.sensors.audio.pbr_engine as pbr_engine

FACADES = {
    "layer1_extractor": (
        "CausalSceneObservation", "DiscreteStrikeEvent",
        "compile_generic_channels", "extract_scene_observation", "SR",
        "resolve_strike_kinematics",
    ),
    "layer2_principled": (
        "ModalBank", "BodyGeometrySpec", "compile_body_resonator",
        "compile_two_body_impact_plan", "compile_two_body_slide_plan",
        "AIR_IMPEDANCE", "C_AIR", "RHO_AIR", "SHAPES", "SHELLS",
        "ContactLaw", "hertz_duration", "reduced_modulus",
    ),
    "layer3_renderer": (
        "GLOBAL_MIC_GAIN", "PBRPhysicalRenderer", "driven_modes",
        "render_grains",
    ),
    "evidence_geometry": (
        "apply_scene_geometry", "scene_bodies", "body_geometry",
        "rigid_fields", "tread_at_point", "seam_fraction",
        "contact_pair_names", "contact_parameters",
    ),
    "distributed_contact": (
        "band_filter", "patch_excitation", "render_grains", "grain_impacts",
        "film_drain",
    ),
    "presets": (
        "MATERIAL_PRESETS", "PBRAcousticLibrary", "PBRMaterialPreset",
    ),
    "si_materials": (
        "SI_MATERIALS", "_ALIASES", "SIMaterialPrior",
        "PrincipledAcousticKnobs", "resolve_si_material",
    ),
    "usd_geometry": ("read_asset", "numbers", "component_geometry"),
    "loaded_contact": ("held_receiver", "_reconstruct_residual_pulse"),
    "granular_evidence": ("solver_contacts", "_discharge", "G"),
    "deformation_evidence": (
        "stock_scene", "surface_properties", "cutting_contact",
    ),
    "release_materials": ("material_hints",),
    "geometry_warnings": (
        "GeometryEvidenceWarning", "GeometryFallbackWarning",
        "GeometryAuditWarning", "declare_shape", "audit_declared_shape",
        "record_geometry_audit",
    ),
    "sim_bridge": (
        "infer_pbf_viscosity_cst", "infer_mpm_viscosity_cst",
        "infer_vbd_excitation_scale", "infer_coarse_dem_rate_scale",
        "fluid_viscosity_from_metadata", "SDTFluidControls", "TABLE_PATH",
    ),
    "layer4_supplement": (
        "WorldSonusFluidSupplement", "select_fluid_supplement_prompt",
        "_is_fluid_supplement_eligible",
    ),
}

ROOT_EXPORTS = (
    "PBRAcousticLibrary", "PBRMaterialPreset", "CausalSceneObservation",
    "DiscreteStrikeEvent", "compile_generic_channels",
    "extract_scene_observation", "PBRPhysicalRenderer",
    "WorldSonusFluidSupplement", "select_fluid_supplement_prompt",
    "SIMaterialPrior", "PrincipledAcousticKnobs", "SI_MATERIALS",
    "resolve_si_material", "BodyGeometrySpec",
)


def test_root_exports_are_stable():
    assert tuple(pbr_engine.__all__) == ROOT_EXPORTS
    for name in ROOT_EXPORTS:
        assert getattr(pbr_engine, name) is not None


@pytest.mark.parametrize("facade", sorted(FACADES))
def test_legacy_facade_exports_documented_names(facade):
    module = import_module("sensetwin.sensors.audio.pbr_engine." + facade)
    for name in FACADES[facade]:
        assert hasattr(module, name), f"{facade}.{name}"


def test_renderer_keeps_mechanism_entry_points():
    renderer = import_module(
        "sensetwin.sensors.audio.pbr_engine.layer3_renderer"
    ).PBRPhysicalRenderer
    for name in (
        "_contact_geometry",
        "_render_principled_rigid_contact",
        "_render_joint_lugre_and_seal",
        "_render_fluid_basin_stir",
        "_render_granular_flow",
        "_budget_pressure",
        "_porous_breath",
        "_call_lugre_c",
        "_call_fluid_c",
    ):
        assert callable(getattr(renderer, name))
