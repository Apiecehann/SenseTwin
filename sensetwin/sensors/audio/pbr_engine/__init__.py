"""Principled acoustic synthesis. Load rendering dependencies on first use."""
from importlib import import_module

_EXPORTS = {
    "PBRAcousticLibrary": "material.preset.library",
    "PBRMaterialPreset": "material.preset.material_preset",
    "CausalSceneObservation": "core.observation",
    "DiscreteStrikeEvent": "core.observation",
    "ContactRecord": "core.contact_record",
    "MeasuredContactPreload": "core.contact_force",
    "MeasuredPreloadError": "core.contact_force",
    "compile_generic_channels": "extraction.channels",
    "extract_scene_observation": "extraction.extract",
    "PBRPhysicalRenderer": "render.renderer",
    "WorldSonusFluidSupplement": "supplement",
    "select_fluid_supplement_prompt": "supplement",
    "SIMaterialPrior": "material.si.prior",
    "PrincipledAcousticKnobs": "material.si.knob_types",
    "SI_MATERIALS": "material.si.catalog",
    "resolve_si_material": "material.si.catalog",
    "BodyGeometrySpec": "physics.bodies",
    "AssemblySpec": "physics.graph",
    "compile_assembly": "physics.graph",
    "ContactProfile": "physics.graph",
    "PlateProfile": "physics.graph",
    "LayerProfile": "physics.graph",
    "flat_plate_scene": "physics.graph",
    "flat_table_scene": "physics.graph",
    "box_scene": "physics.graph",
    "vessel_scene": "physics.graph",
    "bowl_scene": "physics.graph",
    "solid_block_scene": "physics.graph",
    "solid_cylinder_scene": "physics.graph",
    "solid_sphere_scene": "physics.graph",
    "stair_tread_scene": "physics.graph",
    "table_scene": "physics.graph",
    "wire_rack_scene": "physics.graph",
    "porous_pad_scene": "physics.graph",
    "wall_scene": "physics.graph",
    "backed_rubber_scene": "physics.graph",
    "loaded_porous_scene": "physics.graph",
    "rail_scene": "physics.graph",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
