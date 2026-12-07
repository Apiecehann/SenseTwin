"""Principled acoustic synthesis. Load rendering dependencies on first use."""
from importlib import import_module

_EXPORTS = {
    "PBRAcousticLibrary": "presets",
    "PBRMaterialPreset": "presets",
    "CausalSceneObservation": "layer1_extractor",
    "DiscreteStrikeEvent": "layer1_extractor",
    "compile_generic_channels": "layer1_extractor",
    "extract_scene_observation": "layer1_extractor",
    "PBRPhysicalRenderer": "layer3_renderer",
    "WorldSonusFluidSupplement": "layer4_supplement",
    "select_fluid_supplement_prompt": "layer4_supplement",
    "SIMaterialPrior": "si_materials",
    "PrincipledAcousticKnobs": "si_materials",
    "SI_MATERIALS": "si_materials",
    "resolve_si_material": "si_materials",
    "BodyGeometrySpec": "layer2_principled",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
