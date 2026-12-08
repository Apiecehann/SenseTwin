"""Compatibility surface of the split renderer package."""
from __future__ import annotations

from sensetwin.sensors.audio.pbr_engine import layer3_renderer


def test_legacy_renderer_module_still_exports_the_public_names():
    assert layer3_renderer.PBRPhysicalRenderer
    assert layer3_renderer.GLOBAL_MIC_GAIN > 0
    assert callable(layer3_renderer.driven_modes)
    assert callable(layer3_renderer.render_grains)


def test_renderer_keeps_mechanism_entry_points():
    renderer = layer3_renderer.PBRPhysicalRenderer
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
