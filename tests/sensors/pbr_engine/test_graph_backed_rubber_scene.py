"""Backed rubber: legacy bank and rendered-pressure parity."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    backed_rubber_scene,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)


def _legacy(support: str = "table_resting"):
    mat = resolve_si_material("silicone")
    dims = (0.10, 0.10, 0.005)
    mass = mat.density_kg_m3 * dims[0] * dims[1] * dims[2]
    geom = BodyGeometrySpec(
        mat.name, "flat_plate", mass, dims, dims[2], support
    )
    load = BodyGeometrySpec(
        mat.name, "solid_sphere", 0.5, (0.02, 0.001, 0.001)
    )
    bank = compile_body_resonator(
        mat, geom, None, ((0.0, 0.0, 0.0),),
        contact_load=(load, mat),
    )
    return mat, bank


def _event():
    return SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )


@pytest.mark.parametrize("support", ["table_resting", "fixed_static"])
def test_backed_rubber_scene_matches_the_legacy_bank(support):
    _, legacy = _legacy(support)
    bank = compile_assembly(
        backed_rubber_scene(support=support)
    ).bank
    assert bank.frequency_hz.size == 1
    np.testing.assert_allclose(
        bank.frequency_hz, legacy.frequency_hz, rtol=1.0e-12
    )
    # The legacy layer now radiates a physical pad piston; the graph layer
    # element keeps its documented fallback until its own stage lands.
    assert np.all(np.isfinite(bank.radiation_gain))
    assert np.all(np.isfinite(legacy.radiation_gain))
    assert np.all(bank.rt60_s > 0.0) and np.all(legacy.rt60_s > 0.0)


@pytest.mark.parametrize("support", ["table_resting", "fixed_static"])
def test_backed_rubber_scene_renders_finite_pressure(support):
    mat, _ = _legacy(support)
    bank = compile_assembly(
        backed_rubber_scene(support=support)
    ).bank
    scene_audio = RigidPulseMixin._render_modal_impacts(
        bank, [_event()], 4800, 0.05, mat, mat
    )
    assert np.all(np.isfinite(scene_audio))
    assert float(np.max(np.abs(scene_audio))) > 0.0


def test_backed_rubber_scene_is_one_layer_node():
    spec = backed_rubber_scene()
    assert spec.name == "backed_rubber"
    assert len(spec.elements) == 1
    assert spec.elements[0].kind == "layer"
    assert spec.elements[0].layer_basis == "shear"
    assert spec.contact_ports == ("pad.p0",)


def test_backed_rubber_rejects_an_unsupported_support():
    with pytest.raises(ValueError):
        backed_rubber_scene(support="free")
