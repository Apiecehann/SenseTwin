"""Explicit wood grain axes propagate through body and graph compilation."""
from __future__ import annotations

import math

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
    AssemblySpec,
    compile_assembly,
    solid_block_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import ElementSpec
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _block_mode_specs,
)


def _wood():
    return resolve_si_material("hardwood")


def test_explicit_grain_axis_changes_axial_and_torsion_families():
    mat = _wood()
    dims = (0.2, 0.4, 0.1)
    modes = _block_mode_specs(mat, dims, grain_axis=0)
    axial = next(hz for label, hz, spec in modes
                 if label == "axial" and spec == (0,))
    torsion = next(hz for label, hz, spec in modes
                   if label == "torsion" and spec == (0,))
    assert axial == pytest.approx(mat.wave_speed_m_s / (2 * 0.2))
    assert torsion == pytest.approx(
        mat.wave_speed_m_s * math.sqrt(0.011) / (2 * 0.2),
    )


def test_default_axis_order_is_unchanged():
    mat = _wood()
    dims = (0.2, 0.4, 0.1)
    legacy = _block_mode_specs(mat, dims)
    explicit = _block_mode_specs(mat, dims, grain_axis=None)
    assert explicit == legacy


def test_body_and_graph_use_the_same_explicit_grain_axis():
    mat = _wood()
    dims = (0.2, 0.4, 0.1)
    geom = BodyGeometrySpec(
        mat.name, "solid_block", math.prod(dims) * mat.density_kg_m3,
        dims, grain_axis=0,
    )
    body = compile_body_resonator(mat, geom)
    spec = solid_block_scene(mat, dims, grain_axis=0)
    graph = compile_assembly(spec)
    np.testing.assert_allclose(
        np.sort(body.frequency_hz), np.sort(graph.bank.frequency_hz),
        rtol=1.0e-10, atol=1.0e-10,
    )


def test_nonwood_block_rejects_grain_axis():
    with pytest.raises(ValueError, match="wood block"):
        BodyGeometrySpec(
            "steel", "solid_block", 1.0, (0.2, 0.4, 0.1), grain_axis=0,
        )


def test_graph_rejects_grain_axis_on_nonsolid_element():
    element = ElementSpec(
        "plate", "plate", "hardwood", (0.2, 0.4, 0.01), grain_axis=0,
    )
    with pytest.raises(ValueError, match="only a solid block"):
        compile_assembly(AssemblySpec((element,), (), name="invalid"))
