"""A bank states its surface wavenumbers, so bending is a physical fact."""
from __future__ import annotations

import math

import numpy as np

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    PortSpec,
    compile_assembly,
    flat_plate_scene,
    solid_block_scene,
    table_scene,
)

_A, _B, _T = 0.4, 0.2, 0.002
_POINTS = ((0.0, 0.0, 0.0),)


def _plate_bank():
    return compile_assembly(flat_plate_scene(
        material="steel", dims_m=(_A, _B, _T), thickness_m=_T,
        points=_POINTS,
    )).bank


def _legacy_plate_bank():
    mat = resolve_si_material("steel")
    mass = mat.density_kg_m3 * _A * _B * _T
    geom = BodyGeometrySpec(
        mat.name, "flat_plate", mass, (_A, _B, _T), _T, "free",
    )
    return compile_body_resonator(mat, geom, strike_points=list(_POINTS))


def test_a_plate_bank_states_the_wavenumber_of_every_bending_mode():
    bank = _plate_bank()
    assert bank.plate_wavenumbers is not None
    assert bank.plate_wavenumbers.shape == (len(bank.frequency_hz), 2)
    assert np.all(bank.bending_modes)
    orders = np.sqrt(bank.plate_wavenumbers ** 2)
    assert np.all(orders[:, 0] >= math.pi / _A - 1.0e-12)
    assert np.all(orders[:, 1] >= math.pi / _B - 1.0e-12)


def test_the_legacy_and_graph_plate_state_the_same_wavenumbers():
    legacy, graph = _legacy_plate_bank(), _plate_bank()
    np.testing.assert_allclose(
        graph.plate_wavenumbers[:len(legacy.plate_wavenumbers)],
        legacy.plate_wavenumbers, rtol=1.0e-12,
    )


def test_the_table_object_separates_its_rigid_rows_from_its_bending_rows():
    from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
        build_component,
    )

    spec = table_scene(dims_m=(0.6, 0.4, 0.005))
    coordinates = np.array(build_component(spec.elements[0]).wavenumbers)
    rigid = np.all(coordinates == 0., axis=1)
    assert rigid.sum() == 3
    # Springs mix the three rigid coordinates into many normal modes.
    compiled = compile_assembly(spec)
    vectors = compiled.reference.modes
    assert np.linalg.matrix_rank(vectors[rigid]) == 3
    dominant = np.argmax(np.abs(vectors), axis=0)
    bank = compiled.bank
    np.testing.assert_array_equal(bank.bending_modes, ~rigid[dominant])
    np.testing.assert_array_equal(
        bank.plate_wavenumbers, coordinates[dominant])


def test_a_bank_with_no_stated_surface_reports_no_bending_mode():
    bank = compile_assembly(solid_block_scene(
        material="hardwood", dims_m=(0.1, 0.08, 0.06), points=_POINTS,
    )).bank
    assert bank.plate_wavenumbers is None
    assert not bank.bending_modes.any()


def _mixed_bank():
    """One plate and one block, assembled without a junction."""
    plate = ElementSpec(
        "plate", "plate", "hardwood", (0.3, 0.2, 0.004), boundary="free",
        thickness_m=0.004, ports=(PortSpec("p", "point"),),
    )
    block = ElementSpec(
        "block", "solid", "hardwood", (0.1, 0.08, 0.06),
        ports=(PortSpec("p", "point"),),
    )
    return compile_assembly(AssemblySpec((plate, block), ())).bank


def test_a_mixed_bank_states_no_surface_because_one_mode_has_none():
    bank = _mixed_bank()
    assert bank.plate_wavenumbers is None
    assert not bank.bending_modes.any()


def test_the_bending_mask_does_not_read_a_label():
    bank = compile_assembly(table_scene(dims_m=(0.6, 0.4, 0.005))).bank
    assert not any(label == "plate" for label in bank.labels)
    assert bank.bending_modes.any()
