"""Compiler equivalence, rank reduction, determinism and caching."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE, PI
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    JunctionSpec,
    PortSpec,
    clear_cache,
    compile_assembly,
    sealed_box_lid,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.reduce import (
    nullspace,
    solve_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _lid_modal_mass,
    _sealed_lid_modes,
)


def test_nullspace_recovers_a_known_plane():
    constraint = np.asarray([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    result = nullspace(constraint)
    assert result.rank == 2
    assert result.N.shape == (3, 1)
    np.testing.assert_allclose(constraint @ result.N, 0.0, atol=1.0e-12)
    assert result.residual < 1.0e-12


def test_two_dof_mass_spring_eigenvalues_are_analytic():
    m1, m2, stiffness = 0.2, 0.3, 1000.0
    M = np.diag([m1, m2])
    K = np.asarray([[stiffness, -stiffness], [-stiffness, stiffness]])
    modes = solve_modes(M, K, np.eye(2))
    expected = math.sqrt(stiffness * (1.0 / m1 + 1.0 / m2)) / (2.0 * PI)
    np.testing.assert_allclose(modes.frequency_hz[0], 0.0, atol=1.0e-12)
    np.testing.assert_allclose(modes.frequency_hz[1], expected, rtol=1.0e-12)


def _single_plate_spec() -> tuple[ElementSpec, AssemblySpec]:
    element = ElementSpec(
        "plate", "plate", "hardwood", (0.30, 0.20, 0.004),
        boundary="clamped", thickness_m=0.004,
        ports=(PortSpec("center", "point"),), max_modes=3,
    )
    return element, AssemblySpec(
        (element,), (), contact_ports=("plate.center",)
    )


def test_a_single_free_element_reproduces_its_own_bank():
    element, spec = _single_plate_spec()
    component = build_component(element)
    bank = compile_assembly(spec).bank
    np.testing.assert_allclose(
        bank.frequency_hz, np.sqrt(np.diag(component.K)) / (2.0 * PI),
        rtol=1.0e-12,
    )
    np.testing.assert_allclose(
        bank.gain_rad,
        np.sqrt(AIR_IMPEDANCE / (4.0 * PI) * component.radiation_resistance),
        rtol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.abs(bank.per_event_pickup_gains[0]),
        np.abs(component.port_maps["center"][:, 0]), rtol=1.0e-12,
    )
    assert np.all(bank.loss_eta >= component.damping_eta)
    assert np.all(bank.rt60_s > 0.0)
    np.testing.assert_array_equal(bank.mass_kg, 1.0)


def test_sealed_lid_matches_the_legacy_ritz_reference():
    bank = compile_assembly(sealed_box_lid()).bank
    mat = resolve_si_material("hardwood")
    geometry = BodyGeometrySpec(
        mat.name, "closed_hollow_box", 1.0, (0.30, 0.20, 0.15),
        0.004, "edge_clamped",
    )
    panel = _lid_modal_mass(mat, geometry)
    reference = _sealed_lid_modes(mat, geometry, panel)[0]
    np.testing.assert_allclose(bank.frequency_hz[:2], reference, rtol=1.0e-9)


def test_duplicate_glue_rows_do_not_change_the_reduced_modes():
    base = sealed_box_lid()
    duplicate = AssemblySpec(
        base.elements,
        (base.junctions[0], replace(base.junctions[0], id="lid_air_again")),
        contact_ports=base.contact_ports,
    )
    first = compile_assembly(base)
    second = compile_assembly(duplicate)
    assert second.diagnostics.rank == first.diagnostics.rank == 1
    np.testing.assert_allclose(
        second.bank.frequency_hz, first.bank.frequency_hz, rtol=1.0e-12
    )


def test_compile_is_sorted_and_deterministic():
    spec = sealed_box_lid()
    first = compile_assembly(spec)
    assert np.all(np.diff(first.bank.frequency_hz) >= 0.0)
    assert compile_assembly(spec) is first
    np.testing.assert_array_equal(
        compile_assembly(spec).bank.frequency_hz, first.bank.frequency_hz
    )


def test_clear_cache_recompiles_the_same_numbers():
    spec = sealed_box_lid()
    first = compile_assembly(spec)
    clear_cache()
    second = compile_assembly(spec)
    assert second is not first
    np.testing.assert_array_equal(second.bank.frequency_hz,
                                  first.bank.frequency_hz)


def test_a_single_plate_compiles_one_mode():
    element = ElementSpec(
        "plate", "plate", "hardwood", (0.30, 0.20, 0.004),
        boundary="clamped", thickness_m=0.004,
        ports=(PortSpec("center", "point"),), max_modes=1,
    )
    spec = AssemblySpec((element,), ())
    assert compile_assembly(spec).bank.frequency_hz.size == 1


def test_negative_stiffness_spring_is_rejected_at_spec_time():
    ports = (PortSpec("a", "area"), PortSpec("b", "area"))
    element = ElementSpec(
        "p", "plate", "hardwood", (0.3, 0.2, 0.004),
        thickness_m=0.004, ports=ports, max_modes=1,
    )
    spring = JunctionSpec("s", "spring", ("p.a", "p.b"), stiffness_n_m=-1.0)
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), (spring,))
