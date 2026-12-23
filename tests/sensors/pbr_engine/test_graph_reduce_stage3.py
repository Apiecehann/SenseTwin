"""Structural inertia distinguishes rigid, soft and unstable motion."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    JunctionSpec,
    PortSpec,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.reduce import (
    solve_modes,
)


def _solved(diagonal):
    return solve_modes(np.eye(len(diagonal)), np.diag(diagonal),
                       np.eye(len(diagonal)))


@pytest.mark.parametrize("scale", [1.e-40, 1., 1.e18])
def test_stiff_coordinate_cannot_hide_soft_spring(scale):
    modes = _solved([0., scale, scale * 1.e18])
    np.testing.assert_allclose(
        modes.omega2, [scale, scale * 1.e18], rtol=1.e-12, atol=0.)
    np.testing.assert_array_equal(modes.vectors, np.eye(3)[:, 1:])
    np.testing.assert_array_equal(modes.rigid, np.eye(3)[:, :1])


def test_stiff_coordinate_cannot_hide_instability():
    with pytest.raises(ValueError, match="negative eigenvalue"):
        _solved([-1., 1., 1.e18])


def test_coupled_rigid_translation_is_separate_from_soft_spring():
    stiffness = np.diag([1., 1., 1.e18])
    stiffness[0, 1] = stiffness[1, 0] = -1.
    modes = solve_modes(np.eye(3), stiffness, np.eye(3))
    np.testing.assert_allclose(modes.omega2, [2., 1.e18])
    np.testing.assert_allclose([1., 1., 0.] @ modes.vectors, 0., atol=1.e-14)


def test_ordinary_positive_modes_survive_zero_rejection():
    modes = _solved([1.0e-12, 1.0])
    np.testing.assert_allclose(modes.omega2, [1.0e-12, 1.0], rtol=1.0e-12)


def test_negative_eigenvalue_is_rejected_at_the_system_scale():
    with pytest.raises(ValueError, match="negative eigenvalue"):
        _solved([-1.0e-14, 1.0])


def test_one_support_keeps_only_the_rigid_plates_positive_modes():
    plate = ElementSpec(
        "plate", "plate", "hardwood", (0.30, 0.20, 0.004),
        boundary="free", thickness_m=0.004, rigid_body=True,
        ports=(PortSpec("center", "point"),), max_modes=3,
    )
    support = JunctionSpec(
        "foot", "support", ("plate.center",), stiffness_n_m=1.0e6,
    )
    compiled = compile_assembly(AssemblySpec((plate,), (support,)))
    assert compiled.diagnostics.n_coordinates == 6
    assert compiled.diagnostics.n_modes == 4
    assert compiled.bank.frequency_hz.size == 4
    assert np.all(compiled.bank.frequency_hz > 0.0)
    assert "plate:plate_heave" in compiled.bank.labels
    assert not any("tilt" in label for label in compiled.bank.labels)


def test_free_modes_reconstruct_vector_port_work():
    radius = .02
    port = PortSpec("top", "point", (0., 0., radius))
    sphere = ElementSpec(
        "ball", "solid", "steel", (radius,) * 3, boundary="free",
        solid_basis="sphere", rigid_body=True, vector_traction=True,
        ports=(port,))
    spec = AssemblySpec((sphere,), (), contact_ports=("ball.top",))
    result = compile_assembly(spec)
    free = result.free_motion
    assert free.vectors.shape == (12, 6)
    assert result.bank.frequency_hz.min() > 20_000.
    mapping = free.port_vectors["ball.top"]
    assert not mapping.flags.writeable
    assert np.linalg.matrix_rank(mapping) == 3
    np.testing.assert_allclose(mapping[:, 0], free.pickups[0])
    modes = result.reference.motion_modes
    np.testing.assert_allclose(
        modes.T @ result.reference.mass @ modes, np.eye(12), atol=1.e-13)
