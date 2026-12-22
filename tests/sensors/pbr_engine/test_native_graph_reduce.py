"""Native graph jobs retain complete constrained eigenspaces."""
import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph.reduce import (
    nullspace, solve_modes,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import numeric


@pytest.mark.parametrize("shape", [(3, 9), (9, 3), (6, 6)])
def test_redundant_constraints_preserve_right_complement(shape):
    rng = np.random.default_rng(571)
    matrix = rng.normal(size=(shape[0], 2)) @ rng.normal(size=(2, shape[1]))
    result = nullspace(matrix)
    assert result.rank == 2
    assert result.N.shape == (shape[1], shape[1]-2)
    assert result.residual < 1.e-14
    identity = np.eye(shape[1]-2)
    np.testing.assert_allclose(result.N.T @ result.N, identity, atol=1.e-14)


def test_rank_override_and_empty_subspace():
    constraints = np.diag([1., .01])
    assert nullspace(constraints, .02).rank == 1
    fixed = nullspace(constraints)
    assert fixed.N.shape == (2, 0)
    assert solve_modes(np.eye(2), np.eye(2), fixed.N).vectors.shape == (2, 0)


def test_repeated_eigenvalue_preserves_mass_normalization():
    mass = np.array([[3., 1., .4], [1., 4., 1.], [.4, 1., 2.]])
    a = np.array([[2., -1., 1.]])
    modes = solve_modes(mass, 5.*mass, nullspace(a).N)
    np.testing.assert_allclose(modes.omega2, [5., 5.], atol=1.e-13)
    v = modes.vectors
    np.testing.assert_allclose(a @ v, 0., atol=1.e-14)
    np.testing.assert_allclose(v.T @ mass @ v, np.eye(2), atol=1.e-14)


def test_indefinite_mass_is_rejected():
    with pytest.raises(ValueError, match="positive definite"):
        solve_modes(np.diag([1., -1.]), np.eye(2), np.eye(2))


@pytest.mark.parametrize("operation", range(500, 515))
def test_incomplete_graph_payload_is_rejected(operation):
    with pytest.raises(ValueError):
        numeric(operation, [1., 2.], [0., 1.], 1)
