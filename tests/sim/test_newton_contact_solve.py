"""Exact inverse ownership across independent MJWarp worlds."""
import numpy as np
import pytest
import warp as wp

from sensetwin.sim.backends.newton_contact_solve import (
    SolverEvidence, _elliptic, count_claims,
)


@wp.kernel(enable_backward=False)
def _count(view: SolverEvidence, stride: int):
    count_claims(view, wp.tid(), stride)


@wp.kernel(enable_backward=False)
def _verify(view: SolverEvidence, results: wp.array(dtype=int)):
    i = wp.tid()
    results[i] = int(_elliptic(view, i, i, 3))


def _evidence(device):
    def array(values):
        return wp.array(np.asarray(values), dtype=int, device=device)

    view = SolverEvidence()
    view.world = array(range(9))
    view.nefc = array([5] * 8 + [6])
    view.address = array([
        [0, 2, 4], [0, 2, 4], [0, 2, 4], [0, 2, 4], [0, 2, 2],
        [2, 0, 4], [-1, 2, 4], [0, 2, 5], [0, 2, 4],
    ])
    ids = np.repeat(np.arange(9)[:, None], 5, axis=1)
    ids[:, 1] = -1
    ids[1, 1] = 1
    ids[2, 2] = 0
    ids[4, 1] = 99
    view.constraint_id = array(ids)
    kinds = np.tile([7, 5, 7, 0, 7], (9, 1))
    kinds[3, 4] = 6
    view.kind = array(kinds)
    return view


@pytest.mark.parametrize("stride", [0, 2, 9, 23, 32])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_only_exact_ordered_claims_are_verified(stride, device):
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    view = _evidence(device)
    results = wp.empty(9, dtype=int, device=device)
    if stride:
        view.claims = wp.zeros(9, dtype=int, device=device)
        wp.launch(_count, stride, inputs=[view, stride], device=device)
    wp.launch(_verify, 9, inputs=[view, results], device=device)
    assert results.numpy().tolist() == [1] + [0] * 8
