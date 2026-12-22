"""Compare a fixed Newton contact sample against independent loads in N."""

from decimal import Decimal
from itertools import cycle, islice
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from sensetwin.sim.backends.newton_pair_force import PairNormalForce


# Exact integer projections require bitwise equality. In the decimal test,
# each nonnegative sum has 257 terms and no projection cancellation. Allow
# 8 extra roundings for input conversion and dot products per reduction.
# Two independent reductions can differ by 2*gamma/(1-gamma), where
# gamma = n*u/(1-n*u) and binary32 unit roundoff u = 2**-24.
# Zero loads must remain zero even with reordered atomics.
_NU = (257 + 8) * 2**-24
_RTOL = 2 * _NU / (1 - 2 * _NU)

_LABELS = ("/env_0/L", "/env_1/R", "/L", "/R")
# Five selectors keep adjacent mask words from repeating the same pattern.
_PAIRS = (("L", "R"), ("R", "L"), ("LR", "LR"), ("LR", "R"), ("R", "R"))

# (shape0, shape1, signed projection). Last row guards the capacity limit.
_ROWS = (
    (0, 1, 2),
    (1, 0, -3),
    (2, 1, 5),
    (3, 0, 7),
    (0, 2, 11),
    (2, 0, 13),
    (-1, 1, 17),
    (1, -2, 19),
    (0, 1, 23),
)


def _contacts(device, rows, count, capacity, normal, forces):
    def array(values, dtype):
        return wp.array(values, dtype=dtype, device=device)

    return SimpleNamespace(
        rigid_contact_count=array([count], wp.int32),
        rigid_contact_max=capacity,
        rigid_contact_shape0=array([row[0] for row in rows], wp.int32),
        rigid_contact_shape1=array([row[1] for row in rows], wp.int32),
        rigid_contact_normal=array([normal] * len(rows), wp.vec3),
        force=array(forces, wp.spatial_vector),
    )


def _sample(device, count=8):
    forces = [(37, -41, z, 43, 47, 53) for _, _, z in _ROWS]
    return _contacts(device, _ROWS, count, 8, (0, 0, 1), forces)


def _queries(device, contacts, size=5):
    model = SimpleNamespace(shape_label=_LABELS)
    manager = SimpleNamespace(
        get_contacts=lambda: contacts,
        get_model=lambda: model,
    )
    return tuple(
        PairNormalForce(manager, tuple(a), tuple(b), 3, device)
        for a, b in islice(cycle(_PAIRS), size)
    )


def _reference(queries):
    return torch.stack([query.read() for query in queries], dim=1)


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


@pytest.fixture
def batch_type():
    from sensetwin.sim.backends.newton_pair_batch import PairNormalForceBatch

    return PairNormalForceBatch


def _expected(device, columns):
    return torch.tensor(columns, device=device, dtype=torch.float32).T


# L first owns 2+3+7, R first owns 2+3+5. With both groups identical,
# shape0 wins, so only 2+11 and 3 survive the missing environment tags.
# LR vs R excludes the L/L contacts. R/L matches in reverse only,
# but R is also in the first group and still determines the world.
_FULL = ((12, 0, 0), (0, 10, 0), (13, 3, 0), (2, 3, 0), (0, 0, 0))
_PREFIX = ((2, 0, 0), (0, 2, 0), (2, 0, 0), (2, 0, 0), (0, 0, 0))
_EMPTY = ((0, 0, 0),) * 5


@pytest.mark.parametrize(
    ("count", "columns"),
    [(0, _EMPTY), (1, _PREFIX), (8, _FULL), (9, _FULL)],
)
def test_reference(device, count, columns):
    queries = _queries(device, _sample(device, count))
    expected = _expected(device, columns)
    torch.testing.assert_close(_reference(queries), expected, rtol=0, atol=0)


def test_reference_snapshot(device):
    contacts = _sample(device)
    query = _queries(device, contacts)[0]
    held = query.read()
    wp.to_torch(contacts.rigid_contact_count).zero_()
    assert torch.equal(query.read(), torch.zeros_like(held))
    assert torch.equal(held, _expected(device, _FULL)[:, 0])


def test_reference_missing_force(device):
    contacts = _sample(device, 0)
    contacts.force = None
    with pytest.raises(RuntimeError, match="solved contact forces"):
        _queries(device, contacts)[0].read()


def _oblique(device):
    forces = [(-0.1, -0.2, 3, 5, 7, 11)] * 257
    contacts = _contacts(
        device, [(0, 1)] * 257, 257, 257, (0.6, 0.8, 0), forces
    )
    # Decimal arithmetic before rounding once to the output format.
    total = float(257 * (Decimal("0.06") + Decimal("0.16")))
    expected = _expected(device, [(total, 0, 0)])
    return _queries(device, contacts, 1), expected


def test_reference_oblique(device):
    queries, expected = _oblique(device)
    torch.testing.assert_close(
        _reference(queries), expected, rtol=_RTOL, atol=0
    )


def test_batch_oblique(device, batch_type):
    queries, expected = _oblique(device)
    actual = batch_type(queries).read()
    torch.testing.assert_close(actual, expected, rtol=_RTOL, atol=0)
    torch.testing.assert_close(actual, _reference(queries), rtol=_RTOL, atol=0)


def test_batch_reuse_after_inference(device, batch_type):
    contacts = _sample(device)
    with torch.inference_mode():
        batch = batch_type(_queries(device, contacts))
        assert torch.equal(batch.read(), _expected(device, _FULL))
    wp.to_torch(contacts.rigid_contact_count).fill_(1)
    assert torch.equal(batch.read(), _expected(device, _PREFIX))


@pytest.mark.parametrize("size", [1, 3, 32, 67])
def test_batch_repeated_samples(device, batch_type, size):
    contacts = _sample(device)
    queries = _queries(device, contacts, size)
    batch = batch_type(queries)
    for count in (8, 0, 1, 9):
        wp.to_torch(contacts.rigid_contact_count).fill_(count)
        expected = _reference(queries)
        torch.testing.assert_close(batch.read(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("bad", [len(_LABELS), 2**31 - 1])
def test_batch_rejects_out_of_range_shapes(device, batch_type, bad):
    rows = [(bad, 1), (0, 1), (0, bad)]
    forces = [(0, 0, 2, 0, 0, 0)] * len(rows)
    contacts = _contacts(device, rows, 3, 3, (0, 0, 1), forces)
    queries = _queries(device, contacts)
    if device == "cpu":
        with pytest.raises(IndexError):
            _reference(queries)
    with pytest.raises(IndexError, match="shape"):
        batch_type(queries).read()


@pytest.mark.parametrize("bad", [3, 2**32])
def test_batch_rejects_out_of_range_worlds(device, batch_type, bad):
    queries = _queries(device, _sample(device))
    queries[0].world[0] = bad
    with pytest.raises(IndexError, match="world"):
        batch_type(queries).read()


def test_batch_missing_force(device, batch_type):
    contacts = _sample(device, 0)
    contacts.force = None
    with pytest.raises(RuntimeError, match="solved contact forces"):
        batch_type(_queries(device, contacts)).read()
