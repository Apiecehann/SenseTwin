"""Verify Newton row ownership before MJWarp reuses its solve buffers."""
import warp as wp

from .newton_contact_inactivity import SolverEvidence, _live_row


@wp.func
def _elliptic(view: SolverEvidence, i: int, world: int, width: int):
    count = view.nefc[world]
    if count < width or count > view.kind.shape[1]:
        return False
    return _matches(view, i, world, width, count)


@wp.func
def _claim(view: SolverEvidence, w: int, j: int):
    i = view.constraint_id[w, j]
    if i < 0 or i >= view.world.shape[0]:
        return
    if view.world[i] == w:
        wp.atomic_add(view.claims, i, 1)


@wp.func
def count_claims(view: SolverEvidence, lane: int, stride: int):
    if not view.claims:
        return
    worlds = view.nefc.shape[0]
    # Split lanes evenly among worlds. With fewer lanes than worlds,
    # each lane visits multiple worlds, processing one at a time.
    lanes = wp.max(1, stride // worlds)
    for w in range(lane // lanes, worlds, stride):
        _count_world(view, w, lane % lanes, lanes)


@wp.func
def _count_world(view: SolverEvidence, w: int, first: int, stride: int):
    n = wp.min(view.nefc[w], view.kind.shape[1])
    for j in range(first, n, stride):
        if view.kind[w, j] >= 5:
            _claim(view, w, j)


@wp.func
def _claim_count(view: SolverEvidence, i: int, w: int, n: int):
    if view.claims:
        return view.claims[i]
    # Standalone accumulators have no preceding snapshot to clear scratch.
    found = int(0)
    for j in range(n):
        found += int(view.kind[w, j] >= 5 and view.constraint_id[w, j] == i)
    return found


@wp.func
def _matches(view: SolverEvidence, i: int, w: int, width: int, n: int):
    if _claim_count(view, i, w, n) != width:
        return False
    return _ordered(view, i, w, width, n)


@wp.func
def _ordered(view: SolverEvidence, i: int, w: int, width: int, n: int):
    previous = int(-1)
    for k in range(width):
        j = view.address[i, k]
        if not _axis(view, i, w, previous, j, n):
            return False
        previous = j
    return True


@wp.func
def _axis(view: SolverEvidence, i: int, w: int, prev: int, j: int, n: int):
    if j <= prev or j >= n:
        return False
    return view.kind[w, j] == 7 and view.constraint_id[w, j] == i


@wp.func
def _supported(width: int):
    return width == 3 or width == 4 or width == 6


@wp.func
def _verified(view: SolverEvidence, i: int, w: int, normal: wp.vec3):
    if view.iterations[w] <= 0 or not (view.frame[i][0] == normal):
        return False
    return _constraints(view, i, w)


@wp.func
def _constraints(view: SolverEvidence, i: int, w: int):
    width = view.dimensions[i]
    if not _supported(width) or width > view.address.shape[1]:
        return False
    return _elliptic(view, i, w, width)


@wp.func
def _world(view: SolverEvidence, i: int, w: int):
    return w >= 0 and w < view.nefc.shape[0] and w == view.world[i]


@wp.func
def _live(view: SolverEvidence, i: int, count: int, w: int):
    if not view.sequence:
        return False
    return _live_row(view, i, count) and _world(view, i, w)


@wp.func
def solve_sequence(
    view: SolverEvidence, i: int, count: int, world: int, normal: wp.vec3,
):
    if not _live(view, i, count, world):
        return -1
    if not _verified(view, i, world, normal):
        return -1
    return view.sequence[0]
