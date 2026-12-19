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
def _matches(view: SolverEvidence, i: int, world: int, width: int, n: int):
    # As in diagnose_point, require an exact ordered inverse mapping.
    found = int(0)
    for j in range(n):
        if _owned(view, i, world, j):
            found = _next_axis(view, i, world, j, found, width)
    return found == width


@wp.func
def _owned(view: SolverEvidence, i: int, w: int, j: int):
    return view.kind[w, j] >= 5 and view.constraint_id[w, j] == i


@wp.func
def _next_axis(view: SolverEvidence, i: int, w: int, j: int, k: int, n: int):
    # An unmatched row invalidates the entire sequence, including its tail.
    if k >= n:
        return n + 1
    if _matches_axis(view, i, w, j, k):
        return k + 1
    return n + 1


@wp.func
def _matches_axis(view: SolverEvidence, i: int, w: int, j: int, k: int):
    return view.kind[w, j] == 7 and view.address[i, k] == j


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
