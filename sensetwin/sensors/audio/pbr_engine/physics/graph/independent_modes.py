"""Keep uncoupled coordinate sets independent through the eigensolve."""

import numpy as np
from scipy.sparse.csgraph import connected_components

from .reduce import Modes, nullspace, solve_modes


def _groups(mass, stiffness, constraints):
    connected = (mass != 0) | (stiffness != 0)
    for row in constraints:
        active = np.flatnonzero(row)
        connected[np.ix_(active, active)] = True
    count, labels = connected_components(connected, directed=False)
    indices = [np.flatnonzero(labels == i) for i in range(count)]
    isolated = [part[0] for part in indices if len(part) == 1]
    groups = [part for part in indices if len(part) > 1]
    if isolated:
        groups.append(np.array(isolated))
    return groups


def _piece(mass, stiffness, constraints, indices):
    rows = constraints[:, indices]
    local = rows[np.any(rows != 0, axis=1)]
    basis = nullspace(local).N
    active = np.ix_(indices, indices)
    return solve_modes(mass[active], stiffness[active], basis)


def _scatter(size, groups, parts):
    count = sum(part.shape[1] for part in parts)
    result = np.zeros((size, count))
    first = 0
    for group, part in zip(groups, parts):
        last = first + part.shape[1]
        result[group, first:last] = part
        first = last
    return result


def independent(mass, stiffness, constraints, basis):
    groups = _groups(mass, stiffness, constraints)
    if len(groups) < 2:
        return solve_modes(mass, stiffness, basis)
    parts = [_piece(mass, stiffness, constraints, g) for g in groups]
    values = np.concatenate([m.omega2 for m in parts])
    frequency = np.concatenate([m.frequency_hz for m in parts])
    vectors = _scatter(len(mass), groups, [m.vectors for m in parts])
    rigid = _scatter(len(mass), groups, [m.rigid for m in parts])
    if len(values) + rigid.shape[1] != basis.shape[1]:
        raise ArithmeticError("inconsistent constraint rank by component")
    order = np.argsort(values, kind="stable")
    return Modes(frequency[order], vectors[:, order], values[order], rigid)
