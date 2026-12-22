"""Finite dissipative tangential contact in a shared vector-port frame.

This is a bounded linear tangent stiffness/damping approximation for a
slipping contact, not a no-slip constraint. Callers derive both coefficients
from measured preload and slip; the assembler never invents friction data.
"""
from __future__ import annotations

import numpy as np

from .numeric import accumulate, combine, energy, project
from .spec import JunctionSpec, split_port_ref


def _block(components, ref: str):
    element_id, port_id = split_port_ref(ref)
    try:
        return components[element_id].vector_port_maps[port_id]
    except KeyError:
        raise ValueError(
            f"Tangential contact port {ref!r} has no vector channels"
        ) from None


def _global_map(components, offsets, size: int, ref: str) -> np.ndarray:
    block = _block(components, ref)
    element_id, _ = split_port_ref(ref)
    start = offsets[element_id]
    mapping = np.zeros((size, 3))
    mapping[start:start + block.columns.shape[0]] = block.columns
    return mapping


def _relative_map(junction: JunctionSpec, components, offsets,
                  size: int) -> np.ndarray:
    blocks = [_block(components, ref) for ref in junction.ports]
    maps = [_global_map(components, offsets, size, ref)
            for ref in junction.ports]
    # Both posed maps act in group axes; project onto the first port's
    # tangential basis before forming relative motion.
    tangent = blocks[0].frame[:, 1:]
    return combine(*(project(block.T, tangent) for block in maps))


def add_tangential_contact(junction: JunctionSpec, components, offsets,
                           size: int, out) -> None:
    """Add the opted-in tangential stiffness and damping energy blocks."""
    stiffness = junction.tangential_stiffness_n_m
    damping = junction.tangential_damping_ns_m
    if not stiffness and not damping:
        return
    relative = _relative_map(junction, components, offsets, size)
    accumulate(out, energy(relative, stiffness, damping))
