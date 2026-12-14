"""Node-block sizing and propagation contraction for radiation tracks."""
from __future__ import annotations

import numpy as np

from .radiation_kernel import ABSOLUTE_PHASE, propagation_kernel

_MAX_KERNEL_ELEMENTS = 1_000_000
_MAX_NODE_BLOCK = 256


def _block_sizes(node_count, sample_count, frequency_count):
    nodes = min(node_count, _MAX_NODE_BLOCK,
                max(1, _MAX_KERNEL_ELEMENTS // sample_count))
    frequencies = max(1, _MAX_KERNEL_ELEMENTS // (nodes * sample_count))
    return nodes, min(frequency_count, frequencies)


def _node_rows(modes, out, first, last):
    if out.ndim == 2:
        return modes[first:last], "fn,fnt->ft"
    return modes, "rn,fnt->ftr"


def _accumulate_nodes(surface, frequencies, part, out):
    """Contract propagated kernels with full or effective surface rows."""
    from .radiation_warp import dispatch_nodes

    if dispatch_nodes(part.T, frequencies, surface.weights,
                      surface.modes, out):
        return
    frequency_block = max(1, _MAX_KERNEL_ELEMENTS // part.size)
    for first_hz in range(0, len(frequencies), frequency_block):
        last_hz = first_hz + frequency_block
        kernel = propagation_kernel(
            part[None], frequencies[first_hz:last_hz, None, None],
            ABSOLUTE_PHASE)
        modes, equation = _node_rows(
            surface.modes, out, first_hz, last_hz)
        out[first_hz:last_hz] += np.einsum(
            equation, modes, kernel * surface.weights[None, :, None])


def _projected_modes(surface, effective_modes):
    """Form frequency-by-node rows before the propagation contraction."""
    return (surface.modes if effective_modes is None
            else effective_modes @ surface.modes)
